use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{
    embedding, linear_no_bias, rms_norm, Embedding, Linear, Module, RmsNorm, VarBuilder,
};
use candle_transformers::models::deepseek2::TopKLastDimOp;

use crate::config::ModelConfig;

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn new(hidden: usize, intermediate: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate: linear_no_bias(hidden, intermediate, vb.pp("gate_proj"))?,
            up: linear_no_bias(hidden, intermediate, vb.pp("up_proj"))?,
            down: linear_no_bias(intermediate, hidden, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = candle_nn::ops::silu(&self.gate.forward(x)?)?;
        self.down
            .forward(&gate.broadcast_mul(&self.up.forward(x)?)?)
            .map_err(Into::into)
    }
}

struct SelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
    cache: Option<(Tensor, Tensor)>,
}

impl SelfAttention {
    fn new(cfg: &ModelConfig, cos: Tensor, sin: Tensor, vb: VarBuilder) -> Result<Self> {
        let num_heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads.unwrap_or(num_heads);
        if kv_heads != num_heads {
            bail!("Unlimited-SVG checkpoint currently expects equal query and key/value heads")
        }
        if cfg.hidden_size % num_heads != 0 {
            bail!("hidden_size must be divisible by num_attention_heads")
        }
        let head_dim = cfg.hidden_size / num_heads;
        Ok(Self {
            q_proj: linear_no_bias(cfg.hidden_size, cfg.hidden_size, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(cfg.hidden_size, cfg.hidden_size, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(cfg.hidden_size, cfg.hidden_size, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(cfg.hidden_size, cfg.hidden_size, vb.pp("o_proj"))?,
            num_heads,
            head_dim,
            cos,
            sin,
            cache: None,
        })
    }

    fn forward(&mut self, x: &Tensor, position: usize) -> Result<Tensor> {
        let (batch, seq, hidden) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((batch, seq, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = self
            .k_proj
            .forward(x)?
            .reshape((batch, seq, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut v = self
            .v_proj
            .forward(x)?
            .reshape((batch, seq, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let cos = self.cos.narrow(0, position, seq)?;
        let sin = self.sin.narrow(0, position, seq)?;
        // This checkpoint sets `use_mla=false`, so it uses Transformers'
        // standard Llama attention path with split-half `rotate_half` RoPE.
        let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?;
        k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?;

        let had_cache = self.cache.is_some();
        if let Some((past_k, past_v)) = &self.cache {
            k = Tensor::cat(&[past_k, &k], 2)?.contiguous()?;
            v = Tensor::cat(&[past_v, &v], 2)?.contiguous()?;
        }
        self.cache = Some((k.clone(), v.clone()));

        let use_causal = !had_cache && seq > 1;
        let attended = crate::attention::forward(&q, &k, &v, None, use_causal)?;
        let attended = attended
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq, hidden))?;
        self.o_proj.forward(&attended).map_err(Into::into)
    }

    fn clear_cache(&mut self) {
        self.cache = None;
    }
}

enum FeedForward {
    Dense(Mlp),
    Moe(Moe),
}

impl FeedForward {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Moe(moe) => moe.forward(x),
        }
    }
}

struct Moe {
    gate: Tensor,
    experts: Vec<Mlp>,
    shared_experts: Option<Mlp>,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    device: Device,
    dtype: DType,
}

impl Moe {
    fn new(cfg: &ModelConfig, vb: VarBuilder, device: &Device, dtype: DType) -> Result<Self> {
        let gate = vb
            .pp("gate")
            .get((cfg.n_routed_experts, cfg.hidden_size), "weight")?;
        let mut experts = Vec::with_capacity(cfg.n_routed_experts);
        for index in 0..cfg.n_routed_experts {
            experts.push(Mlp::new(
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                vb.pp("experts").pp(index),
            )?);
        }
        let shared_experts = match cfg.n_shared_experts {
            Some(count) if count > 0 => Some(Mlp::new(
                cfg.hidden_size,
                cfg.moe_intermediate_size * count,
                vb.pp("shared_experts"),
            )?),
            _ => None,
        };
        Ok(Self {
            gate,
            experts,
            shared_experts,
            top_k: cfg.num_experts_per_tok,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor,
            device: device.clone(),
            dtype,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let shape = x.shape().clone();
        let hidden = x.dim(D::Minus1)?;
        let flat = x.reshape(((), hidden))?;
        let logits = flat
            .to_dtype(DType::F32)?
            .matmul(&self.gate.t()?.to_dtype(DType::F32)?)?;
        let scores = candle_nn::ops::softmax_last_dim(&logits)?;
        let selected = scores.topk_unsorted(self.top_k)?;
        let ids = selected.indices.to_vec2::<u32>()?;
        let mut weights = selected.values.to_vec2::<f32>()?;
        if self.norm_topk_prob {
            for token_weights in &mut weights {
                let denom = token_weights.iter().sum::<f32>().max(1e-20);
                for weight in token_weights {
                    *weight = *weight / denom * self.routed_scaling_factor;
                }
            }
        } else {
            for token_weights in &mut weights {
                for weight in token_weights {
                    *weight *= self.routed_scaling_factor;
                }
            }
        }

        let mut output = flat.zeros_like()?;
        for (expert_id, expert) in self.experts.iter().enumerate() {
            let mut rows = Vec::new();
            let mut route_weights = Vec::new();
            for (row, selected_ids) in ids.iter().enumerate() {
                for (slot, &id) in selected_ids.iter().enumerate() {
                    if id as usize == expert_id {
                        rows.push(row as u32);
                        route_weights.push(weights[row][slot]);
                    }
                }
            }
            if rows.is_empty() {
                continue;
            }
            let row_ids = Tensor::from_vec(rows, (route_weights.len(),), &self.device)?;
            let selected_x = flat.index_select(&row_ids, 0)?;
            let expert_y = expert.forward(&selected_x)?;
            let route = Tensor::from_vec(route_weights, (row_ids.dim(0)?, 1), &self.device)?
                .to_dtype(self.dtype)?;
            let weighted = expert_y.broadcast_mul(&route)?;
            output = output.index_add(&row_ids, &weighted, 0)?;
        }
        output = output.reshape(shape)?;
        if let Some(shared) = &self.shared_experts {
            output = (output + shared.forward(x)?)?;
        }
        Ok(output)
    }
}

struct DecoderLayer {
    input_norm: RmsNorm,
    post_norm: RmsNorm,
    attention: SelfAttention,
    feed_forward: FeedForward,
}

impl DecoderLayer {
    fn new(
        cfg: &ModelConfig,
        layer: usize,
        cos: Tensor,
        sin: Tensor,
        vb: VarBuilder,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let feed_forward = if layer < cfg.first_k_dense_replace {
            FeedForward::Dense(Mlp::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                vb.pp("mlp"),
            )?)
        } else {
            FeedForward::Moe(Moe::new(cfg, vb.pp("mlp"), device, dtype)?)
        };
        Ok(Self {
            input_norm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_norm: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            attention: SelfAttention::new(cfg, cos, sin, vb.pp("self_attn"))?,
            feed_forward,
        })
    }

    fn forward(&mut self, x: &Tensor, position: usize) -> Result<Tensor> {
        let attention = self
            .attention
            .forward(&self.input_norm.forward(x)?, position)?;
        let x = (x + attention)?;
        let feed_forward = self.feed_forward.forward(&self.post_norm.forward(&x)?)?;
        (x + feed_forward).map_err(Into::into)
    }

    fn clear_cache(&mut self) {
        self.attention.clear_cache();
    }
}

pub(crate) struct LanguageModel {
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    hidden: usize,
}

impl LanguageModel {
    pub(crate) fn new(
        cfg: &ModelConfig,
        vb: VarBuilder,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let (cos, sin) = build_rope(cfg, dtype, device)?;
        let model_vb = vb.pp("model");
        let embed_tokens = embedding(129_280, cfg.hidden_size, model_vb.pp("embed_tokens"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for index in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::new(
                cfg,
                index,
                cos.clone(),
                sin.clone(),
                model_vb.pp("layers").pp(index),
                device,
                dtype,
            )?);
        }
        Ok(Self {
            embed_tokens,
            layers,
            norm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, model_vb.pp("norm"))?,
            lm_head: linear_no_bias(cfg.hidden_size, 129_280, vb.pp("lm_head"))?,
            hidden: cfg.hidden_size,
        })
    }

    pub(crate) fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.forward(ids).map_err(Into::into)
    }

    pub(crate) fn hidden_size(&self) -> usize {
        self.hidden
    }

    pub(crate) fn forward(&mut self, embeddings: &Tensor, position: usize) -> Result<Tensor> {
        let seq = embeddings.dim(1)?;
        let mut hidden = embeddings.clone();
        for layer in &mut self.layers {
            hidden = layer.forward(&hidden, position)?;
        }
        let hidden = self.norm.forward(&hidden)?;
        let hidden = hidden.narrow(1, seq - 1, 1)?;
        Ok(self.lm_head.forward(&hidden)?.to_dtype(DType::F32)?)
    }

    pub(crate) fn clear_cache(&mut self) {
        for layer in &mut self.layers {
            layer.clear_cache();
        }
    }
}

fn build_rope(cfg: &ModelConfig, dtype: DType, device: &Device) -> Result<(Tensor, Tensor)> {
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    let half_dim = head_dim / 2;
    let mut cos = Vec::with_capacity(cfg.max_position_embeddings * half_dim);
    let mut sin = Vec::with_capacity(cfg.max_position_embeddings * half_dim);
    for position in 0..cfg.max_position_embeddings {
        for index in 0..half_dim {
            let inv_freq = 1.0 / cfg.rope_theta.powf((2 * index) as f32 / head_dim as f32);
            let angle = position as f32 * inv_freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    let cos =
        Tensor::from_vec(cos, (cfg.max_position_embeddings, half_dim), device)?.to_dtype(dtype)?;
    let sin =
        Tensor::from_vec(sin, (cfg.max_position_embeddings, half_dim), device)?.to_dtype(dtype)?;
    Ok((cos, sin))
}
