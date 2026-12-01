use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{
    conv2d, conv2d_no_bias, layer_norm, linear, Conv2d, Conv2dConfig, LayerNorm, Linear, Module,
    VarBuilder,
};

const SAM_WIDTH: usize = 768;
const SAM_HEADS: usize = 12;
const SAM_LAYERS: usize = 12;
const SAM_WINDOW: usize = 14;
const CLIP_WIDTH: usize = 1024;
const CLIP_HEADS: usize = 16;
const CLIP_LAYERS: usize = 24;
const PROJECTED_WIDTH: usize = 1280;

pub(crate) struct VisionEncoder {
    sam: SamImageEncoder,
    clip: ClipVisionTransformer,
    projector: Linear,
    image_newline: Tensor,
    view_separator: Tensor,
    device: Device,
}

impl VisionEncoder {
    pub(crate) fn new(vb: VarBuilder, device: &Device) -> Result<Self> {
        let model = vb.pp("model");
        Ok(Self {
            sam: SamImageEncoder::new(model.pp("sam_model"))?,
            clip: ClipVisionTransformer::new(model.pp("vision_model"))?,
            projector: linear(2048, PROJECTED_WIDTH, model.pp("projector").pp("layers"))?,
            image_newline: model.get(PROJECTED_WIDTH, "image_newline")?,
            view_separator: model.get(PROJECTED_WIDTH, "view_seperator")?,
            device: device.clone(),
        })
    }

    pub(crate) fn forward(&self, image: &Tensor, side: usize) -> Result<Tensor> {
        if side % 64 != 0 {
            bail!("vision image side must be divisible by 64")
        }
        let sam_features = self.sam.forward(image)?;
        let clip_features = self.clip.forward(&sam_features)?;
        let (batch, channels, height, width) = sam_features.dims4()?;
        let sam_tokens = sam_features
            .reshape((batch, channels, height * width))?
            .transpose(1, 2)?;
        let clip_tokens = clip_features.narrow(1, 1, height * width)?;
        let joint = Tensor::cat(&[&clip_tokens, &sam_tokens], D::Minus1)?;
        let projected = self.projector.forward(&joint)?.squeeze(0)?.reshape((
            height,
            width,
            PROJECTED_WIDTH,
        ))?;

        let newline = self.image_newline.to_device(&self.device)?;
        let mut rows = Vec::with_capacity(height);
        for row_idx in 0..height {
            let row = projected.narrow(0, row_idx, 1)?.squeeze(0)?;
            rows.push(Tensor::cat(&[&row, &newline.unsqueeze(0)?], 0)?);
        }
        let rows = Tensor::cat(&rows.iter().collect::<Vec<_>>(), 0)?;
        Tensor::cat(&[&rows, &self.view_separator.unsqueeze(0)?], 0).map_err(Into::into)
    }
}

struct SamImageEncoder {
    patch_embed: Conv2d,
    pos_embed: Tensor,
    blocks: Vec<SamBlock>,
    neck_conv1: Conv2d,
    neck_norm1: LayerNorm,
    neck_conv2: Conv2d,
    neck_norm2: LayerNorm,
    downsample1: Conv2d,
    downsample2: Conv2d,
}

impl SamImageEncoder {
    fn new(vb: VarBuilder) -> Result<Self> {
        let mut blocks = Vec::with_capacity(SAM_LAYERS);
        for index in 0..SAM_LAYERS {
            blocks.push(SamBlock::new(index, vb.pp("blocks").pp(index))?);
        }
        Ok(Self {
            patch_embed: conv2d(
                3,
                SAM_WIDTH,
                16,
                Conv2dConfig {
                    stride: 16,
                    ..Default::default()
                },
                vb.pp("patch_embed").pp("proj"),
            )?,
            pos_embed: vb.get((1, 64, 64, SAM_WIDTH), "pos_embed")?,
            blocks,
            neck_conv1: conv2d_no_bias(
                SAM_WIDTH,
                256,
                1,
                Conv2dConfig::default(),
                vb.pp("neck").pp(0),
            )?,
            neck_norm1: layer_norm(256, 1e-6, vb.pp("neck").pp(1))?,
            neck_conv2: conv2d_no_bias(
                256,
                256,
                3,
                Conv2dConfig {
                    padding: 1,
                    ..Default::default()
                },
                vb.pp("neck").pp(2),
            )?,
            neck_norm2: layer_norm(256, 1e-6, vb.pp("neck").pp(3))?,
            downsample1: conv2d_no_bias(
                256,
                512,
                3,
                Conv2dConfig {
                    stride: 2,
                    padding: 1,
                    ..Default::default()
                },
                vb.pp("net_2"),
            )?,
            downsample2: conv2d_no_bias(
                512,
                1024,
                3,
                Conv2dConfig {
                    stride: 2,
                    padding: 1,
                    ..Default::default()
                },
                vb.pp("net_3"),
            )?,
        })
    }

    fn forward(&self, image: &Tensor) -> Result<Tensor> {
        let mut x = self.patch_embed.forward(image)?;
        let (_, _, grid_h, grid_w) = x.dims4()?;
        x = x.transpose(1, 2)?.transpose(2, 3)?;
        let pos_nchw = self.pos_embed.permute((0, 3, 1, 2))?;
        let pos = resize_bicubic2d(&pos_nchw, grid_h, grid_w)?.permute((0, 2, 3, 1))?;
        x = x.broadcast_add(&pos)?;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }

        let x = x.permute((0, 3, 1, 2))?;
        let x = self.neck_conv1.forward(&x)?;
        let x = norm_nchw(&self.neck_norm1, &x)?;
        let x = self.neck_conv2.forward(&x)?;
        let x = norm_nchw(&self.neck_norm2, &x)?;
        let x = self.downsample1.forward(&x)?;
        self.downsample2.forward(&x).map_err(Into::into)
    }
}

struct SamBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    attention: SamAttention,
    lin1: Linear,
    lin2: Linear,
    window_size: usize,
}

impl SamBlock {
    fn new(index: usize, vb: VarBuilder) -> Result<Self> {
        let window_size = if [2, 5, 8, 11].contains(&index) {
            0
        } else {
            SAM_WINDOW
        };
        Ok(Self {
            norm1: layer_norm(SAM_WIDTH, 1e-6, vb.pp("norm1"))?,
            norm2: layer_norm(SAM_WIDTH, 1e-6, vb.pp("norm2"))?,
            attention: SamAttention::new(window_size, vb.pp("attn"))?,
            lin1: linear(SAM_WIDTH, SAM_WIDTH * 4, vb.pp("mlp").pp("lin1"))?,
            lin2: linear(SAM_WIDTH * 4, SAM_WIDTH, vb.pp("mlp").pp("lin2"))?,
            window_size,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, height, width, channels) = x.dims4()?;
        let normalized = self.norm1.forward(x)?;
        let (attn_input, padded_hw) = if self.window_size > 0 {
            partition_windows(&normalized, self.window_size)?
        } else {
            (
                normalized.reshape((batch, height * width, channels))?,
                (height, width),
            )
        };
        let (attn_h, attn_w) = if self.window_size > 0 {
            (self.window_size, self.window_size)
        } else {
            (height, width)
        };
        let attention = self.attention.forward(&attn_input, attn_h, attn_w)?;
        let attention = if self.window_size > 0 {
            unpartition_windows(
                &attention,
                batch,
                padded_hw,
                height,
                width,
                self.window_size,
            )?
        } else {
            attention.reshape((batch, height, width, channels))?
        };
        let x = (x + attention)?;
        let mlp = self.lin2.forward(
            &self
                .lin1
                .forward(&self.norm2.forward(&x)?)?
                .apply(&candle_nn::Activation::Gelu)?,
        )?;
        (x + mlp).map_err(Into::into)
    }
}

struct SamAttention {
    qkv: Linear,
    proj: Linear,
    rel_pos_h: Tensor,
    rel_pos_w: Tensor,
    window_size: usize,
}

impl SamAttention {
    fn new(window_size: usize, vb: VarBuilder) -> Result<Self> {
        let head_dim = SAM_WIDTH / SAM_HEADS;
        // SAM's local-attention blocks store relative positions for their
        // 14x14 window (2*14-1 entries); only global-attention blocks store
        // positions for the full 64x64 training grid.
        let rel_pos_size = if window_size > 0 {
            2 * window_size - 1
        } else {
            2 * (1024 / 16) - 1
        };
        Ok(Self {
            qkv: linear(SAM_WIDTH, SAM_WIDTH * 3, vb.pp("qkv"))?,
            proj: linear(SAM_WIDTH, SAM_WIDTH, vb.pp("proj"))?,
            rel_pos_h: vb.get((rel_pos_size, head_dim), "rel_pos_h")?,
            rel_pos_w: vb.get((rel_pos_size, head_dim), "rel_pos_w")?,
            window_size,
        })
    }

    fn forward(&self, x: &Tensor, height: usize, width: usize) -> Result<Tensor> {
        let (batch, seq, _) = x.dims3()?;
        let head_dim = SAM_WIDTH / SAM_HEADS;
        let qkv = self
            .qkv
            .forward(x)?
            .reshape((batch, seq, 3, SAM_HEADS, head_dim))?
            .transpose(1, 3)?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.contiguous()?;
        // Compute decomposed SAM relative biases over the height and width
        // axes separately. Expanding rel-pos vectors across every 2D key
        // before the dot product repeats each calculation `width`/`height`
        // times and becomes prohibitively expensive at 2048px.
        let rel_h = relative_position_bias_axis(&q, &self.rel_pos_h, height, width, true)?;
        let rel_w = relative_position_bias_axis(&q, &self.rel_pos_w, height, width, false)?;

        let chunk = if self.window_size > 0 { 32 } else { 64 };
        let mut outputs = Vec::new();
        for start in (0..seq).step_by(chunk) {
            let count = chunk.min(seq - start);
            let q_part = q.narrow(2, start, count)?.contiguous()?;
            let bias = expand_relative_position_bias(&rel_h, &rel_w, start, count, height, width)?;
            outputs.push(crate::attention::forward(
                &q_part,
                &k,
                &v,
                Some(&bias),
                false,
            )?);
        }
        let attended = Tensor::cat(&outputs.iter().collect::<Vec<_>>(), 2)?;
        let attended = attended
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq, SAM_WIDTH))?;
        self.proj.forward(&attended).map_err(Into::into)
    }
}

struct ClipVisionTransformer {
    class_embedding: Tensor,
    position_embedding: Tensor,
    pre_layer_norm: LayerNorm,
    layers: Vec<ClipEncoderLayer>,
}

impl ClipVisionTransformer {
    fn new(vb: VarBuilder) -> Result<Self> {
        let mut layers = Vec::with_capacity(CLIP_LAYERS);
        for index in 0..CLIP_LAYERS {
            layers.push(ClipEncoderLayer::new(
                vb.pp("transformer").pp("layers").pp(index),
            )?);
        }
        Ok(Self {
            class_embedding: vb.pp("embeddings").get(CLIP_WIDTH, "class_embedding")?,
            position_embedding: vb
                .pp("embeddings")
                .pp("position_embedding")
                .get((257, CLIP_WIDTH), "weight")?,
            pre_layer_norm: layer_norm(CLIP_WIDTH, 1e-5, vb.pp("pre_layrnorm"))?,
            layers,
        })
    }

    fn forward(&self, patch_features: &Tensor) -> Result<Tensor> {
        let (batch, _, height, width) = patch_features.dims4()?;
        let patches = patch_features.flatten(2, 3)?.transpose(1, 2)?;
        let cls = self
            .class_embedding
            .reshape((1, 1, CLIP_WIDTH))?
            .broadcast_as((batch, 1, CLIP_WIDTH))?;
        let mut x = Tensor::cat(&[&cls, &patches], 1)?;
        let pos_cls = self.position_embedding.narrow(0, 0, 1)?;
        let pos_patch_nchw = self
            .position_embedding
            .narrow(0, 1, 256)?
            .reshape((1, 16, 16, CLIP_WIDTH))?
            .permute((0, 3, 1, 2))?;
        let pos_patch = resize_bicubic2d(&pos_patch_nchw, height, width)?
            .permute((0, 2, 3, 1))?
            .reshape((height * width, CLIP_WIDTH))?;
        let pos = Tensor::cat(&[&pos_cls, &pos_patch], 0)?.unsqueeze(0)?;
        x = self.pre_layer_norm.forward(&x.broadcast_add(&pos)?)?;
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        Ok(x)
    }
}

struct ClipEncoderLayer {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: Linear,
    out_proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

impl ClipEncoderLayer {
    fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: layer_norm(CLIP_WIDTH, 1e-5, vb.pp("layer_norm1"))?,
            norm2: layer_norm(CLIP_WIDTH, 1e-5, vb.pp("layer_norm2"))?,
            qkv: linear(
                CLIP_WIDTH,
                CLIP_WIDTH * 3,
                vb.pp("self_attn").pp("qkv_proj"),
            )?,
            out_proj: linear(CLIP_WIDTH, CLIP_WIDTH, vb.pp("self_attn").pp("out_proj"))?,
            fc1: linear(CLIP_WIDTH, CLIP_WIDTH * 4, vb.pp("mlp").pp("fc1"))?,
            fc2: linear(CLIP_WIDTH * 4, CLIP_WIDTH, vb.pp("mlp").pp("fc2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, seq, _) = x.dims3()?;
        let qkv = self
            .qkv
            .forward(&self.norm1.forward(x)?)?
            .reshape((batch, seq, 3, CLIP_HEADS, CLIP_WIDTH / CLIP_HEADS))?
            .transpose(1, 3)?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.contiguous()?;
        let attended = crate::attention::forward(&q, &k, &v, None, false)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq, CLIP_WIDTH))?;
        let x = (x + self.out_proj.forward(&attended)?)?;
        let hidden = self.fc1.forward(&self.norm2.forward(&x)?)?;
        // deepencoder.py uses CLIP's QuickGELU (x * sigmoid(1.702*x)).
        let hidden = hidden.broadcast_mul(&candle_nn::ops::sigmoid(&(hidden.clone() * 1.702)?)?)?;
        (x + self.fc2.forward(&hidden)?).map_err(Into::into)
    }
}

fn norm_nchw(norm: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    norm.forward(&x.permute((0, 2, 3, 1))?)?
        .permute((0, 3, 1, 2))
        .map_err(Into::into)
}

fn partition_windows(x: &Tensor, window: usize) -> Result<(Tensor, (usize, usize))> {
    let (batch, height, width, channels) = x.dims4()?;
    let padded_h = height.div_ceil(window) * window;
    let padded_w = width.div_ceil(window) * window;
    let x = x
        .pad_with_zeros(1, 0, padded_h - height)?
        .pad_with_zeros(2, 0, padded_w - width)?
        .reshape((
            batch,
            padded_h / window,
            window,
            padded_w / window,
            window,
            channels,
        ))?
        .transpose(2, 3)?
        .contiguous()?
        .reshape((
            batch * (padded_h / window) * (padded_w / window),
            window * window,
            channels,
        ))?;
    Ok((x, (padded_h, padded_w)))
}

fn unpartition_windows(
    windows: &Tensor,
    batch: usize,
    padded_hw: (usize, usize),
    height: usize,
    width: usize,
    window: usize,
) -> Result<Tensor> {
    let (padded_h, padded_w) = padded_hw;
    let channels = windows.dim(2)?;
    windows
        .reshape((
            batch,
            padded_h / window,
            padded_w / window,
            window,
            window,
            channels,
        ))?
        .transpose(2, 3)?
        .contiguous()?
        .reshape((batch, padded_h, padded_w, channels))?
        .narrow(1, 0, height)?
        .narrow(2, 0, width)
        .map_err(Into::into)
}

fn resize_rel_pos(pos: &Tensor, target: usize) -> Result<Tensor> {
    let source = pos.dim(0)?;
    if source == target {
        return Ok(pos.clone());
    }
    let dim = pos.dim(1)?;
    pos.to_dtype(DType::F32)?
        .reshape((1, source, dim))?
        .transpose(1, 2)?
        .unsqueeze(2)?
        .upsample_bilinear2d(1, target, false)?
        .squeeze(0)?
        .squeeze(1)?
        .transpose(0, 1)?
        .to_dtype(pos.dtype())
        .map_err(Into::into)
}

/// PyTorch-compatible bicubic interpolation for the upsampled absolute position grids.
/// `ImageOps` and Candle both use `align_corners=false`; SAM/CLIP only upsample these grids.
fn resize_bicubic2d(x: &Tensor, target_h: usize, target_w: usize) -> Result<Tensor> {
    let (batch, channels, height, width) = x.dims4()?;
    if height == target_h && width == target_w {
        return Ok(x.clone());
    }
    let device = x.device();
    let h_weights = cubic_weights(height, target_h);
    let w_weights = cubic_weights(width, target_w);
    let h_weights = Tensor::from_vec(h_weights, (height, target_h), device)?;
    let w_weights = Tensor::from_vec(w_weights, (width, target_w), device)?;
    let h_resized = x
        .to_dtype(DType::F32)?
        .transpose(2, 3)?
        .contiguous()?
        .reshape((batch * channels * width, height))?
        .matmul(&h_weights)?
        .reshape((batch, channels, width, target_h))?
        .transpose(2, 3)?
        .contiguous()?;
    h_resized
        .reshape((batch * channels * target_h, width))?
        .matmul(&w_weights)?
        .reshape((batch, channels, target_h, target_w))?
        .to_dtype(x.dtype())
        .map_err(Into::into)
}

fn cubic_weights(source: usize, target: usize) -> Vec<f32> {
    let mut weights = vec![0f32; source * target];
    let scale = source as f64 / target as f64;
    let filter_scale = scale.max(1.0);
    for output in 0..target {
        let center = (output as f64 + 0.5) * scale - 0.5;
        let support = 2.0 * filter_scale;
        let first = (center - support).ceil() as isize;
        let last = (center + support).floor() as isize;
        let mut sum = 0.0f64;
        for tap in first..=last {
            let distance = (center - tap as f64) / filter_scale;
            let weight = cubic_kernel(distance) / filter_scale;
            let index = tap.clamp(0, source as isize - 1) as usize;
            weights[index * target + output] += weight as f32;
            sum += weight;
        }
        if sum != 0.0 {
            for input in 0..source {
                weights[input * target + output] /= sum as f32;
            }
        }
    }
    weights
}

fn cubic_kernel(distance: f64) -> f64 {
    // Keys cubic convolution used by PyTorch's bicubic interpolation (a = -0.75).
    let a = -0.75;
    let distance = distance.abs();
    if distance <= 1.0 {
        (a + 2.0) * distance.powi(3) - (a + 3.0) * distance.powi(2) + 1.0
    } else if distance < 2.0 {
        a * distance.powi(3) - 5.0 * a * distance.powi(2) + 8.0 * a * distance - 4.0 * a
    } else {
        0.0
    }
}

fn relative_position_bias_axis(
    q: &Tensor,
    relative_positions: &Tensor,
    height: usize,
    width: usize,
    vertical: bool,
) -> Result<Tensor> {
    let (batch, heads, seq, dim) = q.dims4()?;
    let axis_size = if vertical { height } else { width };
    if seq != height * width {
        bail!("SAM attention sequence does not match its spatial grid")
    }

    let relative_positions = resize_rel_pos(relative_positions, 2 * axis_size - 1)?;
    let mut indices = Vec::with_capacity(axis_size * axis_size);
    for query in 0..axis_size {
        for key in 0..axis_size {
            indices.push((query as isize - key as isize + axis_size as isize - 1) as u32);
        }
    }
    let indices = Tensor::from_vec(indices, (axis_size * axis_size,), q.device())?;
    let relative_positions = relative_positions
        .index_select(&indices, 0)?
        .reshape((axis_size, axis_size, dim))?
        .transpose(1, 2)?;
    let q_grid = q.reshape((batch, heads, height, width, dim))?;

    let (q_rows, relative_rows) = if vertical {
        (
            q_grid.reshape((batch * heads * height, width, dim))?,
            relative_positions
                .unsqueeze(0)?
                .broadcast_as((batch * heads, height, dim, height))?
                .contiguous()?
                .reshape((batch * heads * height, dim, height))?,
        )
    } else {
        (
            q_grid
                .transpose(2, 3)?
                .contiguous()?
                .reshape((batch * heads * width, height, dim))?,
            relative_positions
                .unsqueeze(0)?
                .broadcast_as((batch * heads, width, dim, width))?
                .contiguous()?
                .reshape((batch * heads * width, dim, width))?,
        )
    };
    let bias = q_rows.matmul(&relative_rows)?;
    let bias = if vertical {
        bias.reshape((batch, heads, height, width, height))?
            .reshape((batch, heads, seq, height))?
    } else {
        bias.reshape((batch, heads, width, height, width))?
            .transpose(2, 3)?
            .contiguous()?
            .reshape((batch, heads, seq, width))?
    };
    Ok(bias)
}

fn expand_relative_position_bias(
    rel_h: &Tensor,
    rel_w: &Tensor,
    start: usize,
    query_count: usize,
    height: usize,
    width: usize,
) -> Result<Tensor> {
    let (batch, heads, _, _) = rel_h.dims4()?;
    let h_bias =
        rel_h
            .narrow(2, start, query_count)?
            .reshape((batch, heads, query_count, height, 1))?;
    let w_bias =
        rel_w
            .narrow(2, start, query_count)?
            .reshape((batch, heads, query_count, 1, width))?;
    h_bias
        .broadcast_add(&w_bias)?
        .contiguous()?
        .reshape((batch, heads, query_count, height * width))
        .map_err(Into::into)
}
