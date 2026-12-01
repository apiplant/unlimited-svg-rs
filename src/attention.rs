use anyhow::Result;
use candle_core::{DType, Tensor};

/// Portable scaled dot-product attention for Candle devices. Candle's fused
/// `ops::sdpa` currently only has a Metal implementation, so use the regular
/// tensor operators for CPU and CUDA as well.
pub(crate) fn forward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    additive_bias: Option<&Tensor>,
    causal: bool,
) -> Result<Tensor> {
    let (_, _, query_len, head_dim) = q.dims4()?;
    let key_len = k.dim(2)?;
    let key_t = k.transpose(2, 3)?;
    let mut scores =
        (q.matmul(&key_t)? * (1.0 / (head_dim as f64).sqrt()))?.to_dtype(DType::F32)?;

    if let Some(bias) = additive_bias {
        scores = scores.broadcast_add(&bias.to_dtype(DType::F32)?)?;
    }
    if causal && query_len > 1 {
        let mut mask = vec![0f32; query_len * key_len];
        for query in 0..query_len {
            for key in query + 1..key_len {
                mask[query * key_len + key] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_vec(mask, (1, 1, query_len, key_len), q.device())?;
        scores = scores.broadcast_add(&mask)?;
    }

    let probabilities = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(q.dtype())?;
    probabilities.matmul(v).map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};

    use super::forward;

    #[test]
    fn causal_attention_does_not_read_future_values() -> anyhow::Result<()> {
        let q = Tensor::zeros((1, 1, 2, 1), DType::F32, &Device::Cpu)?;
        let k = Tensor::zeros((1, 1, 2, 1), DType::F32, &Device::Cpu)?;
        let v = Tensor::from_vec(vec![1f32, 3.0], (1, 1, 2, 1), &Device::Cpu)?;
        let actual = forward(&q, &k, &v, None, true)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!((actual[0] - 1.0).abs() < 1e-6);
        assert!((actual[1] - 2.0).abs() < 1e-6);
        Ok(())
    }
}
