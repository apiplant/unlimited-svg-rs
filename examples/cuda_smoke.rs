use anyhow::Result;

fn main() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::{DType, Device, Tensor};

        let device = Device::new_cuda(0)?;
        let lhs = Tensor::ones((32, 32), DType::F32, &device)?;
        let rhs = Tensor::ones((32, 32), DType::F32, &device)?;
        let sum = lhs.matmul(&rhs)?.sum_all()?.to_scalar::<f32>()?;
        anyhow::ensure!(sum == 32768.0, "unexpected CUDA result: {sum}");
        println!("CUDA matmul passed on {:?}", device.location());
        return Ok(());
    }

    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("build with `--features cuda` to run the CUDA smoke example")
}
