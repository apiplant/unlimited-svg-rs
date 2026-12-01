use candle_core::{DType, Device};
use unlimited_svg::UnlimitedSvg;

fn main() -> anyhow::Result<()> {
    let mut model = UnlimitedSvg::from_pretrained(&Device::Cpu, DType::BF16)?;
    let output = model.infer("input.png", " SVG:", 8192)?;
    if let Some(svg) = output.svg {
        std::fs::write("output.svg", svg)?;
    } else {
        anyhow::bail!("the model did not emit a complete SVG element");
    }
    Ok(())
}
