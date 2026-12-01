//! Candle implementation of Baidu's Unlimited-SVG image-to-SVG model.
//!
//! The checkpoint combines SAM ViT-B, CLIP-L/14, a linear visual projector,
//! and a 12-layer DeepSeek-V2 MHA/MoE decoder.

mod attention;
mod config;
mod download;
mod language;
mod model_path;
#[cfg(feature = "server")]
pub mod server;
mod vision;

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use image::{imageops::FilterType, DynamicImage, GenericImageView, ImageDecoder, Rgb, RgbImage};
use tokenizers::Tokenizer;

use crate::{config::ModelConfig, language::LanguageModel, vision::VisionEncoder};

const IMAGE_TOKEN_ID: u32 = 128_815;
const BOS_TOKEN_ID: u32 = 0;
const EOS_TOKEN_ID: u32 = 1;
const IMAGE_SIDE: u32 = 2048;

/// A loaded Unlimited-SVG model.
pub struct UnlimitedSvg {
    language: LanguageModel,
    vision: VisionEncoder,
    tokenizer: Tokenizer,
    device: Device,
    dtype: DType,
    image_side: u32,
    max_position_embeddings: usize,
}

/// Output from one image conversion.
#[derive(Debug, Clone)]
pub struct SvgOutput {
    /// Full text decoded from the model.
    pub raw: String,
    /// Extracted SVG markup when the model emitted a complete `<svg>...</svg>` element.
    pub svg: Option<String>,
    /// Number of generated tokens, excluding the EOS stop token.
    pub tokens_generated: usize,
}

impl UnlimitedSvg {
    /// Resolve a local `weights/` snapshot or automatically download the
    /// official Hugging Face checkpoint into the user cache, then load it.
    pub fn from_pretrained(device: &Device, dtype: DType) -> Result<Self> {
        Self::from_pretrained_at(None, device, dtype)
    }

    /// Load from an explicit directory, local `weights/`, or the user cache.
    /// When no directory is supplied, a missing checkpoint is downloaded.
    pub fn from_pretrained_at(
        model_dir: Option<PathBuf>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Self::from_pretrained_at_with_image_side(model_dir, device, dtype, IMAGE_SIDE)
    }

    /// As [`Self::from_pretrained_at`], with an alternate square canvas size.
    pub fn from_pretrained_at_with_image_side(
        model_dir: Option<PathBuf>,
        device: &Device,
        dtype: DType,
        image_side: u32,
    ) -> Result<Self> {
        let model_dir = model_path::resolve(model_dir)?;
        Self::load_with_image_side(&model_dir, device, dtype, image_side)
            .with_context(|| format!("loading model from {}", model_dir.display()))
    }

    /// Load config, tokenizer and safetensors from a Hugging Face snapshot directory.
    ///
    /// The official checkpoint is BF16. Use [`DType::BF16`] for its intended precision.
    pub fn load<P: AsRef<Path>>(model_dir: P, device: &Device, dtype: DType) -> Result<Self> {
        Self::load_with_image_side(model_dir, device, dtype, IMAGE_SIDE)
    }

    /// As [`Self::load`], with an alternate square canvas size for memory constrained runs.
    /// The upstream model's published 2048-pixel inference path uses 1057 image slots;
    /// smaller sizes must be divisible by 64 and produce fewer image slots.
    pub fn load_with_image_side<P: AsRef<Path>>(
        model_dir: P,
        device: &Device,
        dtype: DType,
        image_side: u32,
    ) -> Result<Self> {
        if image_side < 256 || image_side > IMAGE_SIDE || image_side % 64 != 0 {
            bail!("image side must be a multiple of 64 between 256 and 2048");
        }
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        let config: ModelConfig = serde_json::from_slice(
            &std::fs::read(&config_path)
                .with_context(|| format!("reading {}", config_path.display()))?,
        )
        .context("parsing Unlimited-SVG config.json")?;
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!(e.to_string()))
            .with_context(|| format!("opening {}", tokenizer_path.display()))?;
        let weights = find_weights(model_dir)?;

        // mmap keeps the checkpoint out of a second full-size host allocation.
        let weight_paths = weights.iter().map(PathBuf::as_path).collect::<Vec<_>>();
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&weight_paths, dtype, device)? };
        let language = LanguageModel::new(&config, vb.clone(), dtype, device)?;
        let vision = VisionEncoder::new(vb, device)?;
        Ok(Self {
            language,
            vision,
            tokenizer,
            device: device.clone(),
            dtype,
            image_side,
            max_position_embeddings: config.max_position_embeddings,
        })
    }

    /// Convert one image to SVG. Generation is greedy and stops on EOS or `max_new_tokens`.
    pub fn infer<P: AsRef<Path>>(
        &mut self,
        image_path: P,
        prompt_suffix: &str,
        max_new_tokens: usize,
    ) -> Result<SvgOutput> {
        let mut decoder = image::ImageReader::open(image_path.as_ref())
            .with_context(|| format!("opening image {}", image_path.as_ref().display()))?
            .into_decoder()
            .context("creating image decoder")?;
        let orientation = decoder.orientation().context("reading image orientation")?;
        let mut image = DynamicImage::from_decoder(decoder).context("decoding input image")?;
        image.apply_orientation(orientation);
        self.infer_image(&image, prompt_suffix, max_new_tokens)
    }

    /// Convert encoded image bytes (PNG, JPEG, WebP, BMP, TIFF, or GIF) to SVG.
    pub fn infer_bytes(
        &mut self,
        bytes: &[u8],
        prompt_suffix: &str,
        max_new_tokens: usize,
    ) -> Result<SvgOutput> {
        let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .context("guessing input image format")?;
        let mut decoder = reader.into_decoder().context("creating image decoder")?;
        let orientation = decoder.orientation().context("reading image orientation")?;
        let mut image = DynamicImage::from_decoder(decoder).context("decoding input image")?;
        image.apply_orientation(orientation);
        self.infer_image(&image, prompt_suffix, max_new_tokens)
    }

    fn infer_image(
        &mut self,
        image: &DynamicImage,
        prompt_suffix: &str,
        max_new_tokens: usize,
    ) -> Result<SvgOutput> {
        let pixels = prepare_image(image, self.image_side, &self.device, self.dtype)?;
        let visual = self.vision.forward(&pixels, self.image_side as usize)?;

        // infer_hf.py formats the prompt as `<image> SVG:`. The image token itself
        // is replaced by one visual embedding per feature plus each row marker.
        let suffix = self
            .tokenizer
            .encode(prompt_suffix, false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let visual_tokens = visual.dim(0)?;
        let mut ids = Vec::with_capacity(1 + visual_tokens + suffix.get_ids().len());
        ids.push(BOS_TOKEN_ID);
        ids.extend(std::iter::repeat(IMAGE_TOKEN_ID).take(visual_tokens));
        ids.extend_from_slice(suffix.get_ids());

        let input_ids = Tensor::from_vec(
            ids,
            (1, 1 + visual_tokens + suffix.get_ids().len()),
            &self.device,
        )?;
        if input_ids.dim(1)? + max_new_tokens > self.max_position_embeddings {
            bail!(
                "prompt plus max_new_tokens exceeds the model context of {} tokens",
                self.max_position_embeddings
            );
        }
        let mut embeddings = self.language.embed(&input_ids)?;
        embeddings = embeddings.slice_assign(
            &[0..1, 1..1 + visual_tokens, 0..self.language.hidden_size()],
            &visual.unsqueeze(0)?,
        )?;

        self.language.clear_cache();
        let mut next_logits = self.language.forward(&embeddings, 0)?;
        let mut generated = Vec::with_capacity(max_new_tokens.min(2048));
        let mut past_len = input_ids.dim(1)?;
        for _ in 0..max_new_tokens {
            let next = next_logits
                .argmax(candle_core::D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?[0];
            if next == EOS_TOKEN_ID {
                break;
            }
            generated.push(next);
            let one = Tensor::from_vec(vec![next], (1, 1), &self.device)?;
            let one_embed = self.language.embed(&one)?;
            next_logits = self.language.forward(&one_embed, past_len)?;
            past_len += 1;
        }
        let tokens_generated = generated.len();
        let raw = self
            .tokenizer
            .decode(&generated, false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .trim()
            .to_owned();
        let svg = extract_svg(&raw);
        Ok(SvgOutput {
            raw,
            svg,
            tokens_generated,
        })
    }
}

fn find_weights(model_dir: &Path) -> Result<Vec<PathBuf>> {
    let candidates = ["model.safetensors", "model-00001-of-000001.safetensors"];
    for candidate in candidates {
        let path = model_dir.join(candidate);
        if path.is_file() {
            return Ok(vec![path]);
        }
    }
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let index: serde_json::Value = serde_json::from_slice(&std::fs::read(index_path)?)?;
        let map = index
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .context("safetensors index has no weight_map")?;
        let mut shards = map
            .values()
            .filter_map(serde_json::Value::as_str)
            .map(|name| model_dir.join(name))
            .collect::<Vec<_>>();
        shards.sort();
        shards.dedup();
        if !shards.is_empty() && shards.iter().all(|p| p.is_file()) {
            return Ok(shards);
        }
    }
    bail!(
        "no complete model.safetensors checkpoint found under {}",
        model_dir.display()
    )
}

fn prepare_image(image: &DynamicImage, side: u32, device: &Device, dtype: DType) -> Result<Tensor> {
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        bail!("input image has zero width or height");
    }
    let rgb = flatten_alpha(image);
    let scale = (side as f64 / width as f64).min(side as f64 / height as f64);
    let resized_w = ((width as f64 * scale).round() as u32).max(1).min(side);
    let resized_h = ((height as f64 * scale).round() as u32).max(1).min(side);
    let resized = image::imageops::resize(&rgb, resized_w, resized_h, FilterType::CatmullRom);
    let mut canvas = RgbImage::from_pixel(side, side, Rgb([127, 127, 127]));
    let left = (side - resized_w) / 2;
    let top = (side - resized_h) / 2;
    image::imageops::replace(&mut canvas, &resized, left as i64, top as i64);

    let mut chw = vec![0f32; (3 * side * side) as usize];
    let plane = (side * side) as usize;
    for (x, y, pixel) in canvas.enumerate_pixels() {
        let offset = (y * side + x) as usize;
        for channel in 0..3 {
            chw[channel * plane + offset] = pixel[channel] as f32 / 127.5 - 1.0;
        }
    }
    Ok(Tensor::from_vec(chw, (1, 3, side as usize, side as usize), device)?.to_dtype(dtype)?)
}

fn extract_svg(raw: &str) -> Option<String> {
    let start = raw.match_indices("<svg").find_map(|(start, _)| {
        let next = raw[start + 4..].chars().next()?;
        (next.is_whitespace() || next == '>' || next == '/').then_some(start)
    })?;
    let end = raw[start..].find("</svg>")? + start + "</svg>".len();
    Some(raw[start..end].to_owned())
}

fn flatten_alpha(image: &DynamicImage) -> RgbImage {
    let rgba = image.to_rgba8();
    let mut out = RgbImage::new(rgba.width(), rgba.height());
    for (x, y, pixel) in rgba.enumerate_pixels() {
        let alpha = pixel[3] as u16;
        let mut rgb = [255u8; 3];
        for channel in 0..3 {
            rgb[channel] =
                ((pixel[channel] as u16 * alpha + 255 * (255 - alpha) + 127) / 255) as u8;
        }
        out.put_pixel(x, y, Rgb(rgb));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::extract_svg;

    #[test]
    fn extracts_one_complete_svg_element() {
        assert_eq!(
            extract_svg("prefix<svg viewBox=\"0 0 1 1\"><path/></svg>suffix"),
            Some("<svg viewBox=\"0 0 1 1\"><path/></svg>".to_owned())
        );
        assert_eq!(extract_svg("<svg><path/>"), None);
        assert_eq!(extract_svg("no vector output"), None);
    }
}
