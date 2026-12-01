use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device};
use clap::{Parser, Subcommand};
use unlimited_svg::UnlimitedSvg;

#[derive(Debug, Parser)]
#[command(
    name = "unlimited-svg",
    version,
    about = "Convert an image to editable SVG with Candle"
)]
struct Args {
    /// Path to a local Hugging Face model snapshot directory. Defaults to
    /// `weights/`, then the user cache; a missing cached model is downloaded.
    #[arg(long, env = "UNLIMITED_SVG_MODEL")]
    model_dir: Option<PathBuf>,

    /// Image to convert.
    image: Option<PathBuf>,

    /// Output SVG path. Raw generation is saved beside it as `<output>.txt`.
    #[arg(short, long, default_value = "output.svg")]
    output: PathBuf,

    /// Text after the image marker. The upstream prompt is `<image> SVG:`.
    #[arg(long, default_value = " SVG:")]
    prompt: String,

    /// Maximum number of generated tokens (upstream allows up to 30,000).
    #[arg(long, default_value_t = 30000)]
    max_new_tokens: usize,

    /// Square model canvas; upstream inference uses 2048.
    #[arg(long, default_value_t = 2048)]
    image_side: u32,

    /// Compute device: auto, cpu, cuda, or metal where compiled in.
    /// Auto prefers an available CUDA device, then Metal, then CPU.
    #[arg(long, default_value = "auto")]
    device: String,

    /// CPU worker threads; defaults to min(8, available parallelism).
    #[arg(long, env = "UNLIMITED_SVG_THREADS")]
    threads: Option<usize>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Serve image-to-SVG inference over HTTP (`POST /v1/svg`, `GET /health`).
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// Waiting slots on top of the one in-flight request.
        #[arg(long, default_value_t = 4)]
        max_queued: usize,
    },
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.threads == Some(0) {
        bail!("--threads must be at least 1");
    }
    let device = select_device(&args.device)?;
    if matches!(&device, Device::Cpu) {
        // Candle's Rayon pool reads this lazily on the first tensor op. Cap it
        // by default because this model has many serial, relatively small ops.
        let threads = args.threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(8)
                .min(8)
        });
        if std::env::var_os("RAYON_NUM_THREADS").is_none() {
            std::env::set_var("RAYON_NUM_THREADS", threads.to_string());
        }
    }
    let load_started = Instant::now();
    let model = UnlimitedSvg::from_pretrained_at_with_image_side(
        args.model_dir,
        &device,
        DType::BF16,
        args.image_side,
    )?;
    eprintln!("Loaded model in {:.2?}", load_started.elapsed());

    #[cfg(feature = "server")]
    if let Some(Command::Serve {
        host,
        port,
        max_queued,
    }) = args.command
    {
        let config = unlimited_svg::server::ServerConfig {
            max_queued,
            prompt: args.prompt,
            max_new_tokens: args.max_new_tokens,
        };
        return ntex::rt::System::new("unlimited-svg", ntex::rt::DefaultRuntime).block_on(
            async move {
                let server =
                    unlimited_svg::server::start_server(&host, port, model, config).await?;
                eprintln!("Unlimited-SVG listening on http://{host}:{}", server.port);
                server.wait().await;
                Ok(())
            },
        );
    }

    #[cfg(not(feature = "server"))]
    if matches!(&args.command, Some(Command::Serve { .. })) {
        bail!(
            "this binary was built without the `server` feature; rebuild with `--features server`"
        );
    }

    let image = args
        .image
        .context("provide an image path or use the `serve` subcommand")?;
    let mut model = model;
    let infer_started = Instant::now();
    let result = model.infer(&image, &args.prompt, args.max_new_tokens)?;
    let elapsed = infer_started.elapsed();
    let token_rate = result.tokens_generated as f64 / elapsed.as_secs_f64().max(1e-9);
    eprintln!(
        "Generated {} tokens in {:.2?} ({token_rate:.1} tokens/s)",
        result.tokens_generated, elapsed
    );

    let raw_path = args.output.with_extension("txt");
    std::fs::write(&raw_path, &result.raw)
        .with_context(|| format!("writing raw output to {}", raw_path.display()))?;
    let Some(svg) = result.svg else {
        bail!(
            "model did not emit a complete <svg> element; raw output is in {}",
            raw_path.display()
        );
    };
    std::fs::write(&args.output, svg)
        .with_context(|| format!("writing SVG to {}", args.output.display()))?;
    println!("Wrote {}", args.output.display());
    Ok(())
}

fn select_device(name: &str) -> Result<Device> {
    match name {
        "auto" => Ok(automatic_device()),
        "cpu" => Ok(Device::Cpu),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                return Device::new_cuda(0).context("creating CUDA device 0");
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("CUDA support is disabled; rebuild with --features cuda")
            }
        }
        "metal" => {
            #[cfg(feature = "metal")]
            {
                return Device::new_metal(0).context("creating Metal device 0");
            }
            #[cfg(not(feature = "metal"))]
            {
                bail!("Metal support is disabled; rebuild with --features metal")
            }
        }
        other => bail!("unknown device {other:?}; choose auto, cpu, cuda, or metal"),
    }
}

fn automatic_device() -> Device {
    #[cfg(feature = "cuda")]
    match Device::new_cuda(0) {
        Ok(device) => {
            eprintln!("Using CUDA device 0");
            return device;
        }
        Err(error) => eprintln!("CUDA is unavailable ({error}); trying the next device"),
    }

    #[cfg(feature = "metal")]
    match Device::new_metal(0) {
        Ok(device) => {
            eprintln!("Using Metal device 0");
            return device;
        }
        Err(error) => eprintln!("Metal is unavailable ({error}); using CPU"),
    }

    eprintln!("Using CPU");
    Device::Cpu
}
