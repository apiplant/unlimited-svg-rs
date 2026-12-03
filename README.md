# unlimited-svg-rs

Candle inference for [Baidu Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG), an image-to-editable-SVG model. The Rust port includes the SAM ViT-B encoder, CLIP-L vision transformer, visual projector, and DeepSeek-V2 MHA/MoE decoder.

The upstream BF16 checkpoint is about 6.7 GB. CUDA is recommended for practical inference; CPU is available for portable builds. The model weights retain the upstream repository license; see [LICENSE](LICENSE) and the Hugging Face model card.

## Install and run

Install the CPU build with Homebrew, apt, or pacman. The model checkpoint is
downloaded on first use and cached in your user directory.

### Homebrew

```sh
brew tap apiplant/tap
brew install apiplant/tap/unlimited-svg-rs
```

### Debian and Ubuntu

Add the signed ApiPlant apt repository once, then install the CPU package:

```sh
curl -fsSL https://apt.apiplant.com/apiplant-archive-keyring.gpg | sudo tee /usr/share/keyrings/apiplant.gpg >/dev/null
echo 'deb [signed-by=/usr/share/keyrings/apiplant.gpg] https://apt.apiplant.com stable main' | sudo tee /etc/apt/sources.list.d/apiplant.list >/dev/null
sudo apt update
sudo apt install unlimited-svg-rs
```

The CUDA-enabled package is `unlimited-svg-rs-cuda`; it needs the NVIDIA
driver and CUDA 12.1 runtime packages from NVIDIA's apt repository.

### Arch Linux

Add the signed ApiPlant pacman repository once, then install:

```sh
curl -fsSL https://apiplant.github.io/pacman/apiplant.gpg -o /tmp/apiplant.gpg
keyid=$(gpg --show-keys --with-colons /tmp/apiplant.gpg | awk -F: '/^pub:/ {print $5; exit}')
sudo pacman-key --add /tmp/apiplant.gpg
sudo pacman-key --finger "$keyid" && sudo pacman-key --lsign-key "$keyid"
printf '\n[apiplant]\nSigLevel = Required DatabaseOptional\nServer = https://apiplant.github.io/pacman/$arch\n' | sudo tee -a /etc/pacman.conf >/dev/null
sudo pacman -Sy unlimited-svg-rs
```

The commands above use CPU inference. On Linux x86_64 with an NVIDIA driver
and CUDA 12.1 runtime, the apt package is `unlimited-svg-rs-cuda`. The CUDA
archive is also available on the [GitHub releases](https://github.com/apiplant/unlimited-svg-rs/releases) page.

The CLI downloads the official checkpoint on first use and reuses it on later
runs. To convert an image or start the local app after installation:

```sh
unlimited-svg input.png --output output.svg
unlimited-svg serve --host 127.0.0.1 --port 8000
```

Device selection defaults to auto: CUDA when compiled and available, then
Metal when compiled, then CPU. Weights default to BF16.

## Build from source

The source build is useful for contributors and systems outside the package
matrix. CUDA is optional at compile time; on Apple Silicon, use Metal:

```sh
cargo run --release --features cuda -- input.png --output output.svg
cargo run --release --features metal -- --device metal input.png
```

Model files are cached under `$XDG_CACHE_HOME/unlimited-svg-rs/baidu/Unlimited-SVG/<revision>`, or `~/.cache/unlimited-svg-rs/baidu/Unlimited-SVG/<revision>` when `XDG_CACHE_HOME` is unset. The downloader pins one Hugging Face revision so config, tokenizer, and weights stay in sync. `HF_TOKEN` is sent as an authorization header for repositories that require access; it is never written to disk or included in logs. `UNLIMITED_SVG_OFFLINE=1` disables downloads. You can point to an existing Hugging Face snapshot with `--model-dir /path/to/snapshot` or `UNLIMITED_SVG_MODEL=/path/to/snapshot`.

The downloader writes each file to a temporary `.part` file, checks the response length when available, and renames it into the cache only after the transfer completes. To fetch manually with the Hugging Face CLI instead:

```sh
hf download baidu/Unlimited-SVG --local-dir weights
unlimited-svg --model-dir weights input.png --output output.svg
```

The command saves the full generated text beside the requested SVG as `output.txt`. If generation ends before a complete `<svg>...</svg>` element, the raw text is kept and the CLI returns an error.

## Options

```text
unlimited-svg [OPTIONS] [IMAGE] [COMMAND]

Options:
  --model-dir <DIR>         Local Hugging Face snapshot (also UNLIMITED_SVG_MODEL)
  --output <FILE>           SVG output path [default: output.svg]
  --prompt <TEXT>           Text after the image marker [default: " SVG:"]
  --max-new-tokens <N>      Generation limit [default: 30000]
  --image-side <N>          Square vision canvas [default: 2048]
  --device <DEVICE>         auto, cpu, cuda, or metal [default: auto]
  --threads <N>             CPU worker threads (UNLIMITED_SVG_THREADS)

Commands:
  serve                     Start the HTTP API
```

The default 2048 canvas follows the model card's `base_size=2048`, `image_size=2048`, `crop_mode=false` path: EXIF orientation is applied, transparency is flattened onto white, the image is resized to fit a 2048 square, centered on RGB 127, and normalized to `[-1, 1]`. Generation is greedy with no repetition restriction, matching the model card's recommended call. Smaller sides must be multiples of 64 between 256 and 2048; they reduce vision-token count and memory use, but change the image resolution seen by the model.

## HTTP API

The optional-by-feature ntex server is included in default builds. It loads the checkpoint once and runs one forward pass at a time; up to four requests wait by default, after which the server returns `429` with `Retry-After: 1`. It also serves the minimal Solid 2 app at `/`. The compiled UI bundle lives in `ui/dist`; rebuild it with `cd ui && pnpm install --frozen-lockfile && pnpm build` after changing the UI source.

```sh
unlimited-svg serve --host 127.0.0.1 --port 8000
curl -sS http://127.0.0.1:8000/health
curl -sS -X POST http://127.0.0.1:8000/v1/svg \
  -H 'Content-Type: image/png' --data-binary @input.png
```

`POST /v1/svg` accepts PNG, JPEG, WebP, BMP, TIFF, or GIF bytes up to 32 MiB and returns JSON with `svg` (when complete), `raw`, and `tokens_generated`. `GET /health` reports whether the model is loaded. CLI flags `--prompt` and `--max-new-tokens` also configure the server.

## Library

```rust,no_run
use candle_core::{DType, Device};
use unlimited_svg::UnlimitedSvg;

let mut model = UnlimitedSvg::from_pretrained(&Device::Cpu, DType::BF16)?;
let result = model.infer("input.png", " SVG:", 8192)?;
if let Some(svg) = result.svg {
    std::fs::write("output.svg", svg)?;
}
# Ok::<(), anyhow::Error>(())
```

Use `UnlimitedSvg::load` to load a known local snapshot without resolving or downloading it. `infer_bytes` accepts encoded image data for applications and services.

## Implementation and limits

- The language decoder uses the checkpoint's 12-layer MHA attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`), RoPE, one dense MLP layer, then top-6 routing across 64 experts with two shared experts.
- The SAM encoder preserves window/global attention and decomposed relative-position biases. The CLIP position grids and SAM absolute position grids use bicubic interpolation; relative-position tables use linear interpolation.
- Generation is greedy and stops at EOS or the configured token limit. Sampling and beam search are not implemented.
- A server response may contain `"svg": null` if the model did not finish a full SVG element before stopping. The full decoded text remains available in `raw`.
- The largest model path and 2048 canvas need substantial memory. The checkpoint itself is approximately 6.7 GB; GPU inference also needs memory for the vision encoder, KV cache, and activations.

## Development

```sh
cargo fmt --all -- --check
cargo check --all-targets
cargo test
cargo check --no-default-features
```

Enable `cuda` for NVIDIA CUDA builds or `metal` for Apple Silicon builds. The CPU implementation is the portable default.

For GPU measurements, `bash scripts/benchmark.sh` prints model load time separately from inference latency and generation throughput. Set `UNLIMITED_SVG_BENCH_SIDE=2048` for the published canvas or `UNLIMITED_SVG_BENCH_TOKENS` to change the generation cap. `python3 scripts/parity.py [image]` compares a CUDA Transformers run against the Candle CLI on the same input; it requires the upstream Python dependencies and writes both decoded outputs for inspection.
