import { render } from "@solidjs/web";
import "./style.css";

const groups = [
  { title: "GET STARTED", links: [["Overview", "#overview"], ["Install", "#install"], ["Model cache", "#cache"]] },
  { title: "REFERENCE", links: [["CLI", "#cli"], ["HTTP server", "#server"], ["Rust library", "#library"]] },
  { title: "DETAILS", links: [["Architecture", "#architecture"], ["Performance", "#performance"], ["Limits", "#limits"]] },
];

function Header() {
  return <header class="site-header"><div class="container header-inner">
    <a class="brand" href="/"><span class="brand-mark">U</span><span>unlimited<span class="accent-text">-svg-rs</span></span></a>
    <nav class="main-nav"><a href="/#features">Features</a><a href="/#quickstart">Quick start</a><a class="nav-active" href="/docs/">Docs</a></nav>
    <a class="button button-outline button-small" href="https://huggingface.co/baidu/Unlimited-SVG" target="_blank" rel="noreferrer">Model card ↗</a>
  </div></header>;
}

function Docs() {
  return <div class="page-shell"><Header /><main class="container docs-layout">
    <aside class="docs-sidebar">{groups.map(group => <section><p>{group.title}</p>{group.links.map(([label, href]) => <a href={href}>{label}</a>)}</section>)}</aside>
    <article class="docs-content">
      <p class="eyebrow">UNLIMITED-SVG-RS DOCS</p><h1>Run image-to-SVG inference in Rust.</h1><p class="docs-lead">A Candle implementation of Baidu Unlimited-SVG with a command-line interface, a local ntex API, and a Rust library.</p>
      <section id="overview" class="docs-block"><h2>Overview</h2><p>The Rust port loads the official Hugging Face checkpoint and performs image preprocessing, visual encoding, and greedy SVG generation with Candle. GPU inference uses CUDA or Metal; CPU is available for portable builds.</p><ul><li>Upstream BF16 checkpoint, about 6.7 GB.</li><li>Default square vision canvas: 2048 pixels.</li><li>CLI, library, and local HTTP API.</li><li>Generated SVG and the full raw model output are both available.</li></ul></section>
      <section id="install" class="docs-block">
        <h2>Install and run</h2>
        <p>Install the CPU build with Homebrew, apt, or pacman. The signed ApiPlant repositories are shared across projects; configure each repository once.</p>
        <pre><code>brew tap apiplant/tap
brew install apiplant/tap/unlimited-svg-rs</code></pre>
        <p>On Debian or Ubuntu, add the signed apt repository and install:</p>
        <pre><code>curl -fsSL https://apt.apiplant.com/apiplant-archive-keyring.gpg | sudo tee /usr/share/keyrings/apiplant.gpg &gt;/dev/null
echo 'deb [signed-by=/usr/share/keyrings/apiplant.gpg] https://apt.apiplant.com stable main' | sudo tee /etc/apt/sources.list.d/apiplant.list &gt;/dev/null
sudo apt update
sudo apt install unlimited-svg-rs</code></pre>
        <p>On Arch Linux, add the signed pacman repository and install:</p>
        <pre><code>curl -fsSL https://apiplant.github.io/pacman/apiplant.gpg -o /tmp/apiplant.gpg
keyid=$(gpg --show-keys --with-colons /tmp/apiplant.gpg | awk -F: '/^pub:/ {print $5; exit}')
sudo pacman-key --add /tmp/apiplant.gpg
sudo pacman-key --finger "$keyid" &amp;&amp; sudo pacman-key --lsign-key "$keyid"
printf '\n[apiplant]\nSigLevel = Required DatabaseOptional\nServer = https://apiplant.github.io/pacman/$arch\n' | sudo tee -a /etc/pacman.conf &gt;/dev/null
sudo pacman -Sy unlimited-svg-rs</code></pre>
        <p>These package-manager commands install CPU builds. On Linux x86_64, Debian and Ubuntu users with a compatible NVIDIA driver and CUDA 12.1 runtime can install <code>unlimited-svg-rs-cuda</code> instead. The CUDA archive is also available on the <a href="https://github.com/apiplant/unlimited-svg-rs/releases">GitHub releases</a> page.</p>
        <p>Convert an image or start the local app:</p>
        <pre><code>unlimited-svg image.png --output image.svg
unlimited-svg serve --host 127.0.0.1 --port 8000</code></pre>
        <p>The CLI writes the SVG to the selected output and the full decoded text to a sibling .txt file.</p>
      </section>
      <section id="cache" class="docs-block"><h2>Model files and cache</h2><p>On first use, the CLI downloads the pinned official snapshot into the per-user cache. Later runs reuse it. Set <code>UNLIMITED_SVG_OFFLINE=1</code> to prevent network access.</p><pre><code>$XDG_CACHE_HOME/unlimited-svg-rs/baidu/Unlimited-SVG/&lt;revision&gt;
~/.cache/unlimited-svg-rs/baidu/Unlimited-SVG/&lt;revision&gt;</code></pre><p>To load an existing Hugging Face snapshot, pass <code>--model-dir /path/to/snapshot</code> or set <code>UNLIMITED_SVG_MODEL</code>. The downloader uses temporary files and only promotes completed downloads.</p></section>
      <section id="cli" class="docs-block"><h2>CLI reference</h2><p>Use the top-level flags before the optional serve subcommand:</p><pre><code>unlimited-svg [OPTIONS] [IMAGE] [COMMAND]

--model-dir &lt;DIR&gt;       Local Hugging Face snapshot
--output &lt;FILE&gt;         SVG output path (default: output.svg)
--prompt &lt;TEXT&gt;         Text after the image marker (default: " SVG:")
--max-new-tokens &lt;N&gt;    Generation limit (default: 30000)
--image-side &lt;N&gt;        Square canvas (default: 2048)
--device &lt;DEVICE&gt;       auto, cpu, cuda, or metal</code></pre><p>Smaller canvas sizes must be multiples of 64 between 256 and 2048. They reduce vision-token count and change the resolution seen by the model.</p></section>
      <section id="server" class="docs-block"><h2>HTTP server and app</h2><p>The packaged CLI starts a local Solid UI at <code>/</code>, along with the inference API. The model loads once; inference requests are serialized and a small bounded queue absorbs requests.</p><pre><code>unlimited-svg serve --host 127.0.0.1 --port 8000</code></pre><p>Open <code>http://127.0.0.1:8000/</code> to use the app. The API accepts image bytes up to 32 MiB:</p><pre><code>GET  /health
POST /v1/svg
Content-Type: image/png</code></pre><p>A successful JSON response includes <code>svg</code> when generation completed, the full <code>raw</code> text, and <code>tokens_generated</code>. If the model stops before completing an SVG, <code>svg</code> is null. A full queue returns HTTP 429.</p><pre><code>curl -X POST http://127.0.0.1:8000/v1/svg \
  -H 'Content-Type: image/png' --data-binary @image.png</code></pre></section>
      <section id="library" class="docs-block"><h2>Rust library</h2><p>Load a model on the chosen Candle device and infer from a path or encoded bytes:</p><pre><code>use candle_core::&#123;DType, Device&#125;;
use unlimited_svg::UnlimitedSvg;

let mut model = UnlimitedSvg::from_pretrained(&Device::Cpu, DType::BF16)?;
let output = model.infer("image.png", " SVG:", 8192)?;
std::fs::write("output.svg", output.svg.unwrap_or_default())?;</code></pre><p>Use <code>UnlimitedSvg::load</code> when you already have a local snapshot, or <code>infer_bytes</code> in an application that already owns the image data.</p></section>
      <section id="architecture" class="docs-block"><h2>Model architecture</h2><p>The implementation combines the SAM ViT-B image encoder, CLIP-L vision transformer, visual projector, and DeepSeek-V2 MHA/MoE language decoder.</p><ul><li>SAM local-window and global attention with decomposed relative-position biases.</li><li>CLIP and SAM position grids interpolated to the requested image canvas.</li><li>12-layer language model with RoPE, one dense MLP layer, then routed experts.</li><li>Greedy decoding stops on EOS or the configured token limit.</li></ul></section>
      <section id="performance" class="docs-block"><h2>Performance comparison</h2><p>On an NVIDIA RTX 4090, two local CUDA runs at the 2048-pixel canvas generated 460 Rust tokens in 3.92–4.02 seconds (114–117 tokens/s). Python Transformers generated 461 tokens in 5.78–5.90 seconds (78–80 tokens/s). These measurements exclude model load time and are a fixture-specific comparison rather than a general benchmark.</p></section>
      <section id="limits" class="docs-block"><h2>Limits and licensing</h2><p>Images sent to the local UI stay on the configured server. The server accepts PNG, JPEG, WebP, BMP, TIFF, and GIF up to 32 MiB. The model needs substantial device memory in addition to the 6.7 GB checkpoint.</p><p>The Rust implementation is MIT licensed. The weights and upstream model code retain the terms published on the <a href="https://huggingface.co/baidu/Unlimited-SVG" target="_blank" rel="noreferrer">official model card</a>; check those terms before redistribution.</p></section>
      <p class="docs-back"><a href="/">← Back to project overview</a></p>
    </article>
  </main><footer class="site-footer"><div class="container footer-inner"><a class="brand footer-brand" href="/"><span class="brand-mark">U</span><span>unlimited<span class="accent-text">-svg-rs</span></span></a><span>Rust inference · Candle · MIT</span><a href="https://huggingface.co/baidu/Unlimited-SVG" target="_blank" rel="noreferrer">Hugging Face ↗</a></div></footer></div>;
}

const root = document.getElementById("root");
if (!root) throw new Error("Missing docs root");
render(() => <Docs />, root);
