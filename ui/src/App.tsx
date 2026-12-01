import { createSignal, onCleanup, Show } from "solid-js";

type ApiResult = {
  svg?: string | null;
  raw?: string;
  tokens_generated?: number;
  detail?: string;
  error?: { message?: string };
};

const MAX_BYTES = 32 * 1024 * 1024;
const ACCEPTED = new Set(["image/png", "image/jpeg", "image/webp", "image/bmp", "image/tiff", "image/gif"]);

function App() {
  const [file, setFile] = createSignal<File>();
  const [sourceUrl, setSourceUrl] = createSignal("");
  const [svg, setSvg] = createSignal("");
  const [svgUrl, setSvgUrl] = createSignal("");
  const [raw, setRaw] = createSignal("");
  const [tokens, setTokens] = createSignal<number>();
  const [busy, setBusy] = createSignal(false);
  const [server, setServer] = createSignal("Checking local model…");
  const [message, setMessage] = createSignal("");
  const [kind, setKind] = createSignal("info");
  let fileInput: HTMLInputElement | undefined;

  function clearPreview() {
    if (sourceUrl()) URL.revokeObjectURL(sourceUrl());
    if (svgUrl()) URL.revokeObjectURL(svgUrl());
    setSourceUrl("");
    setSvgUrl("");
    setSvg("");
    setRaw("");
    setTokens(undefined);
  }

  function chooseFile(next?: File) {
    if (!next) return;
    if (!ACCEPTED.has(next.type)) {
      setMessage("Choose a PNG, JPEG, WebP, BMP, TIFF, or GIF image.");
      setKind("error");
      return;
    }
    if (next.size > MAX_BYTES) {
      setMessage("Images must be 32 MiB or smaller.");
      setKind("error");
      return;
    }
    clearPreview();
    setFile(next);
    setSourceUrl(URL.createObjectURL(next));
    setMessage("Image ready. Convert it when you are ready.");
    setKind("success");
  }

  async function checkServer() {
    try {
      const response = await fetch("/health");
      const data = await response.json() as { status?: string };
      setServer(response.ok && data.status === "ready" ? "Model ready" : "Model unavailable");
    } catch {
      setServer("Server offline");
    }
  }

  async function convert() {
    const selected = file();
    if (!selected || busy()) return;
    setBusy(true);
    setMessage("Generating SVG with the local model…");
    setKind("info");
    setSvg("");
    setRaw("");
    setTokens(undefined);
    try {
      const response = await fetch("/v1/svg", {
        method: "POST",
        headers: { "Content-Type": selected.type },
        body: selected,
      });
      const result = await response.json() as ApiResult;
      if (!response.ok) throw new Error(result.error?.message ?? result.detail ?? "Conversion failed (HTTP " + response.status + ").");
      setRaw(result.raw ?? "");
      setTokens(result.tokens_generated);
      if (!result.svg) {
        setMessage("The model stopped before it completed an SVG. Open raw output below.");
        setKind("error");
        return;
      }
      if (svgUrl()) URL.revokeObjectURL(svgUrl());
      setSvg(result.svg);
      setSvgUrl(URL.createObjectURL(new Blob([result.svg], { type: "image/svg+xml" })));
      setMessage("SVG generated successfully.");
      setKind("success");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Could not reach the local inference server.");
      setKind("error");
    } finally {
      setBusy(false);
    }
  }

  function downloadSvg() {
    const text = svg();
    if (!text) return;
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = (file()?.name.replace(/\.[^.]+$/, "") || "unlimited-svg") + ".svg";
    anchor.click();
    URL.revokeObjectURL(url);
  }

  onCleanup(clearPreview);
  void checkServer();

  return (
    <div class="app-shell">
      <header class="topbar">
        <div class="topbar-inner">
          <a class="brand" href="/" aria-label="Unlimited-SVG home"><span>unlimited-svg<span class="brand-suffix">-rs</span></span></a>
          <div class="service"><i class={server() === "Model ready" ? "dot ready" : server() === "Server offline" || server() === "Model unavailable" ? "dot error" : "dot"} /><span>{server()}</span></div>
        </div>
      </header>
      <main class="main">
        <div class="page-title">
          <div><p class="eyebrow">LOCAL IMAGE TO VECTOR</p><h1>Convert an image to SVG</h1><p class="subtitle">Your image is processed by the model running on this machine.</p></div>
          <a class="model-link" href="https://huggingface.co/baidu/Unlimited-SVG" target="_blank" rel="noreferrer">Model details ↗</a>
        </div>
        <section class="workspace" aria-label="Image conversion">
          <div class="workspace-head"><h2>Image</h2><div class="formats"><span>PNG</span><span>JPG</span><span>WEBP</span><span>TIFF</span><span>GIF</span></div></div>
          <div class="workspace-body">
            <Show when={sourceUrl()} fallback={
              <label class="dropzone" onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); chooseFile(event.dataTransfer?.files[0]); }}>
                <input ref={fileInput} type="file" accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff,image/gif" onChange={(event) => { chooseFile(event.currentTarget.files?.[0]); event.currentTarget.value = ""; }} />
                <span class="upload-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M12 16V4m0 0L7 9m5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" stroke-linecap="round" stroke-linejoin="round" /></svg></span>
                <strong>Drop an image here or <span>browse files</span></strong><small>PNG, JPG, WebP, BMP, TIFF, or GIF · up to 32 MiB</small>
              </label>
            }>
              <div class="selected-image"><div class="preview-bar"><strong>{file()?.name}</strong><span>{file() ? (file()!.size / 1048576).toFixed(1) + " MB" : ""}</span></div><div class="preview-frame checker"><img src={sourceUrl()} alt="Selected image preview" /></div></div>
              <button class="change-file" type="button" onClick={() => fileInput?.click()}>Choose a different image</button>
              <input ref={fileInput} class="visually-hidden" type="file" accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff,image/gif" onChange={(event) => { chooseFile(event.currentTarget.files?.[0]); event.currentTarget.value = ""; }} />
            </Show>
            <div class="action-row"><p class={"status " + kind()} role="status">{message()}</p><button class="button button-primary" type="button" disabled={!file() || busy()} onClick={convert}><Show when={busy()} fallback={<>Convert to SVG <span aria-hidden="true">→</span></>}><span class="spinner" /> Generating…</Show></button></div>
            <Show when={svg()}>
              <section class="result-section" aria-label="Generated SVG">
                <div class="result-heading"><div><h2>SVG output</h2><p>{tokens() ? tokens() + " tokens generated" : "Vector result"}</p></div><button class="button button-secondary" type="button" onClick={downloadSvg}>Download SVG ↓</button></div>
                <div class="preview-frame result-frame"><img src={svgUrl()} alt="Generated SVG preview" /></div>
                <details class="source-code"><summary>View SVG source</summary><pre>{svg()}</pre></details>
              </section>
            </Show>
            <Show when={!svg() && raw()}><details class="source-code"><summary>View raw model output</summary><pre>{raw()}</pre></details></Show>
          </div>
        </section>
        <footer class="app-footer"><span>Unlimited-SVG · Candle + Rust</span><span>Up to 32 MiB per image · Inference on this server</span></footer>
      </main>
    </div>
  );
}

export default App;
