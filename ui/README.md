# Unlimited-SVG local UI

A small Solid 2 image-to-SVG app served by the Rust serve command. The UI posts images to POST /v1/svg; inference stays in the local Candle process.

Build it after changing src/:

    pnpm install --frozen-lockfile
    pnpm build

Then start the API and app together from the crate root:

    cargo run --release --features cuda -- serve --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/. For frontend development, run pnpm dev here; Vite is available at http://127.0.0.1:5276/ and proxies API requests to port 8000.
