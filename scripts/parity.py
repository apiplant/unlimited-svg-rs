#!/usr/bin/env python3
"""Compare a local Candle run with the model card's Transformers path.

Run from the crate root after downloading the pinned snapshot and building the
CUDA CLI. Both implementations receive the same image and use greedy decoding.
"""

import argparse
import difflib
import gc
import os
import subprocess
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def flatten_alpha(image):
    from PIL import Image

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, nargs="?", default=ROOT / "tests/fixtures/simple-icon.png")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--side", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("The upstream Transformers reference requires a working CUDA PyTorch install.")

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval().cuda()
    print(f"Transformers load: {time.perf_counter() - started:.2f}s")

    original_generate = model.generate
    generation = {}

    def generate(*call_args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=args.max_new_tokens,
            no_repeat_ngram_size=0,
            do_sample=False,
            repetition_penalty=1,
        )
        torch.cuda.synchronize()
        tic = time.perf_counter()
        output = original_generate(*call_args, **kwargs)
        torch.cuda.synchronize()
        generation["seconds"] = time.perf_counter() - tic
        generation["tokens"] = output.shape[-1] - call_args[0].shape[-1]
        return output

    model.generate = generate
    rust_bin = Path(os.environ.get("UNLIMITED_SVG_BIN", ROOT / "target/release/unlimited-svg"))
    if not rust_bin.is_file():
        raise SystemExit(f"Rust CLI not found: {rust_bin}; build with --features cuda first.")

    with tempfile.TemporaryDirectory(prefix="unlimited-svg-parity-") as temp_dir:
        temp = Path(temp_dir)
        prepared = temp / "prepared.png"
        with Image.open(args.image) as image:
            ImageOps.pad(
                flatten_alpha(ImageOps.exif_transpose(image)),
                (args.side, args.side),
                method=Image.Resampling.BICUBIC,
                color=(127, 127, 127),
            ).save(prepared)

        reference_started = time.perf_counter()
        reference = model.infer(
            tokenizer,
            prompt="<image> SVG:",
            image_file=str(prepared),
            output_path=str(temp / "reference"),
            base_size=args.side,
            image_size=args.side,
            crop_mode=False,
            eval_mode=True,
        ).strip()
        reference_seconds = time.perf_counter() - reference_started
        model.generate = original_generate
        del model, tokenizer, original_generate, generate
        gc.collect()
        torch.cuda.empty_cache()

        rust_output = temp / "rust.svg"
        rust_text = rust_output.with_suffix(".txt")
        rust_run = subprocess.run(
            [
                str(rust_bin),
                "--model-dir", str(args.model_dir),
                "--device", "cuda",
                "--image-side", str(args.side),
                "--max-new-tokens", str(args.max_new_tokens),
                "--output", str(rust_output),
                str(args.image),
            ],
            check=False,
        )
        if not rust_text.is_file():
            raise subprocess.CalledProcessError(rust_run.returncode, rust_run.args)
        rust = rust_text.read_text(encoding="utf-8").strip()
        (ROOT / "parity-reference.txt").write_text(reference, encoding="utf-8")
        (ROOT / "parity-rust.txt").write_text(rust, encoding="utf-8")

    similarity = difflib.SequenceMatcher(a=reference, b=rust, autojunk=False).ratio()
    print(f"Transformers inference: {reference_seconds:.2f}s")
    print(f"Transformers generation: {generation.get('tokens', 0)} tokens in {generation.get('seconds', 0):.2f}s")
    print(f"Decoded text similarity: {similarity:.4f}")
    print("Wrote parity-reference.txt and parity-rust.txt")


if __name__ == "__main__":
    main()
