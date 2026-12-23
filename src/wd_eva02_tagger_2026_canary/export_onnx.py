from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
from onnxruntime.quantization import matmul_nbits_quantizer
from PIL import Image, ImageOps, UnidentifiedImageError
from safetensors.torch import load_file


class WdTaggerWithEmbedding(nn.Module):
    """Wrap a timm model to emit both classification logits and raw penultimate embedding."""

    def __init__(self, model: nn.Module, fp16_with_fp32_io: bool = False) -> None:
        super().__init__()
        self.model = model
        self.fp16_with_fp32_io = fp16_with_fp32_io

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fp16_with_fp32_io:
            x = x.to(torch.float16)
        feats = self.model.forward_features(x)
        embedding = self.model.forward_head(feats, pre_logits=True)  # [1, 1024], raw
        logits = self.model.head(embedding)  # [1, 16473]
        if self.fp16_with_fp32_io:
            return logits.to(torch.float32), embedding.to(torch.float32)
        return logits, embedding


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_model(config: dict, weights_path: Path) -> WdTaggerWithEmbedding:
    arch = config["architecture"]
    num_classes = config["num_classes"]
    model_args = config.get("model_args", {})

    base_model = timm.create_model(
        arch,
        pretrained=False,
        num_classes=num_classes,
        **model_args,
    )
    state_dict = load_file(str(weights_path))
    base_model.load_state_dict(state_dict, strict=True)
    base_model.eval()
    return WdTaggerWithEmbedding(base_model).eval()


def load_rgb_padded(image_path: Path, height: int, width: int) -> Image.Image:
    """Load an image of arbitrary format/mode/aspect ratio into an RGB canvas of (width, height)."""
    with Image.open(image_path) as img:
        if getattr(img, "n_frames", 1) > 1:
            img.seek(0)
        img = ImageOps.exif_transpose(img)

        has_alpha = img.mode in ("RGBA", "LA", "PA") or (
            img.mode == "P" and "transparency" in img.info
        )
        if has_alpha:
            rgba = img.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (255, 255, 255))
            canvas.paste(rgba, mask=rgba.split()[3])
            rgb = canvas
        elif img.mode == "I;16":
            arr16 = np.asarray(img, dtype=np.float32)
            max_val = float(arr16.max()) if arr16.size else 1.0
            arr8 = np.clip(arr16 / (max_val if max_val > 0 else 1.0) * 255.0, 0, 255).astype(np.uint8)
            rgb = Image.fromarray(arr8, mode="L").convert("RGB")
        else:
            rgb = img.convert("RGB")

        return ImageOps.pad(
            rgb,
            (width, height),
            method=Image.Resampling.BICUBIC,
            color=(255, 255, 255),
            centering=(0.5, 0.5),
        )


def preprocess_image(
    image_path: Path,
    height: int,
    width: int,
    mean: list[float],
    std: list[float],
) -> np.ndarray:
    rgb = load_rgb_padded(image_path, height=height, width=width)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(arr, axis=0).astype(np.float32)  # [1, 3, H, W]


NON_IMAGE_EXTS = {
    ".txt",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".db",
    ".sqlite",
    ".npz",
    ".npy",
    ".onnx",
    ".safetensors",
    ".pt",
    ".pth",
    ".zip",
    ".tar",
    ".gz",
    ".7z",
    ".mp4",
    ".webm",
    ".mkv",
    ".mov",
    ".avi",
}


def collect_images(calib_dir: Path, seed: int = 42) -> list[Path]:
    """Recursively collect candidate image files and shuffle deterministically across folders."""
    candidates = [
        p
        for p in calib_dir.rglob("*")
        if p.is_file() and p.suffix.lower() not in NON_IMAGE_EXTS
    ]
    candidates.sort()
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_graph(model_path: Path) -> None:
    model = onnx.load(str(model_path), load_external_data=False)
    watch_ops = ("Shape", "Gather", "ConstantOfShape", "MultiHeadAttention", "GroupQueryAttention")
    counts = {op: 0 for op in watch_ops}
    for node in model.graph.node:
        if node.op_type in counts:
            counts[node.op_type] += 1

    inputs = [(i.name, i.type.tensor_type.elem_type) for i in model.graph.input]
    outputs = [(o.name, o.type.tensor_type.elem_type) for o in model.graph.output]
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"[inspect] {model_path.name} ({size_mb:.1f} MB)")
    print(f"  inputs : {inputs}")
    print(f"  outputs: {outputs}")
    print(f"  opset  : {[o.version for o in model.opset_import if o.domain in ('', 'ai.onnx')]}")
    print(f"  nodes  : {len(model.graph.node)} | watch={counts}")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.astype(np.float64).ravel()
    b_flat = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a_flat, b_flat) / denom)


def verify_onnx(
    model_path: Path,
    sample_input: np.ndarray,
    ref_logits: np.ndarray,
    ref_embedding: np.ndarray,
    input_name: str,
    logits_name: str,
    embedding_name: str,
) -> None:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    logits, embedding = session.run(
        [logits_name, embedding_name],
        {input_name: sample_input},
    )
    logit_diff = np.abs(logits.astype(np.float32) - ref_logits.astype(np.float32))
    emb_diff = np.abs(embedding.astype(np.float32) - ref_embedding.astype(np.float32))
    emb_cos = cosine_similarity(embedding, ref_embedding)

    print(
        f"[verify]  {model_path.name} | "
        f"logits max={logit_diff.max():.6f} mean={logit_diff.mean():.6f} | "
        f"emb cos={emb_cos:.6f} max={emb_diff.max():.6f}"
    )


def export_fp32(
    model: nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
    input_name: str,
    logits_name: str,
    embedding_name: str,
    opset: int,
    use_dynamo: bool,
) -> None:
    print(f"[export]  FP32 batch=1 -> {output_path}")
    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        input_names=[input_name],
        output_names=[logits_name, embedding_name],
        opset_version=opset,
        do_constant_folding=True,
        dynamo=use_dynamo,
        external_data=False,
    )
    inferred_path = output_path.with_suffix(".inferred.onnx")
    onnx.shape_inference.infer_shapes_path(str(output_path), str(inferred_path))
    inferred_path.replace(output_path)
    onnx.checker.check_model(str(output_path), full_check=True)
    inspect_graph(output_path)


def export_fp16_fp32_io(
    base_wrapper: WdTaggerWithEmbedding,
    dummy_input_fp32: torch.Tensor,
    fp16_path: Path,
    input_name: str,
    logits_name: str,
    embedding_name: str,
    opset: int,
    use_dynamo: bool,
) -> None:
    """Export native FP16 weights/compute directly from PyTorch while keeping FP32 I/O."""
    print(f"[export]  FP16 (native model.half(), FP32 I/O) -> {fp16_path}")
    base_model = base_wrapper.model
    for module in base_model.modules():
        if hasattr(module, "fused_attn"):
            module.fused_attn = False
    base_model.half()

    fp16_wrapper = WdTaggerWithEmbedding(base_model, fp16_with_fp32_io=True).eval()
    with torch.inference_mode():
        torch.onnx.export(
            fp16_wrapper,
            (dummy_input_fp32,),
            str(fp16_path),
            input_names=[input_name],
            output_names=[logits_name, embedding_name],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=use_dynamo,
            external_data=False,
        )

    onnx.checker.check_model(str(fp16_path), full_check=True)
    model_proto = onnx.load(str(fp16_path), load_external_data=False)
    graph = model_proto.graph
    assert graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert all(o.type.tensor_type.elem_type == onnx.TensorProto.FLOAT for o in graph.output)
    weight_counts: dict[str, int] = {}
    for init in graph.initializer:
        dtype_name = onnx.TensorProto.DataType.Name(init.data_type)
        weight_counts[dtype_name] = weight_counts.get(dtype_name, 0) + 1
    print(f"[export]  FP16 initializer dtypes: {weight_counts}")
    assert weight_counts.get("FLOAT16", 0) > 0
    assert weight_counts.get("FLOAT", 0) == 0
    inspect_graph(fp16_path)


def export_w8a32_nbits(
    fp32_path: Path,
    out_path: Path,
    bits: int = 8,
    block_size: int = 128,
) -> None:
    """Weight-only block-wise quantization (W8A32, MatMulNBits) keeping activations in FP32."""
    print(
        f"[w8a32]   MatMulNBits (bits={bits}, block_size={block_size}, "
        f"is_symmetric=True, activations=FP32) -> {out_path}"
    )
    model = onnx.load(str(fp32_path))
    quant = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        model,
        bits=bits,
        block_size=block_size,
        is_symmetric=True,
    )
    quant.process()
    quant.model.save_model_to_file(str(out_path))
    inspect_graph(out_path)


def write_manifest(
    out_dir: Path,
    config: dict,
    input_name: str,
    logits_name: str,
    embedding_name: str,
    input_shape: tuple[int, ...],
    opset: int,
    nbits: int,
    nbits_block_size: int,
    model_specs: list[tuple[str, Path, str, str]],
) -> Path:
    pretrained_cfg = config.get("pretrained_cfg", {})
    models_meta: dict[str, dict] = {}
    for key, path, target_ep, note in model_specs:
        if not path.exists():
            continue
        models_meta[key] = {
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "precision": key,
            "recommended_ep": target_ep,
            "note": note,
        }

    manifest = {
        "architecture": config["architecture"],
        "num_classes": config["num_classes"],
        "num_features": config["num_features"],
        "opset": opset,
        "batch_size": 1,
        "io": {
            "input": {"name": input_name, "shape": list(input_shape), "dtype": "float32"},
            "outputs": {
                logits_name: {"shape": [1, config["num_classes"]], "dtype": "float32"},
                embedding_name: {
                    "shape": [1, config["num_features"]],
                    "dtype": "float32",
                    "raw": True,
                    "postprocess": "L2 normalize in float32 on host before storage/search",
                },
            },
        },
        "preprocessing": {
            "resize_mode": "pad_aspect_ratio",
            "interpolation": "bicubic",
            "pad_color_rgb": [255, 255, 255],
            "mean": pretrained_cfg.get("mean", [0.5, 0.5, 0.5]),
            "std": pretrained_cfg.get("std", [0.5, 0.5, 0.5]),
        },
        "w8a32_config": {
            "method": "MatMulNBitsQuantizer",
            "bits": nbits,
            "block_size": nbits_block_size,
            "is_symmetric": True,
        },
        "models": models_meta,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[manifest] wrote {manifest_path}")
    return manifest_path


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export WD EVA02 Tagger 2026 Canary ONNX bundle (FP32, FP16 w/ FP32 I/O, W8A32)."
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--weights", type=Path, default=Path("model.safetensors"))
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamo", action="store_true", help="Use PyTorch dynamo ONNX exporter.")
    parser.add_argument("--input-name", type=str, default="input")
    parser.add_argument("--logits-name", type=str, default="output")
    parser.add_argument("--embedding-name", type=str, default="embedding")
    parser.add_argument("--skip-fp16", action="store_true")
    parser.add_argument("--skip-w8a32", action="store_true")
    parser.add_argument(
        "--only-w8a32",
        action="store_true",
        help="Reuse existing dist/wd_fp32_b1.onnx and rebuild only W8A32 (MatMulNBits).",
    )
    parser.add_argument(
        "--nbits",
        type=int,
        choices=[4, 8],
        default=8,
        help="Weight bit width for W8A32/MatMulNBits (default: 8).",
    )
    parser.add_argument(
        "--nbits-block-size",
        type=int,
        default=128,
        help="Block size for MatMulNBitsQuantizer (default: 128).",
    )
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    pretrained_cfg = config.get("pretrained_cfg", {})
    c, h, w = pretrained_cfg.get("input_size", [3, 448, 448])
    input_shape = (1, int(c), int(h), int(w))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = args.out_dir / "wd_fp32_b1.onnx"
    fp16_path = args.out_dir / "wd_fp16_b1.onnx"
    w8a32_path = args.out_dir / f"wd_int{args.nbits}_nbits_cpu_b1.onnx"

    model_specs = [
        ("fp32", fp32_path, "CPUExecutionProvider", "Reference baseline; fastest verified CPU option on Zen 3"),
        ("fp16", fp16_path, "CUDAExecutionProvider / WebGPU", "FP16 weights & compute with FP32 I/O; standard ops"),
        (
            f"w{args.nbits}a32",
            w8a32_path,
            "CPUExecutionProvider (ORT 1.22+)",
            "Weight-only MatMulNBits for compact CPU deployment",
        ),
    ]

    if args.only_w8a32:
        if not fp32_path.exists():
            raise FileNotFoundError(f"Existing FP32 model not found for --only-w8a32: {fp32_path}")
        export_w8a32_nbits(
            fp32_path=fp32_path,
            out_path=w8a32_path,
            bits=args.nbits,
            block_size=args.nbits_block_size,
        )
        if not args.skip_manifest:
            write_manifest(
                out_dir=args.out_dir,
                config=config,
                input_name=args.input_name,
                logits_name=args.logits_name,
                embedding_name=args.embedding_name,
                input_shape=input_shape,
                opset=args.opset,
                nbits=args.nbits,
                nbits_block_size=args.nbits_block_size,
                model_specs=model_specs,
            )
        return

    if not args.weights.exists():
        raise FileNotFoundError(
            f"Weights file not found: {args.weights}. Pass --weights <path/to/model.safetensors>."
        )

    model = build_model(config, args.weights)
    dummy_input = torch.randn(*input_shape, dtype=torch.float32)

    with torch.no_grad():
        ref_logits_t, ref_emb_t = model(dummy_input)
    ref_logits = ref_logits_t.cpu().numpy()
    ref_emb = ref_emb_t.cpu().numpy()
    sample_np = dummy_input.cpu().numpy()

    # Use explicit standard attention ops for FP32, FP16, and W8A32 exports.
    for module in model.model.modules():
        if hasattr(module, "fused_attn"):
            module.fused_attn = False

    export_fp32(
        model=model,
        dummy_input=dummy_input,
        output_path=fp32_path,
        input_name=args.input_name,
        logits_name=args.logits_name,
        embedding_name=args.embedding_name,
        opset=args.opset,
        use_dynamo=args.dynamo,
    )
    if not args.skip_verify:
        verify_onnx(
            fp32_path,
            sample_np,
            ref_logits,
            ref_emb,
            args.input_name,
            args.logits_name,
            args.embedding_name,
        )

    if not args.skip_fp16:
        export_fp16_fp32_io(
            base_wrapper=model,
            dummy_input_fp32=dummy_input,
            fp16_path=fp16_path,
            input_name=args.input_name,
            logits_name=args.logits_name,
            embedding_name=args.embedding_name,
            opset=args.opset,
            use_dynamo=args.dynamo,
        )
        del model
        gc.collect()
        if not args.skip_verify:
            verify_onnx(
                fp16_path,
                sample_np,
                ref_logits,
                ref_emb,
                args.input_name,
                args.logits_name,
                args.embedding_name,
            )
    else:
        del model
        gc.collect()

    if not args.skip_w8a32:
        export_w8a32_nbits(
            fp32_path=fp32_path,
            out_path=w8a32_path,
            bits=args.nbits,
            block_size=args.nbits_block_size,
        )
        if not args.skip_verify:
            verify_onnx(
                w8a32_path,
                sample_np,
                ref_logits,
                ref_emb,
                args.input_name,
                args.logits_name,
                args.embedding_name,
            )

    if not args.skip_manifest:
        write_manifest(
            out_dir=args.out_dir,
            config=config,
            input_name=args.input_name,
            logits_name=args.logits_name,
            embedding_name=args.embedding_name,
            input_shape=input_shape,
            opset=args.opset,
            nbits=args.nbits,
            nbits_block_size=args.nbits_block_size,
            model_specs=model_specs,
        )


if __name__ == "__main__":
    main()
