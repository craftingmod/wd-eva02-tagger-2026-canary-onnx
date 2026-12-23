from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import onnxruntime as ort
from PIL import UnidentifiedImageError

from wd_eva02_tagger_2026_canary.export_onnx import (
    collect_images,
    cosine_similarity,
    load_config,
    preprocess_image,
)


def resolve_default_val_dir() -> Path:
    if Path("val_images").is_dir():
        return Path("val_images")
    if Path("dataset").is_dir():
        return Path("dataset")
    return Path("val_images")


def load_valid_samples(
    val_dir: Path,
    height: int,
    width: int,
    mean: list[float],
    std: list[float],
    max_samples: int,
    seed: int,
) -> list[tuple[Path, np.ndarray]]:
    candidates = collect_images(val_dir, seed=seed)
    samples: list[tuple[Path, np.ndarray]] = []
    for path in candidates:
        if max_samples > 0 and len(samples) >= max_samples:
            break
        try:
            tensor = preprocess_image(path, height=height, width=width, mean=mean, std=std)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            continue
        samples.append((path, tensor))
    return samples


def create_cpu_session(model_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def evaluate_model(
    target_path: Path,
    ref_session: ort.InferenceSession,
    samples: list[tuple[Path, np.ndarray]],
    input_name: str,
    logits_name: str,
    embedding_name: str,
    top_k: int,
) -> None:
    tgt_session = create_cpu_session(target_path)
    ref_in_type = ref_session.get_inputs()[0].type
    tgt_in_type = tgt_session.get_inputs()[0].type

    print(f"\n=== Comparing: {target_path} ===")
    print(f"    ref input={ref_in_type} | tgt input={tgt_in_type}")

    logit_cos_list: list[float] = []
    logit_max_list: list[float] = []
    logit_mean_list: list[float] = []
    topk_list: list[float] = []
    emb_cos_list: list[float] = []
    emb_max_list: list[float] = []
    emb_mean_list: list[float] = []
    ref_times_ms: list[float] = []
    tgt_times_ms: list[float] = []

    # 1-sample warmup to exclude first-run allocation overhead from timing.
    if samples:
        _, warm_x = samples[0]
        x_ref_w = warm_x.astype(np.float16) if "float16" in ref_in_type else warm_x
        x_tgt_w = warm_x.astype(np.float16) if "float16" in tgt_in_type else warm_x
        ref_session.run([logits_name, embedding_name], {input_name: x_ref_w})
        tgt_session.run([logits_name, embedding_name], {input_name: x_tgt_w})

    for path, x in samples:
        x_ref = x.astype(np.float16) if "float16" in ref_in_type else x
        x_tgt = x.astype(np.float16) if "float16" in tgt_in_type else x

        t0 = time.perf_counter()
        ref_logits, ref_emb = ref_session.run([logits_name, embedding_name], {input_name: x_ref})
        ref_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        tgt_logits, tgt_emb = tgt_session.run([logits_name, embedding_name], {input_name: x_tgt})
        tgt_times_ms.append((time.perf_counter() - t1) * 1000.0)

        ref_logits = ref_logits.astype(np.float32)
        tgt_logits = tgt_logits.astype(np.float32)
        ref_emb = ref_emb.astype(np.float32)
        tgt_emb = tgt_emb.astype(np.float32)

        if not (np.isfinite(tgt_logits).all() and np.isfinite(tgt_emb).all()):
            print(f"[WARN] NaN/Inf detected: {path}")
            continue

        logit_diff = np.abs(ref_logits - tgt_logits)
        emb_diff = np.abs(ref_emb - tgt_emb)

        l_cos = cosine_similarity(ref_logits, tgt_logits)
        e_cos = cosine_similarity(ref_emb, tgt_emb)

        top_ref = set(np.argsort(ref_logits.ravel())[-top_k:])
        top_tgt = set(np.argsort(tgt_logits.ravel())[-top_k:])
        overlap = len(top_ref & top_tgt) / top_k

        logit_cos_list.append(l_cos)
        logit_max_list.append(float(logit_diff.max()))
        logit_mean_list.append(float(logit_diff.mean()))
        topk_list.append(overlap)
        emb_cos_list.append(e_cos)
        emb_max_list.append(float(emb_diff.max()))
        emb_mean_list.append(float(emb_diff.mean()))

        print(
            f"  {path.name:28s} | "
            f"logits cos={l_cos:.6f} max={logit_diff.max():.4f} top{top_k}={overlap*100:5.1f}% | "
            f"emb cos={e_cos:.6f} max={emb_diff.max():.4f}"
        )

    if not logit_cos_list:
        print("  [ERROR] No valid comparison results.")
        return

    print("-" * 105)
    print(
        f"  AVG ({len(logit_cos_list)} imgs) | "
        f"logits: cos={np.mean(logit_cos_list):.6f} (min={np.min(logit_cos_list):.6f}), "
        f"max={np.mean(logit_max_list):.4f}, mean={np.mean(logit_mean_list):.6f}, "
        f"top{top_k}={np.mean(topk_list)*100:.1f}%"
    )
    print(
        f"                 | "
        f"emb   : cos={np.mean(emb_cos_list):.6f} (min={np.min(emb_cos_list):.6f}), "
        f"max={np.mean(emb_max_list):.4f}, mean={np.mean(emb_mean_list):.6f}"
    )
    print(
        f"                 | "
        f"CPU ms: ref={np.mean(ref_times_ms):.1f} ms, tgt={np.mean(tgt_times_ms):.1f} ms "
        f"(x{np.mean(ref_times_ms)/np.mean(tgt_times_ms):.2f})"
    )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare FP16/INT8 ONNX models against FP32 reference (logits & raw embedding)."
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--ref", type=Path, default=Path("dist/wd_fp32_b1.onnx"))
    parser.add_argument(
        "--targets",
        type=Path,
        nargs="*",
        default=[
            Path("dist/wd_fp16_b1.onnx"),
            Path("dist/wd_int8_nbits_cpu_b1.onnx"),
        ],
    )
    parser.add_argument("--val-dir", type=Path, default=resolve_default_val_dir())
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123, help="Different from calib seed (42).")
    parser.add_argument("--input-name", type=str, default="input")
    parser.add_argument("--logits-name", type=str, default="output")
    parser.add_argument("--embedding-name", type=str, default="embedding")
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.ref.exists():
        raise FileNotFoundError(f"Reference FP32 model not found: {args.ref}")
    if not args.val_dir.exists():
        raise FileNotFoundError(f"Validation directory not found: {args.val_dir}")

    config = load_config(args.config)
    pretrained_cfg = config.get("pretrained_cfg", {})
    _, height, width = pretrained_cfg.get("input_size", [3, 448, 448])
    mean = pretrained_cfg.get("mean", [0.5, 0.5, 0.5])
    std = pretrained_cfg.get("std", [0.5, 0.5, 0.5])

    print(f"Loading up to {args.max_samples} validation images from {args.val_dir} (seed={args.seed})...")
    samples = load_valid_samples(
        val_dir=args.val_dir,
        height=int(height),
        width=int(width),
        mean=mean,
        std=std,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    if not samples:
        raise FileNotFoundError(f"No valid images found in {args.val_dir}")

    ref_session = create_cpu_session(args.ref)
    for target in args.targets:
        if not target.exists():
            print(f"\n[SKIP] Target model not found: {target}")
            continue
        evaluate_model(
            target_path=target,
            ref_session=ref_session,
            samples=samples,
            input_name=args.input_name,
            logits_name=args.logits_name,
            embedding_name=args.embedding_name,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
