---
license: apache-2.0
library_name: timm
---

# WD EVA02 Tagger 2026 Canary ONNX

**Original model**: [ashen-sensored/wd-eva02-tagger-2026-canary](https://huggingface.co/ashen-sensored/wd-eva02-tagger-2026-canary)

ONNX exports of `eva02_large_patch14_448` (`batch=1`, FP32 I/O) providing both classification logits (`output`) and raw penultimate embeddings (`embedding`) in **FP32**, **FP16**, and **W8A32** formats.

## Model Files

Model can be download on [HuggingFace](https://huggingface.co/craftingmod/wd-eva02-tagger-2026-canary-onnx-fp16). (without dist folder)

| File | Precision / Format | Recommended Backend | Notes |
| :--- | :--- | :--- | :--- |
| `dist/wd_fp16_b1.onnx` | Internal FP16 / FP32 I/O | CUDA, WebGPU / Vulkan | Primary GPU build, single file (`external_data=False`) |
| `dist/wd_fp32_b1.onnx` | FP32 | `CPUExecutionProvider` | Baseline; fastest on CPU |
| `dist/wd_int8_nbits_cpu_b1.onnx` | W8A32 (`MatMulNBits`, 8-bit, block=128) | `CPUExecutionProvider` only (ORT 1.22+) | Smaller download/RAM footprint *(Warning: slower on CPU)* |
| `dist/manifest.json` | Metadata | Deployment / verification | I/O specs, preprocessing, SHA-256 checksums, file sizes |

## I/O & Preprocessing

- **Input**: `input` — `float32[1, 3, 448, 448]` (fixed `batch=1`)
- **Output 1**: `output` — `float32[1, 16473]` (logits)
- **Output 2**: `embedding` — `float32[1, 1024]` (**raw** penultimate vector; L2-normalize in `float32` on the host before storing/searching)
- **Preprocessing**: **RGB**, **NCHW**, composite alpha onto white → EXIF orientation fix → aspect-preserving white padding (`448×448`, `BICUBIC`) → `/ 255.0` → `(x - 0.5) / 0.5` (`[-1.0, 1.0]`)

## Documentation

For build/verification commands, quantization evaluation results, and detailed notes:

- English: [ONNX.md](./ONNX.md)
- 한국어: [ONNX.KO.md](./ONNX.KO.md)
