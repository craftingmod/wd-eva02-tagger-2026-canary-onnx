## ONNX Export (`batch=1`, FP32 I/O + raw `embedding`)

[English](./ONNX.md) | [한국어](./ONNX.KO.md)

Exports the `eva02_large_patch14_448` model using standard attention ops (`fused_attn=False`) to generate three ONNX bundles (`FP32` / `FP16` / `W8A32`) that output both **classification logits (`output`)** and the **raw penultimate vector before the classification head (`embedding`)**, along with `dist/manifest.json` (including SHA-256 checksums).

### I/O Specification (common to all 3 bundles)

- Input: `input` — `float32[1, 3, 448, 448]` (no dynamic axes, fixed `batch=1`)
- Output 1: `output` — `float32[1, 16473]` (logits)
- Output 2: `embedding` — `float32[1, 1024]` (**raw** penultimate vector; L2 normalization is omitted inside the graph to prevent FP16 overflow—L2-normalize in `float32` on the host before storing/searching)
- Preprocessing (per `config.json`): **RGB** (not BGR), **NCHW**, composite transparent regions onto white → EXIF orientation fix → aspect-preserving white padding (`448×448`, `BICUBIC`) → `/ 255.0` → `(x - 0.5) / 0.5` (`[-1.0, 1.0]`)

### Artifacts & Recommended Backends

| File | Precision / Method | Recommended Backend | Notes |
| :--- | :--- | :--- | :--- |
| `dist/wd_fp16_b1.onnx` | Internal FP16 (`model.half()`) / **FP32 I/O** | CUDA, WebGPU/Vulkan | Primary GPU build, single file (`external_data=False`), zero `FLOAT` initializers |
| `dist/wd_fp32_b1.onnx` | FP32 | `CPUExecutionProvider` | Baseline; fastest on AMD Zen 3 CPUs |
| `dist/wd_int8_nbits_cpu_b1.onnx` | **W8A32** (`MatMulNBits`, 8-bit, block=128) | `CPUExecutionProvider` **only** (ORT 1.22+) | For reducing CPU download size / RAM usage |
| `dist/manifest.json` | Metadata | Deployment / verification | I/O specs, preprocessing, SHA-256 checksums, file sizes |

### Build & Verification Commands

```powershell
# Install dependencies
uv sync

# Build FP32 + FP16 (FP32 I/O) + W8A32 (MatMulNBits) + manifest.json
uv run wd-export-onnx --weights model.safetensors

# Regenerate only W8A32 + manifest.json from an existing FP32 model
uv run wd-export-onnx --only-w8a32

# Verify cosine similarity, Top-20 match rate, and CPU inference time against FP32
uv run python -m wd_eva02_tagger_2026_canary.check
```

---

## Quantization Evaluation (20 local images from `dataset/`, Intel i9-13900K `CPUExecutionProvider`)

Loss metrics and CPU inference time compared against `dist/wd_fp32_b1.onnx` on 20 real dataset images (`seed=123`, `batch=1`, mean after 1 warmup run).

| Model | `logits cos` (min) | `logits max / mean` | `top20` Match | `emb cos` (min) | `emb max / mean` | CPU Time (i9-13900K) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `wd_fp32_b1.onnx` | `1.000000` | `0 / 0` | `100.0%` | `1.000000` | `0 / 0` | `~1438 ms` (`x1.00`) | **Adopted (CPU speed priority)** |
| `wd_fp16_b1.onnx` | **`1.000000`** (`1.000000`) | `0.0338 / 0.004496` | **`99.8%`** | **`0.999998`** (`0.999995`) | `0.0416 / 0.008183` | `1772.4 ms` (`x0.80`, ref `1414.7 ms`) | **Adopted (CUDA / WebGPU)** |
| `wd_int8_nbits_cpu_b1.onnx` **(W8A32)** | **`0.999996`** (`0.999990`) | `0.2215 / 0.028163` | **`98.8%`** | **`0.999910`** (`0.999795`) | `0.3072 / 0.053716` | `1773.2 ms` (`x0.81`) | **Adopted (CPU size reduction)** |
| *INT8 Static QDQ (`reduce_range=True`)* | `~0.95` | — | `10~20%` | `~0.10` | — | — | Excluded (activation quantization collapse) |
| *INT8 Dynamic (`reduce_range=True`)* | `0.959998` (`0.953502`) | `19.7999 / 3.577872` | `8.0%` | `0.036624` (`-0.052239`) | `40.7249 / 5.082521` | `1067.8 ms` (`x1.33`, ref `1420.1 ms`) | Excluded (activation quantization collapse) |

### Key Takeaways

1. **EVA-02 Large is highly sensitive to INT8 activation quantization**: Both Static QDQ and Dynamic collapsed `emb cos` to `0.03–0.10`, whereas weight-only **W8A32 (`MatMulNBits`)** was virtually lossless with `logits cos=0.999996`, `emb cos=0.999910`, and `top20=98.8%`. *(Note: Static/Dynamic `logits cos` appears relatively high at `0.95–0.96` only because most of the 16,473 tags are dominated by negative bias.)*
2. **Zen 3 CPU (non-VNNI) speed characteristics**: Because `448×448` ViT-Large (`1025` tokens) is heavily compute-bound, runtime unpacking makes W8A32 slightly slower than FP32 at `x0.81` (`1438.0 ms → 1773.2 ms`). Choose **FP32 for CPU speed**, or **W8A32 for smaller download/RAM footprint**.
3. **GPU backends (CUDA / WebGPU/Vulkan)**: `wd_fp16_b1.onnx` runs all internal ops and weights in 100% FP16 while keeping FP32 I/O fixed, so it can be used as a drop-in replacement without changing host pre/post-processing code.
