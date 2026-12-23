---
license: apache-2.0
library_name: timm
---

# WD EVA02 Tagger 2026 Canary

**Training Data cutoff**: 20260518, danbooru ID 11403645
Tag metadata source:
[u-haru/danbooru-tags-20260518](https://huggingface.co/datasets/u-haru/danbooru-tags-20260518).

**Reference**: base model
[SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3)


## Model Bio


- 5,999 new tags added (2,205 character + 3,794 general), 16,473 total.
- Trained on images with IDs above 7,220,105(Original model knowledge cutoff), modulo 0000-0899
- Validated modulo 0900-0949
- Per-label operating-point recentering post-training

## Validation results

`P=R: threshold = 0.6094, F1 = 0.5416`

## Inference code examples

For timm: https://github.com/neggles/wdv3-timm

```python
import timm
from safetensors.torch import load_file

model = timm.create_model("eva02_large_patch14_448", pretrained=False, num_classes=16473)
model.load_state_dict(load_file("model.safetensors"), strict=True)
model.eval()
```

---

## ONNX Export (`batch=1`, FP32 I/O + raw `embedding`)

`eva02_large_patch14_448` 모델을 `fused_attn=False` 표준 Attention op으로 내보내 **분류 로짓(`output`)**과 **분류 헤드 직전 raw 벡터(`embedding`)**를 함께 출력하는 3종 ONNX 번들(`FP32` / `FP16` / `W8A32`)과 `dist/manifest.json`(SHA-256 포함)을 생성합니다.

### 입출력 규격 (3종 공통)

- Input: `input` — `float32[1, 3, 448, 448]` (동적 축 없음, `batch=1` 고정)
- Output 1: `output` — `float32[1, 16473]` (logits)
- Output 2: `embedding` — `float32[1, 1024]` (**raw** penultimate vector; FP16 오버플로 방지를 위해 그래프 내부 L2 정규화 미포함, 호스트에서 `float32`로 L2 정규화 후 저장/검색)
- 전처리 (`config.json` 기준): **RGB** (BGR 아님), **NCHW**, 투명 영역 흰색 합성 → EXIF 회전 보정 → 종횡비 유지 흰색 패딩(`448×448`, `BICUBIC`) → `/ 255.0` → `(x - 0.5) / 0.5` (`[-1.0, 1.0]`)

### 산출물 & 권장 백엔드

| 파일 | 정밀도 / 방식 | 권장 백엔드 | 비고 |
| :--- | :--- | :--- | :--- |
| `dist/wd_fp16_b1.onnx` | 내부 FP16 (`model.half()`) / **FP32 I/O** | CUDA, WebGPU/Vulkan | GPU 주력, 단일 파일(`external_data=False`), `FLOAT` initializer 0개 |
| `dist/wd_fp32_b1.onnx` | FP32 | `CPUExecutionProvider` | 기준선, AMD Zen 3 CPU 속도 최선 |
| `dist/wd_int8_nbits_cpu_b1.onnx` | **W8A32** (`MatMulNBits`, 8-bit, block=128) | `CPUExecutionProvider` **전용** (ORT 1.22+) | CPU 용량/RAM 절감용 |
| `dist/manifest.json` | 메타데이터 | 배포/검증용 | I/O 스펙, 전처리, SHA-256 체크섬, 파일 크기 |

### 빌드 & 검증 명령어

```powershell
# 의존성 설치
uv sync

# FP32 + FP16(FP32 I/O) + W8A32(MatMulNBits) + manifest.json 빌드
uv run wd-export-onnx --weights model.safetensors

# 기존 FP32 모델로 W8A32 + manifest.json만 재생성
uv run wd-export-onnx --only-w8a32

# FP32 대비 코사인 유사도, Top-20 일치율, CPU 추론 시간 검증
uv run python -m wd_eva02_tagger_2026_canary.check
```

---

## Quantization Evaluation (로컬 `dataset/` 20장, AMD Zen 3 `CPUExecutionProvider`)

실제 데이터셋 20장(`seed=123`, `batch=1`, 워밍업 1회 후 평균)을 기준으로 `dist/wd_fp32_b1.onnx` 대비 손실도와 CPU 추론 시간을 측정한 결과입니다.

| 모델 | `logits cos` (min) | `logits max / mean` | `top20` 일치율 | `emb cos` (min) | `emb max / mean` | CPU 시간 (Zen 3) | 채택 여부 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `wd_fp32_b1.onnx` | `1.000000` | `0 / 0` | `100.0%` | `1.000000` | `0 / 0` | `~1438 ms` (`x1.00`) | **채택 (CPU 속도 우선)** |
| `wd_fp16_b1.onnx` | **`1.000000`** (`1.000000`) | `0.0338 / 0.004496` | **`99.8%`** | **`0.999998`** (`0.999995`) | `0.0416 / 0.008183` | `1772.4 ms` (`x0.80`, ref `1414.7 ms`) | **채택 (CUDA / WebGPU)** |
| `wd_int8_nbits_cpu_b1.onnx` **(W8A32)** | **`0.999996`** (`0.999990`) | `0.2215 / 0.028163` | **`98.8%`** | **`0.999910`** (`0.999795`) | `0.3072 / 0.053716` | `1773.2 ms` (`x0.81`) | **채택 (CPU 용량 절감)** |
| *INT8 Static QDQ (`reduce_range=True`)* | `~0.95` | — | `10~20%` | `~0.10` | — | — | 제외 (활성화 양자화 붕괴) |
| *INT8 Dynamic (`reduce_range=True`)* | `0.959998` (`0.953502`) | `19.7999 / 3.577872` | `8.0%` | `0.036624` (`-0.052239`) | `40.7249 / 5.082521` | `1067.8 ms` (`x1.33`, ref `1420.1 ms`) | 제외 (활성화 양자화 붕괴) |

### 핵심 결론

1. **EVA-02 Large는 활성화(Activation) INT8 양자화에 매우 취약**: Static QDQ와 Dynamic 모두 `emb cos`가 `0.03~0.10` 수준으로 붕괴했으나, 가중치만 압축하는 **W8A32 (`MatMulNBits`)**는 `logits cos=0.999996`, `emb cos=0.999910`, `top20=98.8%`로 사실상 무손실이었습니다. *(참고: Static/Dynamic의 `logits cos`가 `0.95~0.96`으로 높아 보이는 것은 16,473개 태그 대부분이 음수 bias에 지배되기 때문입니다.)*
2. **Zen 3 CPU(비-VNNI) 속도 특성**: `448×448` ViT-Large(`1025` 토큰)는 compute-bound 성격이 강해, W8A32는 런타임 unpack 비용 때문에 FP32 대비 `x0.81` (`1438.0 ms → 1773.2 ms`)로 다소 느립니다. **CPU 속도 우선이면 FP32**, **다운로드/RAM 용량 우선이면 W8A32**를 선택합니다.
3. **GPU 백엔드(CUDA / WebGPU/Vulkan)**: `wd_fp16_b1.onnx`는 내부 연산·가중치가 100% FP16이면서 입출력이 FP32로 고정되어 있어, 호스트 전/후처리 코드 변경 없이 그대로 사용할 수 있습니다.
