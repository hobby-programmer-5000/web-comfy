# WebComfy Mobile — 모바일 브라우저 WebGPU DAG 메모리 오케스트레이터 & SLM/Diffusion 최적화 랩

[![Preprint DOI](https://img.shields.io/badge/Preprint%20DOI-10.5281%2Fzenodo.24690055-6366f1?style=flat-square)](https://doi.org/10.5281/zenodo.24690055)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24689120.svg)](https://doi.org/10.5281/zenodo.24689120)
[![Live Demo](https://img.shields.io/badge/GitHub%20Pages-Live%20Demo-10b981?style=flat-square)](https://hobby-programmer-5000.github.io/web-comfy/)
[![Code License](https://img.shields.io/badge/Code-Apache%202.0-3b82f6?style=flat-square)](LICENSE)
[![Third-Party Models](https://img.shields.io/badge/Models-Open%20RAIL%2B%2B%20%2F%20Gemma%20%2F%20MIT-f59e0b?style=flat-square)](THIRD_PARTY_LICENSES.md)

**WebComfy Mobile**은 스마트폰 브라우저(**Android Chrome Vulkan** · **iOS Safari 26 Metal**)와 데스크톱 WebGPU에서 ComfyUI 스타일의 이종 멀티스테이지 생성 파이프라인(**SLM → CLIP → 1-Step Diffusion UNet → Tiled VAE / TAESD**)을 **OOM 없이** 실행하기 위한 오픈소스 **WebGPU DAG 메모리 오케스트레이션 프로토타입 및 정량 벤치마크 연구 랩**입니다.

- **웹에서 바로 실행 (GitHub Pages):** <https://hobby-programmer-5000.github.io/web-comfy/>
- **연구 논문 & 프리프린트 PDF (`paper/`):** [**Preprint PDF (`paper/webcomfy_paper.pdf`)**](paper/webcomfy_paper.pdf) · [Markdown (`paper/webcomfy_paper.md`)](paper/webcomfy_paper.md) · [LaTeX (`paper/webcomfy_paper.tex`)](paper/webcomfy_paper.tex) · [BibTeX (`paper/references.bib`)](paper/references.bib) · [정량 벤치마크 (`benchmarks/`)](benchmarks/)
- **실사 모델 원클릭 다운로드 (Hugging Face Hub):** [`shin91/sdxs-512-0.9-webcomfy-q4f16`](https://huggingface.co/shin91/sdxs-512-0.9-webcomfy-q4f16) (`~692 MB`, `CreativeML Open RAIL++-M`, 원본 [`IDKiro/sdxs-512-0.9`](https://huggingface.co/IDKiro/sdxs-512-0.9)) — GitHub Pages에는 가중치를 포함하지 않으며, 웹 UI의 **원클릭 다운로드 버튼**으로 브라우저 OPFS에 1회 캐시해 어느 PC·모바일에서도 로컬 파일 없이 512×512 실사를 생성할 수 있습니다.
- **로컬 실행:** `npm install && npm run build:pages && npm run serve:docs` → `http://127.0.0.1:4174/`

---

## 왜 모바일 브라우저에서 ComfyUI를 돌리기 어려운가?

1. **`onnxruntime-web`의 `session.release()` VRAM 잔류 (`microsoft/onnxruntime#34237`) & 축소 불가 WASM 힙 (`#21673`):** 단일 `GPUDevice` 위에 복수 세션을 올리거나 순차 교체하면 해제된 세션의 GPU 버퍼가 반환되지 않고 선형 누적되며, 확장된 `WebAssembly.Memory` 역시 OS로 반환되지 않습니다.
2. **모바일 OS 강제 종료 임계치:** iOS Safari의 Jetsam(`ActiveHard 2048 MB (fatal)`)과 Android LMK는 SLM + CLIP + UNet + 비타일 VAE를 동시에 적재하는 즉시 탭을 강제 종료합니다.
3. **WebGPU 단일 버퍼 및 디스패치 병목:** 모바일 GPU의 `maxBufferSize` 기준선(128–256 MB)과 배치=1에서의 디스패치 오버헤드(`arXiv:2608.08730`) 때문에 청크 스트리밍과 커널 융합이 필수입니다.

---

## 4가지 연구 스튜디오 탭

1. **WebComfy DAG 스튜디오 (`DagStudioTab`):**
   - 4-노드 순차 파이프라인: **Stage 1 (`Gemma 3 270M IT` / `SmolLM2 360M` / `Qwen3 0.6B` `q4f16` WebGPU SLM)** → **Stage 2 (`OpenCLIP` BPE + `q4f16`)** → **Stage 3 (`SDXS-512-0.9` 1-step Euler `q4f16`)** → **Stage 4 (`AutoencoderTiny` 비타일 vs 9-타일 코사인 페더링 `Tiled VAE`)**
   - ComfyUI 해시 기반 상위 노드 캐싱(`CACHED`): 시드만 변경 시 SLM+CLIP 스킵, VAE 전환 시 UNet까지 스킵
   - RLAIF 시각 검수에서 도출한 **초소형 4-bit SLM 반반복 가드레일(`slmGuard.ts` + `no_repeat_ngram_size: 3`)** 탑재
2. **Policy A / B / C 메모리 실측 벤치마크 (`PolicyBenchmarkTab`):**
   - `GPUDevice.prototype.createBuffer`/`destroy` 전역 비침습 VRAM 계측 프록시(`vramProxy.ts`)로 실시간 Active/Peak GPU 버퍼 및 `session.release()` 후 잔류 누수량을 측정
   - **Policy A (Naive Shared Device)** vs **Policy B (Explicit `device.destroy()`)** vs **Policy C (Ephemeral Dedicated Worker + OPFS `FileSystemSyncAccessHandle` + `worker.terminate()`)** 정량 비교 및 JSON 내보내기
3. **Custom WGSL 커널 랩 (`WgslKernelLabTab`):**
   - `arXiv:2608.08730` 방식 순차 디스패치 오버헤드 프로파일러(Naive Sync 왜곡 vs 100–1000회 한계 비용 µs/dispatch)
   - **Unfused (4 dispatches/iter) vs Fused `W4A16 + FP16 LoRA` (2 dispatches/iter, SVDQuant 패턴)** WGSL 커널(모바일 W3C 기준 ≤ 6 storage buffers 준수, `shader-f16` 자동 활성화, CPU 참조값 수치 검증)
4. **기기 진단 · OPFS 샤드 저장소 (`DeviceOpfsTab`):**
   - `adapter.limits`·`features`·OPFS `FileSystemSyncAccessHandle` R/W MB/s 측정, 로컬/Hugging Face CORS 스트리밍 임포트 및 `/local-models/` 원클릭 OPFS 로드

---

## 실측 벤치마크 요약 (로컬 PC · NVIDIA RTX 2070 Max-Q · Chrome WebGPU · `onnxruntime-web@1.31.1`)

### 1. DAG 메모리 오케스트레이션 Policy A vs B vs C (OPFS 외부 가중치 실측)

| 워크로드 | Policy A (Naive Shared Device) | Policy B (`device.destroy()`) | **Policy C (Ephemeral Worker + OPFS)** |
| :--- | :---: | :---: | :---: |
| **표준 (`1회 × 4 × 32MB = 128MB`)** | Peak `160.58 MB` / **잔류 `128.58 MB`** (`1,416.9 ms`) | Peak `64.00 MB` / 잔류 `0.00 MB` (`1,707.0 ms`) | **Peak `64.00 MB` (-60.1%) / 잔류 `0.00 MB`** (`3,608.8 ms`) |
| **반복 누수 (`2회 × 4 × 32MB`)** | Peak `288.58 MB` / **잔류 `256.58 MB`** (`3,635.7 ms`) | Peak `64.00 MB` / 잔류 `0.00 MB` (`7,682.2 ms`) | **Peak `64.00 MB` (-77.8%) / 잔류 `0.00 MB`** (`10,279.9 ms`) |
| **고부하 (`1회 × 4 × 64MB = 256MB`)** | Peak `321.08 MB` / **잔류 `257.08 MB`** (`4,547.8 ms`) | Peak `128.00 MB` / 잔류 `0.00 MB` (`2,879.8 ms`) | **Peak `128.00 MB` (-60.1%) / 잔류 `0.00 MB`** (`4,895.1 ms`) |
| **대형 샤드 (`1회 × 4 × 128MB = 512MB`)** | Peak `642.08 MB` / **잔류 `514.08 MB`** (`10,809.6 ms`) | — | **Peak `256.00 MB` (-60.1%) / 잔류 `0.00 MB` (`10,659.1 ms`, A보다 150ms 빠름)** |

### 2. 실제 4-신경망 512×512 WebGPU 생성 실측 (`Policy C` · `SDXS-512-0.9 q4f16` + `Gemma 3 270M IT`)

| 스테이지 | 실제 모델 (가중치 크기 · 정합성) | Peak GPU Buffer | 소요 시간 | 종료 후 잔류 VRAM |
| :--- | :--- | :---: | :---: | :---: |
| **Node 1 (SLM)** | `onnx-community/gemma-3-270m-it-ONNX` (`q4f16`) | `327.85 MB` | `3,929.9 ms` (웜) | **0.00 MB** |
| **Node 2 (CLIP)** | `clip_text_encoder.onnx` (`253.14 MB`, `q4f16`, cos `0.9827`) | `328.41 MB` | `1,497–2,252 ms` | **0.00 MB** |
| **Node 3 (UNet)** | `unet_denoiser.onnx` (`433.09 MB`, `q4f16`, cos `0.999883`) | `776.96 MB` | `3,259–6,070 ms` | **0.00 MB** |
| **Node 4A (Untiled TAESD)** | `taesd_decoder.onnx` (`4.69 MB`, FP32, 1타일, cos `1.0000`) | `607.06 MB` | `2,127.2 ms` | **0.00 MB** |
| **Node 4B (9-Tile Tiled VAE)** | `taesd_decoder.onnx` (**9 오버랩 타일 + 코사인 페더링**) | **`167.37 MB` (-72.4%)** | **`1,103–1,466 ms` (1.45× 빠름)** | **0.00 MB** |

- **WGSL 커널 랩 실측 (PC vs Android Adreno-7xx):**
  - **로컬 PC (`RTX 2070 Max-Q`):** 순차 디스패치 한계 비용 **`8.0 µs/dispatch`** (Naive `3,401 µs`, `425.1×` 왜곡) · Fused `W4A16 + LoRA` (`512²`, `r=16`, `f16`) **`57.10 → 33.92 ms` (`1.68×` 가속)** · OPFS W `416.7` / R `1,764.1 MB/s`.
  - **Android (`Qualcomm Adreno-7xx` · Chrome 156 Vulkan):** `f16/subgroups/ts` 전부 `ON`, `maxBufferSize=2.00 GB`, `maxStorageBufferBindingSize=128.00 MB`, `crossOriginIsolated=true`, OPFS W `170.6–183.7` / R `975.6–1,136.4 MB/s`, 순차 디스패치 한계 비용 **`6.11 µs/dispatch`** (Naive `2,563.5 µs`, `419.6×` 왜곡, 1000회 `7.875 ms`), Fused `W4A16 + LoRA` (`512²`, `r=16`, `f16`) **`16.94 → 13.61 ms` (`1.24×` 가속, `PASS`)**.

### 3. 실기기 모바일 검증 결과 (Android `Adreno-7xx` Vulkan & 구형 iOS Safari)

실제 스마트폰 브라우저에서 수집한 원본 JSON은 [`benchmarks/`](benchmarks/)에 보관되어 있습니다.

| 워크로드 · 기기 | Policy A (Naive Shared Device) | Policy B (`device.destroy()`) | **Policy C (Ephemeral Worker + OPFS)** |
| :--- | :---: | :---: | :---: |
| **Android `Adreno-7xx` `4×16MB`** | Peak `80.33 MB` / **잔류 `64.33 MB`** (`3,133.1 ms`) | Peak **`32.00 MB` (-60.2%)** / 잔류 **`0.00 MB`** (**`856.7 ms`**) | Peak **`32.00 MB` (-60.2%)** / 잔류 **`0.00 MB`** (`2,827.8 ms`) |
| **Android `Adreno-7xx` `4×32MB`** | Peak `160.58 MB` / **잔류 `128.58 MB`** (`2,337.0 ms`) | Peak **`64.00 MB` (-60.1%)** / 잔류 **`0.00 MB`** (**`1,073.8 ms`**) | Peak **`64.00 MB` (-60.1%)** / 잔류 **`0.00 MB`** (`2,411.2 ms`, A 대비 `+3.2%`) |
| **구형 iOS Safari (저램 기기)** | `Queue Prompt` 실행 시 WebContent Jetsam 크래시 | — | iOS 전용 `cooldownMs=250ms` + 8 MB 경량 프록시 보호 패치 적용 |

- **실기기 핵심 발견 ① — "Vocab-Binding Wall" (`maxStorageBufferBindingSize = 128 MB`):** Android `Adreno-7xx`에서 총 Peak가 더 작은 `Gemma 3 270M IT` (`262K` 대형 어휘 임베딩)는 단일 바인딩 상한(`128 MB`)으로 폴백된 반면, 어휘가 `49K`인 **`SmolLM2 360M q4f16`**은 실제 WebGPU 추론(`Peak 413.73 MB` → Policy C 종료 후 **`Residual 0.00 MB`**)을 완주했습니다. 이를 반영해 모바일 기본 SLM을 `SmolLM2-360M-Instruct-ONNX` / `SmolLM2-135M-Instruct-ONNX`로 자동 분기합니다.
- **실기기 핵심 발견 ② — Android `Adreno-7xx` `MatMulNBits` 조용한 수치 왜곡 + `CLIP BOS` 불변 지문 자동 복구 (512×512 실사 생성 성공!):**
  - 외부 `GPUDevice` 주입 제거(`WebGPU native`)로 `MapAsyncStatus: 4` 크래시는 해소되었으나, Adreno-7xx Vulkan 드라이버의 4-bit `MatMulNBits` 셰이더에서 **조용한 수치 왜곡**이 발생함을 실측했습니다(특히 CLIP은 마지막 `final_layer_norm`이 망가진 벡터의 `std`를 `≈ 1.0`으로 위장).
  - 이를 해결하기 위해 모든 프롬프트에서 불변인 **CLIP 첫 토큰(`<|startoftext|>`) 16차원 코사인 지문 검증(`cos ≥ 0.90`)**과 **UNet 디노이즈 분산 검증(`std ∈ [0.1, 3.5]`)**을 도입([`tensorSanity.ts`](src/engine/tensorSanity.ts))하여, 깨진 `MatMulNBits` 스테이지(`CLIP`·`UNet`)만 새 Worker의 정밀 ARM64 SIMD `WASM`으로 자동 복구하고 **FP32 `TAESD` VAE는 Adreno WebGPU 가속을 유지**하도록 구현했습니다.
  - **Android Chrome 156 (`Adreno-7xx`) 512×512 실사 생성 최종 실측 (GitHub Pages 원클릭 HF 다운로드, 설치 0):** **`Total 28,730.2 ms · Peak GPU 167.37 MB · Residual 0.00 MB · 9 tile(s)`** — 데스크톱 RTX 2070과 동일한 네온 서울 골목 512×512 실사 이미지 온디바이스 생성 검증 완료!
- **실기기 핵심 발견 ③ — 구형 iOS Safari WebKit Jetsam 경계:** iOS에서는 모든 브라우저가 WebKit 엔진과 엄격한 `WebContent` 프로세스 Jetsam 상한(구형 3–6 GB 기기 ~600–1200 MB)을 공유하므로, `28.75 MB asyncify.wasm` 컴파일 + `432 MB` UNet 외부 가중치 로딩 시 Safari 탭이 OS에 의해 강제 종료됩니다(8 GB+ 최신 iPhone Pro 또는 iOS Safari WebGPU 메모리 한계 상향 필요).

- **정량 화질·가드레일 검증 (`benchmarks/eval_image_fidelity.py`, `benchmarks/eval_slm_guard.mjs`):**
  - **9-타일 코사인 페더링 VAE vs 비타일 TAESD (4개 512×512 프리셋 평균):** Peak VRAM **`-72.4%`** (`607.06 → 167.37 MiB`), 디코드 속도 **`1.45×`** 향상에도 **PSNR `36.06 dB`**, **SSIM `0.9883`**, **MAE `1.683/255` (`0.66%`)**, 타일 경계 그라디언트 비율 증가량 **`Δ = +0.0123`** (`1.0438` vs `1.0315`)로 육안 이음새 없는 품질 보존을 입증([`paper_quantitative_metrics.json`](benchmarks/paper_quantitative_metrics.json)).
  - **프롬프트 불변 `CLIP BOS[:16]` 코사인 가드 (`τ = 0.90`):** 정상 30개 프롬프트 **`FPR = 0.0%`** (최소/평균 코사인 `1.0000`), `LayerNorm` 위장 오염 1,000샘플 **`TPR = 100.0%`** (최대 `0.6767`, 안전 마진 `+0.2233`).
  - **3종 4-bit Instruct SLM × 12프롬프트 = 36회 RLAIF 가드레일 벤치마크:** `SmolLM2-135M` (`54 MiB`, 서사 드리프트 하한선 확인), **`SmolLM2-360M` (`90 MiB`, 모바일 기본 권장)**, **`Gemma 3 270M IT` (`320 MiB`, 데스크톱 기본 권장)** 전 구간 원시 아티팩트 `0/36`, 핵심 피사체 보존율 `100%`([`paper_slm_guard_eval.json`](benchmarks/paper_slm_guard_eval.json)).

---

## 모델 변환 (로컬 또는 Google Colab)

저장소에는 서드파티 대형 모델 가중치를 포함하지 않습니다. [`colab/WebComfy_Colab_Export.ipynb`](colab/WebComfy_Colab_Export.ipynb) 또는 로컬 CLI로 `SDXS-512-0.9` + `AutoencoderTiny` ONNX 번들을 추출할 수 있습니다.

```bash
# uv + Python 3.12 격리 환경 예시
uv venv --python 3.12 .venv-export
uv pip install --python .venv-export/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv-export/Scripts/python.exe diffusers transformers accelerate safetensors onnx onnxruntime onnxconverter-common onnxscript huggingface_hub pillow
.venv-export/Scripts/python.exe colab/export_webcomfy_models.py --backbone sdxs-512-0.9 --out-dir webcomfy_export --device cpu
```

생성된 `webcomfy_export/` 파일들은 `npm run serve:docs` 실행 시 `/local-models/`로 자동 마운트되어 **Tab 4의 원클릭 OPFS 로드** 버튼으로 즉시 불러올 수 있습니다.

---

## 로컬 실행 및 빌드

```bash
npm install
npm test             # Vitest 단위 테스트 (6개 스위트 / 20개 테스트)
npm run dev          # 개발 서버 (http://localhost:5174)
npm run build:pages  # docs/ GitHub Pages 정적 배포 번들 갱신
npm run serve:docs   # docs/ 및 /local-models/ 로컬 미리보기 (http://127.0.0.1:4174)
```

`dev`, `preview`, `serve:docs`는 기본으로 이 PC(127.0.0.1)에서만 열린다. 같은 Wi-Fi의 휴대폰에서 접속해 시험하려면 환경변수 `HOST=0.0.0.0`을 주고 실행한다(PowerShell: `$env:HOST='0.0.0.0'; npm run serve:docs`).

---

## Contributors (역할 분담)

| Contributor | 역할 | 주요 담당 영역 |
| :--- | :--- | :--- |
| **[@hobby-programmer-5000](https://github.com/hobby-programmer-5000)** | Creator · Research & QA Lead | 모바일 브라우저 WebGPU ComfyUI/SLM 최적화 연구 방향 기획, 로컬 GPU 및 Android/iPhone 실기기 검증 환경 제공, 실험 우선순위 결정, 공개 저장소 및 GitHub Pages 운영 |
| **[@antigravity-bot](https://github.com/antigravity-bot)** (Antigravity) | AI Research & Engineering Partner | 3트랙 심층 문헌·생태계 리서치, 전역 WebGPU VRAM 계측 프록시·OPFS 청크 스트리머·Policy A/B/C DAG 엔진·WGSL 커널 랩 구현, `SDXS-512-0.9` `MatMulNBits q4f16` 변환 파이프라인 및 RLAIF 시각 검수·SLM 가드레일 개발, 단위 테스트 및 브라우저 E2E 검증 |

---

## 참고 문헌 및 출처

- Maczan (2026). *Characterizing / Measuring and Reducing WebGPU Dispatch Overhead for LLM Inference* (`arXiv:2604.02344`, `arXiv:2608.08730`).
- Ruan et al. (2024). *WebLLM: A High-Performance In-Browser LLM Inference Engine* (`arXiv:2412.15803`).
- Levine et al. (2026). *Llamas on the Web (LlamaWeb): Memory-Efficient, Performance-Portable, and Multi-Precision LLM Inference with WebGPU* (`arXiv:2605.20706`).
- Song et al. (2024). *SDXS: Real-Time One-Step Latent Diffusion Models with Image Conditions* (`arXiv:2403.16627`).
- Li et al. (ICLR 2025). *SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models* (`arXiv:2411.05007`).
- Zhao et al. (ECCV 2024). *MixDQ: Memory-Efficient Few-Step Text-to-Image Diffusion Models with Metric-Decoupled Mixed Precision Quantization* (`arXiv:2405.17873`).
- Gemma Team (2025). *Gemma 3 Technical Report* (`arXiv:2503.19786`).
- Allal et al. (2025). *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model* (`arXiv:2502.02737`).
- Wang et al. (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity*. IEEE TIP, 13(4):600–612. DOI: `10.1109/TIP.2003.819861`.
- ONNX Runtime WebGPU EP Memory Reclamation Issues: `microsoft/onnxruntime` `#34237`, `#21673`, `#33751`.

---

## 인용 (Citation)

```bibtex
@misc{hobbyprogrammer5000_2026_webcomfy_preprint,
  author       = {hobby-programmer-5000},
  title        = {{WebComfy Mobile: Zero-Leak Ephemeral-Worker Orchestration and Self-Healing Numerical Guards for In-Browser Mobile Diffusion DAGs}},
  month        = nov,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24690055},
  url          = {https://doi.org/10.5281/zenodo.24690055}
}
```

- **논문 프리프린트 DOI (Zenodo Preprint · CC BY 4.0):** [`10.5281/zenodo.24690055`](https://doi.org/10.5281/zenodo.24690055) (`v1`: [`10.5281/zenodo.24690056`](https://doi.org/10.5281/zenodo.24690056))
- **소프트웨어 아카이브 DOI (Zenodo Software · Apache-2.0):** [`10.5281/zenodo.24689120`](https://doi.org/10.5281/zenodo.24689120) (`v1.0.0`: [`10.5281/zenodo.24689121`](https://doi.org/10.5281/zenodo.24689121))

---

## 라이선스

- **소스 코드 (`src/`, `scripts/`, `colab/`):** [Apache License 2.0](LICENSE)
- **서드파티 모델 및 런타임 라이선스 고지:** [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
