# Third-Party Models, Runtimes, and License Notices

Original source code in **WebComfy Mobile** (`src/`, `scripts/`, `colab/`, `public/coi-serviceworker.js`, and build configuration) is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

WebComfy Mobile does **not** redistribute third-party neural network weights inside this Git repository. Model weights are streamed directly from their upstream Hugging Face repositories at runtime or exported locally by the user via [`colab/export_webcomfy_models.py`](colab/export_webcomfy_models.py) and remain governed by their respective upstream licenses below.

---

## 1. Upstream Generative Models (Not Bundled in Git; User-Fetched / User-Exported)

| Model / Component | Upstream Repository | License | Usage in WebComfy Mobile |
| :--- | :--- | :--- | :--- |
| **SDXS-512-0.9 (`q4f16` ONNX Bundle)** (1-step Diffusion UNet, OpenCLIP Text Encoder & native `AutoencoderTiny`) | Upstream: [`IDKiro/sdxs-512-0.9`](https://huggingface.co/IDKiro/sdxs-512-0.9) · WebGPU ONNX mirror: [`shin91/sdxs-512-0.9-webcomfy-q4f16`](https://huggingface.co/shin91/sdxs-512-0.9-webcomfy-q4f16) | **CreativeML Open RAIL++-M** (`openrail++`) | Default 1-step 512×512 diffusion backbone streamed directly from Hugging Face Hub into browser OPFS (`~692 MB`) or exported locally via `colab/export_webcomfy_models.py` |
| **TAESD** (Tiny AutoEncoder for Stable Diffusion) | [`madebyollin/taesd`](https://huggingface.co/madebyollin/taesd) | **MIT License** | Optional ultra-light decoder for SD-Turbo / SD 1.5 backbones |
| **SD-Turbo** (optional alternative backbone in export CLI) | [`stabilityai/sd-turbo`](https://huggingface.co/stabilityai/sd-turbo) | **Stability AI Non-Commercial Research Community License** | Optional selectable backbone in `colab/export_webcomfy_models.py` (subject to upstream commercial terms) |
| **Gemma 3 270M IT ONNX** (Stage 1 SLM) | [`onnx-community/gemma-3-270m-it-ONNX`](https://huggingface.co/onnx-community/gemma-3-270m-it-ONNX) (upstream: Google Gemma 3) | **Gemma Terms of Use** (`gemma`) | Desktop Stage 1 WebGPU `q4f16` prompt expansion SLM (`262K` vocab; requires `maxStorageBufferBindingSize > 128 MB`) |
| **SmolLM2 360M Instruct ONNX** (Stage 1 SLM) | [`onnx-community/SmolLM2-360M-Instruct-ONNX`](https://huggingface.co/onnx-community/SmolLM2-360M-Instruct-ONNX) (upstream: HuggingFaceTB) | **Apache License 2.0** | Default mobile-safe Stage 1 WebGPU `q4f16` Instruct SLM (`49K` vocab, passes Android Adreno `128 MB` binding limit) |
| **SmolLM2 135M Instruct ONNX** (Stage 1 SLM) | [`onnx-community/SmolLM2-135M-Instruct-ONNX`](https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX) (upstream: HuggingFaceTB) | **Apache License 2.0** | Ultra-light (`112 MB`) Stage 1 WebGPU `q4f16` Instruct SLM for memory-constrained mobile devices |
| **Qwen3 0.6B ONNX** (Stage 1 SLM) | [`onnx-community/Qwen3-0.6B-ONNX`](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX) (upstream: [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B)) | **Apache License 2.0** | Optional desktop Stage 1 WebGPU `q4f16` SLM (`/no_think` mode) |

> **Important Compliance Notice:** Users who export or host converted ONNX derivatives of `IDKiro/sdxs-512-0.9` (`openrail++`), `stabilityai/sd-turbo`, or `Gemma 3` (`gemma`) must preserve the respective upstream use-restriction notices and terms of use. Upstream authors do not endorse WebComfy Mobile.

---

## 2. Bundled Browser Runtimes & Frontend Dependencies (`package.json`, `docs/`)

- **ONNX Runtime Web (`onnxruntime-web`, including WebGPU/WASM binaries in `docs/ort/` and `docs/assets/`):** **MIT License** — Microsoft Corporation (<https://github.com/microsoft/onnxruntime>)
- **Transformers.js (`@huggingface/transformers`):** **Apache License 2.0** — Hugging Face (<https://github.com/huggingface/transformers.js>)
- **React 19 & React DOM:** **MIT License** — Meta Platforms, Inc.
- **Tailwind CSS v4 (`tailwindcss`, `@tailwindcss/vite`):** **MIT License** — Tailwind Labs, Inc.
- **Vite & Vitest:** **MIT License**
- **Lucide Icons (`lucide-react`):** **ISC License**
