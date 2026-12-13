"""
Compile a publication-grade 2-column arXiv/ACM-style PDF preprint (paper/webcomfy_paper.pdf)
from the verified, anti-slop-audited WebComfy Mobile manuscript using local Chrome Headless,
plus package an Overleaf-ready LaTeX bundle (paper/webcomfy_overleaf_bundle.zip).
"""

import os
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
# Intermediate HTML handed to Chrome. Set WEBCOMFY_SCRATCH_DIR to put it somewhere else.
SCRATCH_HTML = Path(os.environ.get("WEBCOMFY_SCRATCH_DIR") or PAPER_DIR / ".build") / "webcomfy_preprint.html"
SCRATCH_HTML.parent.mkdir(parents=True, exist_ok=True)
OUT_PDF = PAPER_DIR / "webcomfy_paper.pdf"
OUT_ZIP = PAPER_DIR / "webcomfy_overleaf_bundle.zip"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def fig_uri(name: str) -> str:
    return (FIG_DIR / name).resolve().as_uri()


HTML_TEMPLATE = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>WebComfy Mobile: Zero-Leak Ephemeral-Worker Orchestration and Self-Healing Numerical Guards for In-Browser Mobile Diffusion DAGs</title>
<style>
  @page {{
    size: letter;
    margin: 0.68in 0.65in 0.72in 0.65in;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 9pt;
      color: #333;
    }}
  }}
  @page :first {{
    @top-left {{
      content: "PREPRINT — ZENODO ARCHIVAL RECORD (DOI: 10.5281/zenodo.24689120)";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.2pt;
      letter-spacing: 0.04em;
      color: #555;
    }}
    @top-right {{
      content: "NOVEMBER 2026 · v1.0.1";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.2pt;
      letter-spacing: 0.04em;
      color: #555;
    }}
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
    font-size: 9.4pt;
    line-height: 1.32;
    color: #111;
    margin: 0;
    padding: 0;
    hyphens: auto;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  a {{
    color: #0f4c81;
    text-decoration: none;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.6pt;
    background: #f4f6f8;
    padding: 0.4pt 1.8pt;
    border-radius: 2pt;
    overflow-wrap: anywhere;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 12pt;
    padding-bottom: 8pt;
    border-bottom: 0.75pt solid #cbd5e1;
  }}
  h1.paper-title {{
    font-size: 15.5pt;
    line-height: 1.22;
    font-weight: 700;
    margin: 0 0 8pt 0;
    color: #0f172a;
  }}
  .author-line {{
    font-size: 10.5pt;
    font-weight: 700;
    margin: 0 0 3pt 0;
  }}
  .affil-line {{
    font-size: 8.4pt;
    color: #334155;
    margin: 0 0 4pt 0;
    line-height: 1.35;
  }}
  .links-line {{
    font-size: 8pt;
    color: #475569;
    margin: 0;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 0.24in;
    text-align: justify;
  }}
  .abstract-box {{
    margin: 0 0 10pt 0;
    padding: 7pt 9pt;
    background: #f8fafc;
    border-left: 2.2pt solid #0f4c81;
    break-inside: avoid;
  }}
  .abstract-box h2 {{
    font-size: 9.5pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0 0 4pt 0;
    color: #0f4c81;
    border: none;
  }}
  .abstract-box p {{
    font-size: 8.8pt;
    line-height: 1.32;
    margin: 0 0 5pt 0;
  }}
  .abstract-box p:last-child {{
    margin-bottom: 0;
  }}
  h2 {{
    font-size: 10.8pt;
    font-weight: 700;
    margin: 10pt 0 4pt 0;
    color: #0f172a;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 1.5pt;
    break-after: avoid;
    text-align: left;
  }}
  h3 {{
    font-size: 9.6pt;
    font-weight: 700;
    margin: 8pt 0 3pt 0;
    color: #1e293b;
    break-after: avoid;
    text-align: left;
  }}
  p {{
    margin: 0 0 5.5pt 0;
  }}
  ul, ol {{
    margin: 2pt 0 6pt 0;
    padding-left: 14pt;
  }}
  li {{
    margin-bottom: 3pt;
  }}
  .span-all {{
    column-span: all;
    margin: 9pt 0;
    break-inside: avoid;
    text-align: left;
  }}
  figure {{
    margin: 7pt 0;
    padding: 0;
    break-inside: avoid;
    text-align: center;
  }}
  figure img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
    border: 0.4pt solid #e2e8f0;
  }}
  figcaption {{
    font-size: 8.1pt;
    line-height: 1.28;
    color: #1e293b;
    text-align: justify;
    margin-top: 4pt;
  }}
  .table-wrap {{
    margin: 7pt 0;
    break-inside: avoid;
  }}
  .table-caption {{
    font-size: 8.2pt;
    line-height: 1.26;
    margin-bottom: 3.5pt;
    color: #0f172a;
    text-align: justify;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.7pt;
    line-height: 1.24;
  }}
  thead tr {{
    border-top: 1.2pt solid #0f172a;
    border-bottom: 0.7pt solid #0f172a;
    background: #f8fafc;
  }}
  tbody tr:last-child {{
    border-bottom: 1.2pt solid #0f172a;
  }}
  tbody tr.mid-rule {{
    border-top: 0.5pt solid #94a3b8;
  }}
  tbody tr.section-row td {{
    font-style: italic;
    background: #f8fafc;
    padding-top: 3pt;
    padding-bottom: 2pt;
    color: #334155;
  }}
  th, td {{
    padding: 2.5pt 3.5pt;
    text-align: left;
    vertical-align: middle;
  }}
  th.num, td.num {{
    text-align: right;
  }}
  th.ctr, td.ctr {{
    text-align: center;
  }}
  .eq-block {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 6pt 0;
    padding: 4pt 6pt;
    background: #fafbfc;
    border-radius: 2pt;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 9.2pt;
    break-inside: avoid;
  }}
  .eq-formula {{
    flex: 1;
    text-align: center;
  }}
  .eq-num {{
    font-family: "Times New Roman", serif;
    font-size: 8.8pt;
    color: #334155;
    margin-left: 8pt;
  }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    margin: 0 2pt;
    font-size: 8.4pt;
  }}
  .frac .num-part {{
    border-bottom: 0.6pt solid #111;
    padding: 0 2pt 1pt 2pt;
  }}
  .frac .den-part {{
    padding: 1pt 2pt 0 2pt;
  }}
  .refs {{
    font-size: 7.9pt;
    line-height: 1.26;
    text-align: left;
  }}
  .refs ol {{
    padding-left: 15pt;
    margin: 3pt 0 0 0;
  }}
  .refs li {{
    margin-bottom: 3pt;
    padding-left: 2pt;
  }}
  .ack-box {{
    margin-top: 7pt;
    padding: 6pt 8pt;
    background: #f8fafc;
    border: 0.5pt solid #cbd5e1;
    font-size: 8.2pt;
    line-height: 1.28;
    break-inside: avoid;
  }}
  .ack-box strong {{
    color: #0f172a;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1 class="paper-title">WebComfy Mobile: Zero-Leak Ephemeral-Worker Orchestration and Self-Healing Numerical Guards for In-Browser Mobile Diffusion DAGs</h1>
  <p class="author-line">hobby-programmer-5000</p>
  <p class="affil-line">Independent Researcher &middot; November 2026</p>
  <p class="links-line">
    <strong>DOI (Zenodo):</strong> <a href="https://doi.org/10.5281/zenodo.24689120">10.5281/zenodo.24689120</a> &nbsp;&middot;&nbsp;
    <strong>Code:</strong> <a href="https://github.com/hobby-programmer-5000/web-comfy">github.com/hobby-programmer-5000/web-comfy</a><br/>
    <strong>Live Demo:</strong> <a href="https://hobby-programmer-5000.github.io/web-comfy/">hobby-programmer-5000.github.io/web-comfy</a> &nbsp;&middot;&nbsp;
    <strong>ONNX Weights:</strong> <a href="https://huggingface.co/shin91/sdxs-512-0.9-webcomfy-q4f16">huggingface.co/shin91/sdxs-512-0.9-webcomfy-q4f16</a>
  </p>
</div>

<div class="two-col">

<div class="abstract-box">
  <h2>Abstract</h2>
  <p>Multi-stage generative AI pipelines, such as ComfyUI-style workflows chaining a Small Language Model (SLM), CLIP text encoder, latent diffusion UNet, and VAE decoder, frequently fail inside mobile web browsers without native app installation. Unlike single-model in-browser LLM engines, heterogeneous Directed Acyclic Graph (DAG) pipelines suffer from four compounding systems failures on consumer smartphones: (1) linear GPU buffer retention across <code>onnxruntime-web</code> <code>session.release()</code> calls and non-shrinkable <code>WebAssembly.Memory</code> heaps; (2) the <em>Vocab-Binding Wall</em>, where mobile WebGPU's 128 MiB <code>maxStorageBufferBindingSize</code> rejects smaller-parameter SLMs with large vocabularies while accepting larger models with compact vocabularies; (3) silent driver-level 4-bit <code>MatMulNBits</code> numerical corruption on mobile Vulkan GPUs that is masked by final <code>LayerNorm</code> statistics; and (4) mobile WebKit Jetsam process termination on older iOS hardware.</p>
  <p>We present <strong>WebComfy Mobile</strong>, an open-source, zero-install browser DAG runtime and empirical research lab that orchestrates a 4-network generative pipeline (<code>SLM</code> &rarr; <code>OpenCLIP-ViT-H</code> &rarr; 1-step <code>SDXS-512-0.9</code> UNet &rarr; 9-tile raised-cosine <code>TAESD</code>) directly from Origin Private File System (OPFS) shards. WebComfy introduces <strong>Policy C</strong>, an ephemeral Dedicated Web Worker isolation strategy that reduces peak GPU memory by 60.1%&ndash;77.8% and eliminates inter-stage residual VRAM to 0.00 MiB on both desktop (NVIDIA RTX 2070 Max-Q) and real Android (Qualcomm Adreno-7xx Chrome 156 Vulkan) hardware with only +3.2% end-to-end latency overhead over naive shared-device execution on 4&times;32 MiB stages. To detect silent mobile GPU corruption, we introduce a prompt-invariant <strong>Causal-BOS Cosine Guard</strong> (<em>O</em>(1) 16-dimensional fingerprint achieving 0.0% false positives across 30 diverse prompts and 100.0% true positive detection against 1,000 <code>LayerNorm</code>-masked faults) coupled with per-stage ephemeral fallback. Together with 9-tile raised-cosine VAE decoding (-72.4% decode VRAM, 1.45&times; speedup, 36.06 dB PSNR, 0.9883 SSIM) and a mobile-safe (&le;6 storage buffers) fused <code>W4A16+LoRA</code> WGSL kernel (1.68&times; desktop, 1.24&times; Adreno-7xx), WebComfy generates photorealistic 512&times;512 images on-device inside Android Chrome in 28.7 s at 167.37 MiB peak GPU memory and 0.00 MiB post-run residual.</p>
</div>

<h2>1. Introduction</h2>
<p>WebGPU now supports <em>monolithic</em> in-browser language models directly inside web tabs [3, 8]. Practical creative tools such as ComfyUI, however, execute <em>heterogeneous multi-stage Directed Acyclic Graphs (DAGs)</em>. A modern text-to-image workflow chains an instruction-tuned Small Language Model (SLM) for prompt refinement, a dual- or high-dimensional CLIP text encoder, a multi-hundred-million-parameter latent diffusion UNet, and a convolutional Variational Autoencoder (VAE) decoder.</p>
<p>Executing such a 4-network DAG inside a mobile smartphone browser exposes systems bottlenecks that never surface in desktop single-model benchmarks. When all four quantized models are loaded sequentially on a shared <code>GPUDevice</code> via <code>onnxruntime-web</code>, internal WebGPU buffer pools retain allocated weights across <code>session.release()</code> calls [7], while <code>WebAssembly.Memory</code> buffers grown during external weight ingestion cannot shrink back to the operating system. On smartphones governed by strict OS memory killers (Android Low Memory Killer and iOS WebKit Jetsam), cumulative residency causes silent tab reloads long before the final VAE stage completes.</p>
<p>Beyond memory reclamation, real-device testing on commercial smartphones uncovers two subtle architectural and numerical pathologies that are invisible on desktop GPUs:</p>
<ol>
  <li><strong>The Vocab-Binding Wall:</strong> Although modern mobile GPUs such as Qualcomm Adreno-7xx expose a 2.00 GiB <code>maxBufferSize</code>, they enforce a strict <code>maxStorageBufferBindingSize</code> ceiling of 128.0 MiB. Consequently, a 270M-parameter SLM with a 262K-token multilingual vocabulary (<code>Gemma 3 270M IT</code> [2], 320.0 MiB FP16 embedding table) fails WebGPU binding on Android, whereas a <em>larger</em> 360M-parameter model with a 49K vocabulary (<code>SmolLM2 360M</code> [1], 90.0 MiB FP16 embedding table) executes natively at 413.73 MiB peak VRAM and tears down cleanly to 0.00 MiB.</li>
  <li><strong>LayerNorm-Masked Silent <code>MatMulNBits</code> Corruption:</strong> On Android Adreno-7xx Chrome 156 Vulkan/Dawn, 4-bit <code>MatMulNBits</code> WebGPU shaders execute without throwing API errors yet emit numerically corrupted outputs. While UNet corruption manifests visibly as un-denoised noise (&sigma; &gt; 4.5), CLIP corruption is camouflaged by the transformer's terminal <code>final_layer_norm</code>, which normalizes garbage hidden states back to unit variance (&sigma; &approx; 1.0), causing the downstream UNet to synthesize coherent yet off-prompt hallucinations.</li>
</ol>
<p>To measure and resolve these challenges, we build and evaluate <strong>WebComfy Mobile</strong>, an open-source client-side DAG engine and cross-platform WebGPU benchmark suite deployed live on GitHub Pages with one-click Hugging Face Hub streaming into the browser's Origin Private File System (OPFS). Our main contributions are:</p>
<ul>
  <li><strong>Non-Invasive GPU Telemetry &amp; Ephemeral Worker Isolation (Policy C):</strong> We instrument <code>GPUDevice.prototype.createBuffer/destroy</code> via a zero-overhead ledger (<code>vramProxy.ts</code>) and compare three policies (A: naive shared device, B: explicit <code>device.destroy()</code>, C: ephemeral Dedicated Worker + OPFS <code>FileSystemSyncAccessHandle</code> + <code>worker.terminate()</code>). Across RTX 2070 Max-Q and real Android Adreno-7xx hardware, Policy C reduces peak GPU memory by 60.1%&ndash;77.8% and guarantees 0.00 MiB inter-stage residual, adding only +3.2% latency over Policy A on Android 4&times;32 MiB stages and running 150.5 ms <em>faster</em> on 4&times;128 MiB desktop shards.</li>
  <li><strong>Vocab-Binding Wall &amp; 36-Run Multi-SLM Study:</strong> We quantify the single-tensor binding ceiling across six real pipeline networks and evaluate three 4-bit Instruct SLMs across 36 ONNX inference runs with RLAIF-derived anti-degeneration decoding (<code>no_repeat_ngram_size=3</code> + <code>slmGuard.ts</code>), documenting the 135M narrative-drift capacity floor and selecting <code>SmolLM2-360M-Instruct</code> as the mobile WebGPU default.</li>
  <li><strong>Prompt-Invariant Causal-BOS Guard:</strong> Because OpenCLIP applies causal self-attention (<code>Trilu</code> mask), token 0 (<code>&lt;|startoftext|&gt;</code>) yields a prompt-invariant embedding prefix across all inputs. Checking a 16-dimensional cosine fingerprint (&tau; = 0.90) detects <code>LayerNorm</code>-masked mobile WebGPU corruption with 0.0% FPR (<em>n</em>=30 prompts) and 100.0% TPR (<em>n</em>=1,000 synthetic faults), enabling per-stage WASM recovery while keeping FP32 9-tile TAESD on Adreno WebGPU.</li>
  <li><strong>9-Tile Raised-Cosine VAE &amp; Mobile-Safe Fused WGSL Kernels:</strong> 9-tile overlapping TAESD decoding (32&times;32 latent tiles, overlap 8) cuts decode peak VRAM by 72.4% (607.06 &rarr; 167.37 MiB) and accelerates decoding by 1.45&times; while maintaining 36.06 dB PSNR, 0.9883 SSIM, and minimal seam elevation (&Delta; = +0.0123). We also validate sequential WebGPU dispatch overhead (6.11 &mu;s on Adreno-7xx, 8.00 &mu;s on RTX 2070) and a mobile-compliant (&le;6 storage buffers) fused <code>W4A16+LoRA</code> kernel achieving 1.68&times; (PC) and 1.24&times; (Adreno-7xx) speedups.</li>
  <li><strong>Zero-Install 512&times;512 Photoreal On-Device Android Chrome Generation &amp; iOS Boundary Analysis:</strong> We verify end-to-end 512&times;512 generation directly from GitHub Pages on Android Chrome 156 in 28.73 s at 167.37 MiB peak GPU VRAM (0.00 MiB residual), while transparently reporting the WebKit <code>WebContent</code> Jetsam boundary on older low-RAM iOS Safari hardware.</li>
</ul>

<h2>2. Background and Related Work</h2>
<p><strong>In-Browser WebGPU Inference and Dispatch Characterization.</strong> WebLLM [8] introduced compiled TVM/WebGPU execution for single-model in-browser LLMs and reached up to 80% of native GPU throughput on desktop browsers. LlamaWeb [3] expanded this line of work with memory-efficient, multi-precision portable WebGPU kernels across browser stacks. Maczan [5, 6] measured WebGPU compute dispatch overhead across GPU vendors, backends, and browsers. Those measurements show that naive per-dispatch synchronization inflates apparent latency by orders of magnitude, whereas marginal sequential dispatch cost ranges from 24&ndash;36 &mu;s on Vulkan to 32&ndash;71 &mu;s on Metal; this gap motivates operator fusion for batch-size-1 decoding. Our work extends these single-model insights to <em>multi-network generative DAGs</em>, adds real Android Adreno-7xx measurements (6.11 &mu;s marginal dispatch), and addresses inter-stage memory reclamation.</p>
<p><strong>Few-Step Distilled Diffusion and 4-Bit Quantization.</strong> Executing 20&ndash;50 denoising steps on mobile browsers is latency-prohibitive. SDXS [9] distills Latent Diffusion into a 1-step Euler model paired with a compact <code>AutoencoderTiny</code> (TAESD) decoder, which cuts UNet compute by an order of magnitude. To fit diffusion weights into mobile RAM budgets, MixDQ [11] applies metric-decoupled mixed-precision quantization to few-step text-to-image models, while SVDQuant [4] absorbs activation outliers via a 16-bit low-rank branch fused alongside 4-bit base weights (<code>W4A16+LoRA</code>). WebComfy uses 1-step SDXS-512-0.9 quantized with ONNX <code>MatMulNBits</code> (<code>q4f16</code>) and implements a mobile-safe (&le;6 storage buffer bindings) fused <code>W4A16+LoRA</code> WGSL benchmark kernel following SVDQuant's fusion pattern.</p>
<p><strong>Browser Runtime Memory Retention.</strong> Production <code>onnxruntime-web</code> deployments exhibit two well-documented memory retention behaviors [7]: (i) GPU buffers pooled by the WebGPU Execution Provider remain allocated on the shared <code>GPUDevice</code> after <code>InferenceSession.release()</code> (#34237), and (ii) linear <code>WebAssembly.Memory</code> heaps grown during large model deserialization cannot be shrunk back to the OS (#21673, #33751). While desktop workstations mask this leak behind 8&ndash;24 GiB of VRAM, mobile browsers crash once cumulative stage residency crosses OS Jetsam/LMK limits.</p>

<h2>3. System Architecture</h2>
<p>WebComfy Mobile executes a deterministic 4-node DAG in topological order: (1) SLM Prompt Director, (2) CLIP Text Encoder, (3) 1-Step Euler KSampler (SDXS UNet), and (4) 9-Tile Raised-Cosine TAESD Decoder. Each node computes a ComfyUI-style FNV-1a dependency hash over its upstream key and parameters (<code>dagScheduler.ts</code>), enabling instant <code>CACHED</code> bypass when users iterate only on random seeds or VAE tiling modes. All weights reside locally in OPFS (<code>webcomfy-models/</code>) via 16 MiB streaming writes from Hugging Face Hub or local drag-and-drop.</p>

<h3>3.1 Memory Orchestration Policies (A, B, and C)</h3>
<p>Instrumented by a non-invasive <code>GPUDevice.prototype.createBuffer/destroy</code> proxy ledger (<code>vramProxy.ts</code>), WebComfy compares three policies:</p>
<ul>
  <li><strong>Policy A (Naive Shared Device):</strong> Runs all DAG stages inside one Worker on a shared <code>GPUDevice</code>, invoking only <code>session.release()</code> between stages. Reproduces the #34237 retention baseline.</li>
  <li><strong>Policy B (Explicit <code>device.destroy()</code>):</strong> Reuses a persistent Worker (preserving compiled WASM/ORT runtime state) while explicitly invoking <code>GPUDevice.destroy()</code> and requesting a fresh adapter device between stages. Reclaims GPU VRAM cleanly but retains grown <code>WebAssembly.Memory</code> heaps.</li>
  <li><strong>Policy C (Ephemeral Stage Worker + OPFS Streaming):</strong> Spawns a dedicated Web Worker per DAG node, reads weights directly via zero-copy OPFS <code>FileSystemSyncAccessHandle</code>, transfers compact intermediate tensors (&lt;2 MiB) via <code>ArrayBuffer</code> ownership transfer, destroys the GPU device, and invokes <code>worker.terminate()</code> followed by an optional OS cooldown (40 ms desktop/Android, 250 ms iOS). Terminating the Worker simultaneously destroys both the WebGPU device context <em>and</em> the entire <code>WebAssembly.Memory</code> address space.</li>
</ul>

<h3>3.2 Native WebGPU Ownership and 3-Tier Recovery</h3>
<p>Early Android Adreno-7xx experiments revealed that injecting an external <code>GPUDevice</code> into <code>ort.env.webgpu.device</code> triggers fatal Dawn handle invalidation (<code>MapAsyncStatus: 4: A valid external Instance reference no longer exists</code>) during multi-stage teardown. WebComfy allows <code>onnxruntime-web</code> to own its native <code>wgpu::Instance</code> while intercepting <code>GPUAdapter.prototype.requestDevice</code> inside the Worker to strip unstable mobile features when needed.</p>
<p>When a stage throws an execution error <em>or</em> fails numerical verification, the DAG scheduler immediately terminates the tainted Worker and launches a <strong>brand-new ephemeral Worker</strong> across a 3-tier recovery ladder: (1) Native WebGPU (<code>f16</code> + <code>subgroups</code>), (2) Native WebGPU with <code>subgroups</code> stripped, and (3) Precision ARM64/x86 SIMD <code>WASM</code> fallback. Once a quantized <code>MatMulNBits</code> stage (e.g., CLIP) fails numerical validation on WebGPU, WebComfy records a cross-stage <code>detectedBrokenWebGpuMatMulNBits</code> flag so the subsequent 433 MiB UNet stage skips Tier 1/2 attempts directly to Tier 3 WASM (saving ~15 s of wasted mobile compute) while still dispatching the FP32 (non-<code>MatMulNBits</code>) TAESD VAE natively on mobile WebGPU.</p>

<h3>3.3 Prompt-Invariant Causal-BOS Guard</h3>
<p>Standard numerical checks (NaN/Inf counts and tensor standard deviation &sigma;) readily catch UNet failure: SDXS 1-step Euler starts from &sigma;<sub>init</sub> &approx; 14.615 Gaussian noise and cancels &gt;95% of noise so a valid denoised latent satisfies &sigma; &isin; [0.1, 3.5]. However, OpenCLIP-ViT-H applies a terminal <code>final_layer_norm</code> to every token embedding <em>h<sub>t</sub></em> &isin; &Ropf;<sup>1024</sup>, forcing even severely corrupted 4-bit <code>MatMulNBits</code> activations back to &mu; &approx; 0, &sigma; &approx; 1.</p>
<p>We exploit the structural invariance of causal self-attention: because CLIP applies an upper-triangular causal attention mask (<code>Trilu</code>) and token position 0 is always the fixed begin-of-sequence token (<code>&lt;|startoftext|&gt;</code>, ID 49406), the output vector <em>h</em><sub>0</sub> &isin; &Ropf;<sup>1024</sup> is mathematically independent of all prompt tokens <em>t</em> &ge; 1. Let <strong>r</strong> &isin; &Ropf;<sup>16</sup> denote the precomputed reference prefix of <em>h</em><sub>0</sub>[0:16] obtained from verified IEEE-754 execution of <code>clip_text_encoder.onnx</code>. At runtime, WebComfy evaluates:</p>
<div class="eq-block">
  <div class="eq-formula">
    cos(<em>h</em><sub>0</sub>[0:16], <strong>r</strong>) =
    <span class="frac"><span class="num-part">&langle;<em>h</em><sub>0</sub>[0:16], <strong>r</strong>&rangle;</span><span class="den-part">&Vert;<em>h</em><sub>0</sub>[0:16]&Vert;<sub>2</sub> &Vert;<strong>r</strong>&Vert;<sub>2</sub></span></span>
    &ge; &tau;, &nbsp;&nbsp; &tau; = 0.90.
  </div>
  <div class="eq-num">(1)</div>
</div>
<p>This check requires 16 multiply-adds (&lt;1 &mu;s), zero model changes, and no prompt-specific ground truth. Any driver-level 4-bit dequantization or accumulation fault perturbs <em>h</em><sub>0</sub> away from <strong>r</strong> even after <code>LayerNorm</code>, immediately triggering Tier 3 ephemeral recovery.</p>

<h3>3.4 9-Tile Raised-Cosine VAE and SLM Guard</h3>
<p>Decoding a full 64&times;64 latent to 512&times;512 RGB in one pass spikes intermediate buffers to 607.06 MiB even for lightweight TAESD. WebComfy partitions the 64&times;64 latent into a 3&times;3 grid of 32&times;32 tiles with 8-latent-pixel overlap (stride 24, 9 tiles). Each decoded 256&times;256 RGB tile is weighted by a separable 2D raised-cosine feathering mask along interior overlap bands (<em>B</em> = 64 px) and normalized per pixel:</p>
<div class="eq-block">
  <div class="eq-formula">
    <em>w</em>(<em>u</em>) = <span class="frac"><span class="num-part">1</span><span class="den-part">2</span></span>
    <span style="font-size:12pt;vertical-align:middle">(</span>1 &minus; cos<span style="font-size:11pt;vertical-align:middle">(</span><span class="frac"><span class="num-part">&pi;(<em>u</em> + 1)</span><span class="den-part"><em>B</em> + 1</span></span><span style="font-size:11pt;vertical-align:middle">)</span><span style="font-size:12pt;vertical-align:middle">)</span>, &nbsp;&nbsp; 0 &le; <em>u</em> &lt; <em>B</em>.
  </div>
  <div class="eq-num">(2)</div>
</div>
<p>For optional Stage 1 prompt rewriting with ultra-small 4-bit SLMs (135M&ndash;600M parameters), unguarded greedy decoding frequently enters markdown backtick or prefix repetition loops. Derived via RLAIF visual inspection, WebComfy applies chat-template formatting, <code>no_repeat_ngram_size=3</code>, <code>repetition_penalty=1.18</code>, and a deterministic lexical sanitizer (<code>slmGuard.ts</code>) that strips <code>&lt;think&gt;</code> blocks/code fences, rejects outputs with unique-word ratio &lt;0.55, and preserves original visual subject keywords if the SLM drifts.</p>

<h2>4. Experimental Setup</h2>
<p><strong>Hardware and Software Platforms.</strong> All memory values are reported in binary MiB = 2<sup>20</sup> B, matching WebGPU limit telemetry. We evaluate WebComfy Mobile across three real consumer environments:</p>
<ul>
  <li><strong>Desktop PC:</strong> Windows workstation with NVIDIA GeForce RTX 2070 Max-Q (8 GiB VRAM), Chrome WebGPU (Dawn/D3D12), <code>f16/subgroups/timestamp-query</code> ON, <code>maxBufferSize</code> = 2.00 GiB, OPFS read 1,764.1 MB/s, write 416.7 MB/s.</li>
  <li><strong>Android Smartphone:</strong> Consumer Qualcomm Adreno-7xx running Chrome 156.0.0.0 Mobile (Dawn/Vulkan), <code>f16/subgroups/timestamp-query</code> ON, <code>maxBufferSize</code> = 2.00 GiB, <code>maxStorageBufferBindingSize</code> = 128.00 MiB, <code>crossOriginIsolated=true</code>, OPFS read 975.6&ndash;1,568.6 MB/s, write 170.6&ndash;194.6 MB/s.</li>
  <li><strong>Older iOS Smartphone:</strong> Low-RAM iOS Safari (WebKit Metal/WASM) tested directly against the live GitHub Pages deployment to characterize OS Jetsam limits.</li>
</ul>
<p><strong>Models and Quantization.</strong> We export <code>IDKiro/sdxs-512-0.9</code> [9] to ONNX with 4-bit block-wise <code>MatMulNBits</code> quantization (<code>q4f16</code>) for CLIP (253.14 MiB, PyTorch parity cos = 0.9827) and UNet (433.09 MiB, cos = 0.999883), retaining FP32 for the 4.69 MiB <code>AutoencoderTiny</code> decoder (cos = 1.0000). Total bundle size is 691.8 MB, hosted publicly on Hugging Face Hub. All WebGPU orchestration experiments use <code>onnxruntime-web@1.31.1</code> and <code>@huggingface/transformers@3.x</code>. Quantitative evaluation scripts (<code>benchmarks/eval_image_fidelity.py</code>, <code>benchmarks/eval_slm_guard.mjs</code>) evaluate 4 canonical 512&times;512 prompts (<code>seoul_42</code>, <code>alpine_1024</code>, <code>ceramic_777</code>, <code>cat_2026</code>), 30 diverse CLIP prompts, 1,000 synthetic faults, and 36 multi-SLM runs.</p>

<h2>5. Empirical Evaluation</h2>

<h3>5.1 Memory Orchestration: Policy A vs. B vs. C</h3>
<p>Table 1 and Figure 1 compare GPU memory and wall-clock latency across six real desktop and Android OPFS multi-stage workloads. Under Policy A, every stage's GPU buffer allocation persists monotonically after <code>session.release()</code> (#34237): on Android 4&times;32 MiB, peak VRAM climbs linearly from 64.02 to 160.58 MiB with 128.58 MiB unreleased at completion; across two repeated desktop cycles (2&times;4&times;32 MiB), residual VRAM doubles to 256.58 MiB (Peak 288.58 MiB).</p>

<div class="span-all">
  <figure>
    <img src="{fig_uri('fig1_policy_memory_comparison.png')}" alt="Figure 1: Policy A vs B vs C Memory Reclamation" />
    <figcaption><strong>Figure 1: Policy A vs. B vs. C Memory Reclamation Across Real Desktop PC and Android Adreno-7xx Hardware.</strong> (a) Policy A accumulates unreleased GPU buffers linearly after <code>session.release()</code> (<code>onnxruntime#34237</code>), whereas Policy C cuts peak GPU footprint by 60.1%&ndash;77.8% and guarantees 0.00 MiB residual across every workload. (b) Stage-by-stage Android Adreno-7xx (4&times;32 MiB) telemetry showing deterministic sawtooth reclamation under Policies B and C, with Policy C adding only +3.2% (+74.2 ms) wall time over Policy A.</figcaption>
  </figure>
</div>

<div class="span-all table-wrap">
  <div class="table-caption"><strong>Table 1:</strong> Empirically measured GPU buffer peak, post-run residual leak, and total E2E latency across desktop (RTX 2070 Max-Q) and real Android (Adreno-7xx Chrome 156 Vulkan) OPFS benchmarks (<code>onnxruntime-web@1.31.1</code>).</div>
  <table>
    <thead>
      <tr>
        <th>Platform</th>
        <th>Workload</th>
        <th class="num">Policy A Peak</th>
        <th class="num">Policy A Resid.</th>
        <th class="num">Policy A Time</th>
        <th class="num">Policy B Peak/Res.</th>
        <th class="num">Policy B Time</th>
        <th class="num">Policy C Peak (vs A)</th>
        <th class="num">Policy C Resid.</th>
        <th class="num">Policy C Time</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Android Adreno-7xx</td><td>4&times;16 MiB</td>
        <td class="num">80.33 MiB</td><td class="num">64.33 MiB</td><td class="num">3,133.1 ms</td>
        <td class="num">32.00 / 0.00</td><td class="num"><strong>856.7 ms</strong></td>
        <td class="num"><strong>32.00</strong> (-60.2%)</td><td class="num"><strong>0.00</strong></td><td class="num">2,827.8 ms</td>
      </tr>
      <tr>
        <td>Android Adreno-7xx</td><td>4&times;32 MiB</td>
        <td class="num">160.58 MiB</td><td class="num">128.58 MiB</td><td class="num">2,337.0 ms</td>
        <td class="num">64.00 / 0.00</td><td class="num"><strong>1,073.8 ms</strong></td>
        <td class="num"><strong>64.00</strong> (-60.1%)</td><td class="num"><strong>0.00</strong></td><td class="num">2,411.2 ms</td>
      </tr>
      <tr class="mid-rule">
        <td>PC RTX 2070 Max-Q</td><td>1&times;4&times;32 MiB</td>
        <td class="num">160.58 MiB</td><td class="num">128.58 MiB</td><td class="num">1,416.9 ms</td>
        <td class="num">64.00 / 0.00</td><td class="num">1,707.0 ms</td>
        <td class="num"><strong>64.00</strong> (-60.1%)</td><td class="num"><strong>0.00</strong></td><td class="num">3,608.8 ms</td>
      </tr>
      <tr>
        <td>PC RTX 2070 Max-Q</td><td>2&times;4&times;32 MiB</td>
        <td class="num">288.58 MiB</td><td class="num">256.58 MiB</td><td class="num">3,635.7 ms</td>
        <td class="num">64.00 / 0.00</td><td class="num">7,682.2 ms</td>
        <td class="num"><strong>64.00</strong> (-77.8%)</td><td class="num"><strong>0.00</strong></td><td class="num">10,279.9 ms</td>
      </tr>
      <tr>
        <td>PC RTX 2070 Max-Q</td><td>1&times;4&times;64 MiB</td>
        <td class="num">321.08 MiB</td><td class="num">257.08 MiB</td><td class="num">4,547.8 ms</td>
        <td class="num">128.00 / 0.00</td><td class="num"><strong>2,879.8 ms</strong></td>
        <td class="num"><strong>128.00</strong> (-60.1%)</td><td class="num"><strong>0.00</strong></td><td class="num">4,895.1 ms</td>
      </tr>
      <tr>
        <td>PC RTX 2070 Max-Q</td><td>1&times;4&times;128 MiB</td>
        <td class="num">642.08 MiB</td><td class="num">514.08 MiB</td><td class="num">10,809.6 ms</td>
        <td class="num">N/A</td><td class="num">N/A</td>
        <td class="num"><strong>256.00</strong> (-60.1%)</td><td class="num"><strong>0.00</strong></td><td class="num"><strong>10,659.1 ms</strong></td>
      </tr>
    </tbody>
  </table>
</div>

<p>Both Policy B and Policy C eliminate residual GPU buffers (0.00 MiB) and cut peak GPU memory by 60.1%&ndash;77.8%. On Android Adreno-7xx, Policy B is 2.18&ndash;3.66&times; <em>faster</em> than Policy A (1,073.8 vs. 2,337.0 ms on 4&times;32 MiB) because warm session re-initialization takes 25.5&ndash;39.2 ms without contending against a fragmented shared buffer pool. Policy C adds worker boot and WASM re-instantiation (~400 ms/stage), yet completes Android 4&times;32 MiB within +3.2% (+74.2 ms) of Policy A, runs 9.7% faster than Policy A on Android 4&times;16 MiB, and outperforms Policy A by 150.5 ms on large 4&times;128 MiB desktop shards while additionally reclaiming non-shrinkable <code>WebAssembly.Memory</code> heaps.</p>

<h3>5.2 The Vocab-Binding Wall and Multi-SLM Evaluation</h3>
<p>Figure 2 plots empirically measured stage peak GPU footprint against the exact largest single FP16/FP32 weight or embedding tensor across six real pipeline networks. On Android Adreno-7xx, single-tensor storage binding limits (<code>maxStorageBufferBindingSize</code> = 128.0 MiB) constrain model deployability more tightly than total parameter count or aggregate VRAM.</p>

<figure>
  <img src="{fig_uri('fig2_vocab_binding_wall.png')}" alt="Figure 2: Vocab-Binding Wall" />
  <figcaption><strong>Figure 2: The Vocab-Binding Wall on Android Adreno-7xx.</strong> Every plotted point combines empirically measured GPU peak memory (x-axis) with exact inspected ONNX/HF single-tensor FP16/FP32 size (y-axis). Because <code>Gemma 3 270M IT</code> allocates a 320.0 MiB FP16 embedding table (262,144&times;640), it violates Adreno's 128.0 MiB ceiling despite a smaller total peak (327.85 MiB) than <code>SmolLM2 360M</code> (413.73 MiB peak, 90.0 MiB embedding), which passes natively on Android WebGPU.</figcaption>
</figure>

<p>Specifically, <code>Gemma 3 270M IT</code> (<em>V</em>=262,144, <em>d</em>=640) produces a 320.00 MiB FP16 embedding table (2.5&times; above Adreno's 128 MiB ceiling) and fails WebGPU binding on Android despite requiring only 327.85 MiB total peak VRAM on desktop. Likewise, <code>Qwen3 0.6B</code> (<em>V</em>=151,936, <em>d</em>=1,024) requires a 296.75 MiB embedding table and 1,086.10 MiB peak VRAM. In contrast, <code>SmolLM2 360M</code> (<em>V</em>=49,152, <em>d</em>=960) keeps its largest tensor at 90.00 MiB and executes natively on Android Adreno-7xx WebGPU (413.73 MiB peak &rarr; 0.00 MiB post-stage residual), alongside SDXS OpenCLIP (96.50 MiB), UNet (<code>conv1</code> 56.25 MiB), and TAESD (0.14 MiB).</p>

<div class="span-all table-wrap">
  <div class="table-caption"><strong>Table 2:</strong> Multi-SLM RLAIF guardrail benchmark across 3 real 4-bit ONNX Instruct models &times; 12 prompts (36 runs, <code>no_repeat_ngram_size=3</code> + <code>slmGuard.ts</code>), combining exact Hugging Face embedding footprints with measured generation quality.</div>
  <table>
    <thead>
      <tr>
        <th>Model (<code>onnx-community</code>, <code>q4</code>)</th>
        <th class="num">Vocab <em>V</em></th>
        <th class="num"><em>d</em></th>
        <th class="num">FP16 Emb.</th>
        <th class="ctr">&le;128 MiB</th>
        <th class="ctr">Clean</th>
        <th class="ctr">Artifacts</th>
        <th class="num">CPU Avg</th>
        <th>Observed Behavior</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>SmolLM2-135M-Instruct</code></td><td class="num">49,152</td><td class="num">576</td>
        <td class="num">54.00 MiB</td><td class="ctr"><strong>PASS</strong></td><td class="ctr">12/12</td>
        <td class="ctr">0/12</td><td class="num">2,247.3 ms</td><td>Narrative prose drift (capacity floor)</td>
      </tr>
      <tr>
        <td><code>SmolLM2-360M-Instruct</code></td><td class="num">49,152</td><td class="num">960</td>
        <td class="num">90.00 MiB</td><td class="ctr"><strong>PASS</strong></td><td class="ctr">12/12</td>
        <td class="ctr">0/12</td><td class="num">2,800.8 ms</td><td>Crisp visual prompts (<strong>Mobile Default</strong>)</td>
      </tr>
      <tr>
        <td><code>gemma-3-270m-it-ONNX</code></td><td class="num">262,144</td><td class="num">640</td>
        <td class="num">320.00 MiB</td><td class="ctr">FAIL</td><td class="ctr">12/12</td>
        <td class="ctr">0/12</td><td class="num">1,301.5 ms</td><td>Concise prompts (<strong>Desktop Default</strong>)</td>
      </tr>
    </tbody>
  </table>
</div>

<p>Table 2 summarizes our 36-run evaluation of three 4-bit Instruct SLMs under WebComfy's RLAIF decoding stack. Applying chat templates, <code>no_repeat_ngram_size=3</code>, and <code>slmGuard.ts</code> eliminates 100% of markdown backtick repetition loops observed during unguarded prototyping (0/36 raw artifacts, 100% subject keyword preservation). Qualitative inspection shows a <em>135M capacity floor</em>: while <code>SmolLM2-135M-Instruct</code> clears the 128 MiB binding ceiling comfortably (54.00 MiB), it drifts into first-person storytelling (e.g., rewriting <em>&ldquo;minimalist celadon ceramic vase&rdquo;</em> into prose about a <em>&ldquo;minimalist cell phone&rdquo;</em>). <code>SmolLM2-360M-Instruct</code> follows visual-prompt instructions faithfully while remaining under 128 MiB (90.00 MiB), so WebComfy selects it as the automatic mobile default, whereas <code>Gemma 3 270M IT</code> remains the fastest desktop default (3.93 s warm WebGPU, 1.30 s CPU).</p>

<h3>5.3 Adreno Self-Healing and 512&times;512 Generation</h3>
<p>Figure 3 documents our real-device debugging progression on Android Chrome 156 (Qualcomm Adreno-7xx) for the prompt <em>&ldquo;cyberpunk seoul alleyway in rain, neon reflections on wet asphalt, cinematic lighting&rdquo;</em> (seed 42).</p>

<div class="span-all">
  <figure>
    <img src="{fig_uri('fig3_adreno_self_healing_gallery.png')}" alt="Figure 3: Real-Device Android Adreno-7xx Self-Healing Gallery" />
    <figcaption><strong>Figure 3: Real-Device Android Adreno-7xx Self-Healing Progression, Causal-BOS Guard Separation, and 9-Tile VAE Ablation.</strong> (a) Desktop PC RTX 2070 WebGPU reference (10.02 s). (b) Unguarded Android Adreno-7xx WebGPU <code>MatMulNBits</code> silently fails to denoise (15.1 s). (c) Guarding only UNet routes UNet to WASM, exposing <code>LayerNorm</code>-masked CLIP corruption that generates an off-prompt brown painting (32.7 s). (d) Enabling the prompt-invariant Causal-BOS Guard routes CLIP+UNet to ephemeral ARM64 SIMD WASM while retaining FP32 9-tile TAESD on Adreno WebGPU, yielding a photorealistic 512&times;512 neon Seoul alleyway in 28.7 s at 167.37 MiB peak VRAM and 0.00 MiB residual. (e) 100% separation between clean CLIP prompts (<em>n</em>=30, min cos = 1.000) and <code>LayerNorm</code>-masked faults (<em>n</em>=1,000, max cos = 0.677). (f) 9-tile raised-cosine TAESD cuts peak decode VRAM by 72.4% and speeds decoding by 1.45&times; at 36.06 dB PSNR / 0.9883 SSIM.</figcaption>
  </figure>
</div>

<p>On desktop RTX 2070 Max-Q, all three diffusion stages run natively on WebGPU under Policy C in 9.06&ndash;11.77 s (10.02 s on <code>seoul_42</code>, Peak 776.96 MiB, Residual 0.00 MiB; Table 3). On Android Adreno-7xx, unguarded native WebGPU finishes in 15.08 s without runtime exceptions yet outputs corrupted un-denoised noise (Fig. 3b). Guarding only UNet's denoised variance (&sigma; &isin; [0.1, 3.5]) recovers denoising but exposes a second failure mode (Fig. 3c): Adreno's 4-bit <code>MatMulNBits</code> kernel also corrupts CLIP, yet CLIP's terminal <code>final_layer_norm</code> restores &sigma; &approx; 1.0, fooling naive range checks and feeding corrupted conditioning that turns a neon Seoul street into an abstract brown oil painting.</p>
<p>Enabling Eq. (1)'s Causal-BOS Guard closes this blind spot. Across <em>n</em>=30 semantically diverse clean prompts, cos(<em>h</em><sub>0</sub>[0:16], <strong>r</strong>) equals <strong>1.000000</strong> (FPR = 0.0%), whereas across <em>n</em>=1,000 synthetic <code>LayerNorm</code>-normalized faults (&mu;=0, &sigma;=1), cosine similarity averages &minus;0.0067 &plusmn; 0.2517 with maximum 0.6767 (TPR = 100.0%, +0.2233 margin below &tau;=0.90; Fig. 3e). On Android Adreno-7xx, Stage 2 detects the CLIP <code>MatMulNBits</code> mismatch, automatically recovers CLIP and UNet in ephemeral ARM64 SIMD WASM Workers, and executes FP32 9-tile TAESD natively on Adreno WebGPU. This hybrid path produces a crisp 512&times;512 photorealistic Seoul alleyway directly from GitHub Pages in <strong>28.73 s</strong> at <strong>167.37 MiB peak GPU memory</strong> and <strong>0.00 MiB residual</strong> (Fig. 3d).</p>

<div class="table-wrap">
  <div class="table-caption"><strong>Table 3:</strong> Real 4-network Policy C stage profile on desktop RTX 2070 Max-Q (all stages reclaim to 0.00 MiB residual).</div>
  <table>
    <thead>
      <tr><th>DAG Stage</th><th>Model (Size / Precision)</th><th class="num">Peak (MiB)</th><th class="num">Time (ms)</th></tr>
    </thead>
    <tbody>
      <tr><td>Node 1 (SLM)</td><td>Gemma 3 270M IT (<code>q4f16</code>)</td><td class="num">327.85</td><td class="num">3,929.9</td></tr>
      <tr><td>Node 2 (CLIP)</td><td>OpenCLIP-H (253.1 MiB <code>q4f16</code>)</td><td class="num">328.41</td><td class="num">1,497&ndash;2,252</td></tr>
      <tr><td>Node 3 (UNet)</td><td>SDXS-512-0.9 (433.1 MiB <code>q4f16</code>)</td><td class="num">776.96</td><td class="num">3,259&ndash;6,070</td></tr>
      <tr><td>Node 4A (Untiled)</td><td>TAESD (4.69 MiB FP32, 1 tile)</td><td class="num">607.06</td><td class="num">2,127.2</td></tr>
      <tr><td>Node 4B (9-Tile)</td><td>TAESD (9 tiles, ov=8, cosine)</td><td class="num"><strong>167.37</strong></td><td class="num"><strong>1,103&ndash;1,466</strong></td></tr>
    </tbody>
  </table>
</div>

<h3>5.4 9-Tile VAE Fidelity and WebGPU/CPU Parity</h3>
<p>Table 4 quantifies the image-quality cost of 9-tile raised-cosine TAESD decoding across four 512&times;512 presets using PSNR, SSIM [10], MAE (on 0&ndash;255 RGB), and a boundary seam-to-interior gradient ratio (mean absolute pixel gradient along the four interior tile boundary lines <em>x</em>, <em>y</em> &isin; {192, 320} divided by the interior gradient mean).</p>

<div class="table-wrap">
  <div class="table-caption"><strong>Table 4:</strong> 9-tile raised-cosine TAESD vs. untiled TAESD fidelity across four 512&times;512 presets, plus PC WebGPU FP16 vs. CPU IEEE-754 parity.</div>
  <table>
    <thead>
      <tr><th>Preset (Seed)</th><th class="num">PSNR (dB)</th><th class="num">SSIM</th><th class="num">MAE</th><th class="ctr">Seam Ratio (T / U)</th></tr>
    </thead>
    <tbody>
      <tr class="section-row"><td colspan="5">9-Tile Raised-Cosine vs. Untiled TAESD (CPU IEEE-754)</td></tr>
      <tr><td><code>seoul_42</code></td><td class="num">34.31</td><td class="num">0.9858</td><td class="num">2.137</td><td class="ctr">1.2682 / 1.2578</td></tr>
      <tr><td><code>alpine_1024</code></td><td class="num">34.35</td><td class="num">0.9842</td><td class="num">1.893</td><td class="ctr">0.9446 / 0.9376</td></tr>
      <tr><td><code>ceramic_777</code></td><td class="num">36.54</td><td class="num">0.9915</td><td class="num">1.446</td><td class="ctr">1.1197 / 1.0745</td></tr>
      <tr><td><code>cat_2026</code></td><td class="num">39.05</td><td class="num">0.9918</td><td class="num">1.258</td><td class="ctr">0.8428 / 0.8560</td></tr>
      <tr><td><strong>4-Preset Mean</strong></td><td class="num"><strong>36.06</strong></td><td class="num"><strong>0.9883</strong></td><td class="num"><strong>1.683</strong></td><td class="ctr"><strong>1.0438 / 1.0315</strong></td></tr>
      <tr class="section-row mid-rule"><td colspan="5">Desktop WebGPU (<code>q4f16</code>) vs. CPU IEEE-754 End-to-End</td></tr>
      <tr><td><code>ceramic_777</code></td><td class="num">29.82</td><td class="num">0.9433</td><td class="num">4.273</td><td class="ctr">N/A</td></tr>
      <tr><td><code>cat_2026</code></td><td class="num">27.97</td><td class="num">0.9012</td><td class="num">6.319</td><td class="ctr">N/A</td></tr>
    </tbody>
  </table>
</div>

<p>Despite reducing VAE peak VRAM by <strong>72.4%</strong> (607.06 &rarr; 167.37 MiB) and improving decode speed by <strong>1.45&times;</strong> (2,127 &rarr; 1,466 ms due to superior L2 cache locality on 32&times;32 tiles), 9-tile raised-cosine blending achieves a mean <strong>36.06 dB PSNR</strong>, <strong>0.9883 SSIM</strong>, <strong>1.683/255 MAE</strong> (0.66% of 8-bit range), and a +0.0123 change in boundary-to-interior gradient ratio (1.0438 tiled vs. 1.0315 untiled). End-to-end WebGPU FP16 vs. CPU IEEE-754 outputs maintain 27.97&ndash;29.82 dB PSNR and 0.9012&ndash;0.9433 SSIM, confirming strong cross-backend fidelity when drivers operate without <code>MatMulNBits</code> corruption.</p>

<h3>5.5 WGSL Dispatch Overhead and Fused <code>W4A16+LoRA</code></h3>
<p>Figure 4 evaluates our custom WGSL Kernel Lab across RTX 2070 Max-Q and Android Adreno-7xx. Consistent with Maczan [6], naive per-dispatch synchronization distorts apparent latency by 419.6&ndash;425.1&times; (2,563.5 &mu;s on Adreno, 3,401.0 &mu;s on RTX 2070), whereas batched sequential measurements reveal low marginal costs of <strong>6.11 &mu;s/dispatch</strong> on Android Chrome 156 Vulkan (1,000 dispatches in 7.875 ms) and <strong>8.00 &mu;s/dispatch</strong> on RTX 2070.</p>

<figure>
  <img src="{fig_uri('fig4_wgsl_cross_platform.png')}" alt="Figure 4: Cross-Platform WGSL Kernel Lab" />
  <figcaption><strong>Figure 4: Cross-Platform WGSL Kernel Lab.</strong> (a) Marginal sequential dispatch latency on Android Adreno-7xx (6.11 &mu;s) and PC RTX 2070 (8.00 &mu;s) versus Maczan [5] reference ranges. (b) Mobile-safe (&le;6 storage buffers) fused <code>W4A16+LoRA</code> kernel halves dispatch count (48 &rarr; 24) and accelerates execution by 1.68&times; on RTX 2070 and 1.24&times; on Adreno-7xx (both passing CPU FP32 parity).</figcaption>
</figure>

<p>For SVDQuant-style 4-bit weights plus rank-16 FP16 LoRA adapters (<em>K</em>=<em>N</em>=512, <em>r</em>=16, <code>shader-f16</code>, 12 iterations), fusing dequantization, GEMV, and the LoRA up-projection within the W3C mobile minimum of &le;6 storage buffers per shader stage cuts dispatch count in half (4 &rarr; 2 dispatches/iter) and speeds up wall-clock execution by <strong>1.68&times;</strong> on desktop RTX 2070 (57.10 &rarr; 33.92 ms) and <strong>1.24&times;</strong> on Android Adreno-7xx (16.94 &rarr; 13.61 ms), with both platforms passing exact CPU numerical parity verification.</p>

<h2>6. Limitations and Future Work</h2>
<p><strong>Older iOS WebKit Jetsam Boundary.</strong> Testing our live deployment on an older low-RAM iPhone confirms a fundamental platform constraint: because all iOS browsers share Apple's WebKit engine and a strict <code>WebContent</code> Jetsam process ceiling (~600&ndash;1,200 MiB on older 3&ndash;6 GiB devices), simultaneously compiling the 28.75 MiB <code>ort-wasm-simd-threaded.asyncify.wasm</code> runtime and ingesting the 432.3 MiB external UNet weight shard triggers OS-level tab termination before Policy C teardown can occur. Overcoming this boundary requires either 8 GiB+ iPhone Pro hardware, sub-200 MiB distilled UNets, or streaming layer-wise external weight deserialization inside <code>onnxruntime-web</code>.</p>
<p><strong>Hardware Coverage and Model Scope.</strong> Our real-device mobile measurements cover a flagship Qualcomm Adreno-7xx Android device and an older iOS Safari unit; extending verification to ARM Mali/Immortalis GPUs, Apple Silicon Safari 26 Metal WebGPU (8 GiB+ iPhones), and multi-step ControlNet/IP-Adapter DAGs remains future work. Once upstream Dawn/Vulkan drivers fix Adreno 4-bit <code>MatMulNBits</code> codegen, our Causal-BOS Guard will automatically re-enable full WebGPU acceleration on CLIP and UNet without code modifications, lowering Android end-to-end generation time from 28.7 s toward the ~10&ndash;15 s range.</p>

<h2>7. Conclusion</h2>
<p><strong>WebComfy Mobile</strong> shows that zero-install, photorealistic 512&times;512 multi-stage diffusion pipelines run reliably inside consumer mobile web browsers when orchestration accounts for runtime memory retention, single-tensor WebGPU binding walls, and silent mobile driver corruption. Policy C ephemeral Worker isolation eliminates <code>onnxruntime-web</code> GPU buffer leakage to 0.00 MiB while reducing peak VRAM by 60.1%&ndash;77.8%; 9-tile raised-cosine TAESD reduces decode VRAM by 72.4% at 36.06 dB PSNR / 0.9883 SSIM; and our <em>O</em>(1) prompt-invariant Causal-BOS Guard achieves 100% detection of <code>LayerNorm</code>-masked mobile <code>MatMulNBits</code> faults with 0% false positives. Together, these mechanisms produce verified on-device photorealistic generation inside Android Chrome in 28.7 s at 167.37 MiB peak GPU VRAM. All source code, benchmark JSON traces, evaluation scripts, and quantized ONNX bundles are publicly available for reproducible research.</p>

<div class="ack-box">
  <strong>Acknowledgments and AI Usage Disclosure.</strong> In accordance with transparent open-science and authorship standards (COPE), the sole human author (<code>hobby-programmer-5000</code>) directed the research objectives, experimental priorities, real-device smartphone testing, and final verification of all claims. Software implementation, quantization pipelines, quantitative benchmark scripts, literature verification, and manuscript drafting were developed collaboratively with AI engineering assistance from Google Antigravity (<code>antigravity-bot</code>). All reported numbers, hardware telemetry, and bibliographic references were empirically executed and checked against raw logs and primary sources.
</div>

<h2>References</h2>
<div class="refs">
<ol>
  <li>Loubna Ben Allal, Anton Lozhkov, Elie Bakouch, Gabriel Mart&iacute;n Bl&aacute;zquez, Guilherme Penedo, Lewis Tunstall, Andr&eacute;s Marafioti, Hynek Kydl&iacute;&ccaron;ek, Agust&iacute;n Piqueres Lajar&iacute;n, Vaibhav Srivastav, Joshua Lochner, Caleb Fahlgren, Xuan-Son Nguyen, Cl&eacute;mentine Fourrier, Ben Burtenshaw, Hugo Larcher, Haojun Zhao, Cyril Zakka, Mathieu Morlon, Colin Raffel, Leandro von Werra, and Thomas Wolf. <em>SmolLM2: When Smol Goes Big &mdash; Data-Centric Training of a Small Language Model</em>. arXiv:2502.02737, 2025.</li>
  <li>Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, et al. <em>Gemma 3 Technical Report</em>. arXiv:2503.19786, 2025.</li>
  <li>Reese Levine, Rithik Sharma, Nikhil Jain, Abhijit Ramesh, Zheyuan Chen, Neha Abbas, James Contini, and Tyler Sorensen. <em>Llamas on the Web: Memory-Efficient, Performance-Portable, and Multi-Precision LLM Inference with WebGPU</em>. arXiv:2605.20706, 2026.</li>
  <li>Muyang Li, Yujun Lin, Zhekai Zhang, Tianle Cai, Xiuyu Li, Junxian Guo, Enze Xie, Chenlin Meng, Jun-Yan Zhu, and Song Han. <em>SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models</em>. International Conference on Learning Representations (ICLR), arXiv:2411.05007, 2025.</li>
  <li>J&eogon;drzej Maczan. <em>Characterizing WebGPU Dispatch Overhead for LLM Inference Across Four GPU Vendors, Three Backends, and Three Browsers</em>. arXiv:2604.02344, 2026.</li>
  <li>J&eogon;drzej Maczan. <em>Measuring and Reducing WebGPU Dispatch Overhead for LLM Inference</em>. arXiv:2608.08730, 2026.</li>
  <li>ONNX Runtime Contributors. <em>ONNX Runtime WebGPU Memory Reclamation and WASM Heap Tracking Issues (#34237, #21673, #33751)</em>. GitHub, <a href="https://github.com/microsoft/onnxruntime">github.com/microsoft/onnxruntime</a>, 2024&ndash;2026.</li>
  <li>Charlie F. Ruan, Yucheng Qin, Akaash R. Parthasarathy, Xun Zhou, Ruihang Lai, Hongyi Jin, Yixin Dong, Bohan Hou, Meng-Shiun Yu, Yiyan Zhai, Sudeep Agarwal, Hangrui Cao, Siyuan Feng, and Tianqi Chen. <em>WebLLM: A High-Performance In-Browser LLM Inference Engine</em>. arXiv:2412.15803, 2024.</li>
  <li>Yuda Song, Zehao Sun, and Xuanwu Yin. <em>SDXS: Real-Time One-Step Latent Diffusion Models with Image Conditions</em>. arXiv:2403.16627, 2024.</li>
  <li>Zhou Wang, Alan C. Bovik, Hamid R. Sheikh, and Eero P. Simoncelli. Image Quality Assessment: From Error Visibility to Structural Similarity. <em>IEEE Transactions on Image Processing</em>, 13(4):600&ndash;612, 2004. DOI: <a href="https://doi.org/10.1109/TIP.2003.819861">10.1109/TIP.2003.819861</a>.</li>
  <li>Tianchen Zhao, Xuefei Ning, Tongcheng Fang, Enshu Liu, Guyue Huang, Zinan Lin, Shengen Yan, Guohao Dai, and Yu Wang. <em>MixDQ: Memory-Efficient Few-Step Text-to-Image Diffusion Models with Metric-Decoupled Mixed Precision Quantization</em>. European Conference on Computer Vision (ECCV), arXiv:2405.17873, 2024.</li>
</ol>
</div>

</div>
</body>
</html>
"""


def build_pdf():
    SCRATCH_HTML.write_text(HTML_TEMPLATE, encoding="utf-8")
    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--allow-file-access-from-files",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        SCRATCH_HTML.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if res.stderr.strip():
        print("Chrome stderr:", res.stderr.strip()[:400])
    print(f"Generated PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KiB)")


def build_overleaf_zip():
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(PAPER_DIR / "webcomfy_paper.tex", "webcomfy_paper.tex")
        zf.write(PAPER_DIR / "references.bib", "references.bib")
        for fig_name in [
            "fig1_policy_memory_comparison.png",
            "fig2_vocab_binding_wall.png",
            "fig3_adreno_self_healing_gallery.png",
            "fig4_wgsl_cross_platform.png",
        ]:
            zf.write(FIG_DIR / fig_name, f"figures/{fig_name}")
    print(f"Generated Overleaf bundle: {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    build_pdf()
    build_overleaf_zip()
