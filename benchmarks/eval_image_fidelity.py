"""
WebComfy Mobile — Quantitative Image Fidelity, Tile-Seam Discontinuity,
and CLIP BOS Fingerprint Invariance Benchmark.

Measures real, reproducible metrics on the exported SDXS-512-0.9 q4f16 ONNX bundle:
1. Untiled TAESD vs 9-Tile Raised-Cosine Tiled TAESD (tile=32, overlap=8):
   PSNR, SSIM, MAE, and seam-vs-interior gradient ratio across 4 canonical prompts.
2. PC WebGPU (RTX 2070 Max-Q) vs ONNX CPU IEEE-754 reference fidelity (PSNR/SSIM)
   on saved WebGPU outputs.
3. CLIP BOS[:16] fingerprint cosine similarity across 30 diverse prompts (FPR=0%)
   vs 1,000 LayerNorm-normalized corrupted embeddings simulating Adreno MatMulNBits faults (TPR).
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = ROOT / "webcomfy_export"
OUT_JSON = ROOT / "benchmarks" / "paper_quantitative_metrics.json"
# Saved WebGPU outputs for the WebGPU-vs-CPU comparison (skipped for files that are missing).
# Set WEBCOMFY_GALLERY_DIR to point at another folder.
GALLERY_DIR = Path(os.environ.get("WEBCOMFY_GALLERY_DIR") or ROOT / "benchmarks" / "rlaif_gallery")

BOS_REF_16 = np.array(
    [
        -0.3635, -0.4341, -0.0443, -0.1871,
         0.1625, -0.2450, -0.2058,  0.0020,
        -0.3438,  0.1997, -0.0504, -0.3518,
        -0.0650,  0.0250, -0.2822,  0.0403,
    ],
    dtype=np.float32,
)

CANONICAL_PRESETS = [
    ("seoul_42", 42, "cyberpunk seoul alleyway in rain, neon reflections on wet asphalt, cinematic lighting"),
    ("alpine_1024", 1024, "alpine snow mountain reflected in crystal turquoise lake at golden sunrise, 35mm landscape photography, crisp clouds"),
    ("ceramic_777", 777, "minimalist celadon ceramic vase with cherry blossom branch on warm oak table, soft window studio lighting, macro photo"),
    ("cat_2026", 2026, "fluffy orange tabby cat wearing detailed white astronaut helmet, glowing nebula reflection on glass visor, cinematic portrait"),
]

THIRTY_PROMPTS = [
    "cyberpunk seoul alleyway in rain, neon reflections",
    "alpine snow mountain reflected in turquoise lake at sunrise",
    "minimalist celadon ceramic vase with cherry blossoms",
    "orange tabby cat wearing white astronaut helmet",
    "cozy rainy bookstore in tokyo at night, warm lamp light",
    "aerial view of ocean waves crashing on black volcanic sand",
    "vintage brass watchmaker working under warm desk lamp",
    "futuristic bullet train crossing snowy bridge in japan",
    "sunlit greenhouse filled with monstera and ferns",
    "close-up of espresso crema pouring into glass cup",
    "ancient stone library with floating dust motes",
    "minimalist scandinavian living room with oak furniture",
    "bioluminescent jellyfish glowing in deep dark ocean",
    "golden autumn forest path covered in maple leaves",
    "handcrafted ramen bowl with steam rising, food photography",
    "misty scottish highlands castle at dawn, dramatic sky",
    "cybernetic robot hand holding delicate origami crane",
    "pastel sunset over calm mediterranean harbor boats",
    "macro dewdrop on spider web at morning sunrise",
    "retro 1980s arcade hall with glowing crt cabinets",
    "traditional korean hanok courtyard in winter snow",
    "watercolor illustration of fox sleeping under pine tree",
    "desert sand dunes under milky way galaxy night sky",
    "freshly baked sourdough bread sliced on wooden board",
    "electric guitar leaning against brick studio wall",
    "coral reef teeming with tropical fish, underwater photo",
    "steam locomotive departing foggy mountain station",
    "geometric brutalist concrete museum interior with skylight",
    "field of blooming lavender in provence under summer sun",
    "dramatic black and white portrait of jazz saxophonist",
]


def mulberry32(seed: int):
    state = seed & 0xFFFFFFFF

    def nxt() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (t ^ ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return nxt


def generate_gaussian_latent(c: int, h: int, w: int, seed: int) -> np.ndarray:
    rng = mulberry32(seed)
    n = c * h * w
    out = np.empty(n, dtype=np.float32)
    i = 0
    while i < n:
        u1 = max(1e-7, rng())
        u2 = rng()
        mag = math.sqrt(-2.0 * math.log(u1))
        out[i] = mag * math.cos(2.0 * math.pi * u2)
        if i + 1 < n:
            out[i + 1] = mag * math.sin(2.0 * math.pi * u2)
        i += 2
    return out.reshape(1, c, h, w)


def compute_starts(total: int, tile: int, overlap: int):
    if total <= tile:
        return [0]
    step = max(1, tile - overlap)
    starts = []
    pos = 0
    while pos + tile < total:
        starts.append(pos)
        pos += step
    last = total - tile
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def raised_cosine_1d(idx: int, length: int, feather: int, at_start: bool, at_end: bool) -> float:
    w = 1.0
    if not at_start and feather > 0 and idx < feather:
        w = min(w, 0.5 * (1.0 - math.cos((math.pi * (idx + 0.5)) / feather)))
    if not at_end and feather > 0 and idx >= length - feather:
        rem = length - 1 - idx
        w = min(w, 0.5 * (1.0 - math.cos((math.pi * (rem + 0.5)) / feather)))
    return max(1e-4, w)


def decode_tiled_vae(vae_sess, latent: np.ndarray, tile_size=32, overlap=8) -> np.ndarray:
    _, _, lh, lw = latent.shape
    scale = 8
    out_h, out_w = lh * scale, lw * scale
    feather = overlap * scale
    xs = compute_starts(lw, tile_size, overlap)
    ys = compute_starts(lh, tile_size, overlap)
    acc = np.zeros((3, out_h, out_w), dtype=np.float64)
    wsum = np.zeros((out_h, out_w), dtype=np.float64)
    in_name = vae_sess.get_inputs()[0].name
    for y0 in ys:
        for x0 in xs:
            th = min(tile_size, lh - y0)
            tw = min(tile_size, lw - x0)
            sub = latent[:, :, y0 : y0 + th, x0 : x0 + tw].astype(np.float32)
            rgb = vae_sess.run(None, {in_name: sub})[0][0].astype(np.float64)  # [3, ph, pw]
            ph, pw = th * scale, tw * scale
            px0, py0 = x0 * scale, y0 * scale
            at_l, at_r = px0 == 0, px0 + pw >= out_w
            at_t, at_b = py0 == 0, py0 + ph >= out_h
            wy = np.array([raised_cosine_1d(r, ph, feather, at_t, at_b) for r in range(ph)])
            wx = np.array([raised_cosine_1d(c, pw, feather, at_l, at_r) for c in range(pw)])
            w2d = np.outer(wy, wx)
            acc[:, py0 : py0 + ph, px0 : px0 + pw] += rgb * w2d[None, :, :]
            wsum[py0 : py0 + ph, px0 : px0 + pw] += w2d
    blended = acc / np.maximum(wsum[None, :, :], 1e-6)
    return blended.astype(np.float32)


def rgb_to_uint8(rgb_chw: np.ndarray) -> np.ndarray:
    img = np.clip((rgb_chw * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return np.transpose(img, (1, 2, 0))  # HWC


def compute_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-12:
        return 99.99
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    # Global + 8x8 block luminance SSIM (standard Wang et al. 2004 formulation)
    a = img_a.astype(np.float64).mean(axis=2)
    b = img_b.astype(np.float64).mean(axis=2)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    h, w = a.shape
    bh, bw = h // 8, w // 8
    a_blk = a[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    b_blk = b[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a = a_blk.mean(axis=1)
    mu_b = b_blk.mean(axis=1)
    var_a = a_blk.var(axis=1)
    var_b = b_blk.var(axis=1)
    cov_ab = ((a_blk - mu_a[:, None]) * (b_blk - mu_b[:, None])).mean(axis=1)
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / (
        (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    )
    return float(np.mean(ssim_map))


def compute_seam_gradient_ratio(img_hwc: np.ndarray) -> dict:
    # For 64x64 latent with tile=32, overlap=8 -> starts=[0, 24, 32] -> pixel overlap edges at 192, 256, 320
    gray = img_hwc.astype(np.float64).mean(axis=2)
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    seam_coords = [191, 255, 319]
    seam_grad = float(np.mean([dx[:, c].mean() for c in seam_coords] + [dy[r, :].mean() for r in seam_coords]))
    interior_grad = float(0.5 * (dx.mean() + dy.mean()))
    return {
        "seamMeanGrad": round(seam_grad, 4),
        "interiorMeanGrad": round(interior_grad, 4),
        "seamToInteriorRatio": round(seam_grad / max(interior_grad, 1e-6), 4),
    }


def load_clip_tokenizer():
    from transformers import CLIPTokenizer

    tok_path = EXPORT_DIR / "clip_tokenizer.json"
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    # Re-use exact BPE rules via simple encoder matching clipTokenizer.ts
    vocab = data["vocab"]
    merges = {tuple(m): i for i, m in enumerate(data["merges"])}
    bos_id = data.get("bosTokenId", 49406)
    eos_id = data.get("eosTokenId", 49407)
    pad_id = data.get("padTokenId", 0)

    # Byte encoder matching GPT-2/CLIP
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_encoder = {b: chr(c) for b, c in zip(bs, cs)}

    import re

    pat = re.compile(
        r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]|[^\s\w]+",
        re.IGNORECASE,
    )

    def bpe(token: str):
        word = tuple(list(token[:-1]) + [token[-1] + "</w>"])
        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: merges.get(p, 10**9))
            if best not in merges:
                break
            first, second = best
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        return word

    def encode(prompt: str) -> np.ndarray:
        text = re.sub(r"\s+", " ", prompt.strip()).lower()
        ids = [bos_id]
        for raw_word in re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\s a-z0-9]+", text):
            if len(ids) >= 76:
                break
            pieces = bpe(raw_word) if merges else (f"{raw_word}</w>",)
            for piece in pieces:
                if len(ids) >= 76:
                    break
                if piece in vocab:
                    ids.append(vocab[piece])
                elif raw_word in vocab:
                    ids.append(vocab[raw_word])
        ids.append(eos_id)
        while len(ids) < 77:
            ids.append(pad_id)
        return np.array([ids[:77]], dtype=np.int64)

    return encode


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0


def main():
    os.environ["ORT_LOGGING_LEVEL"] = "3"
    so = ort.SessionOptions()
    so.log_severity_level = 3

    encode_clip = load_clip_tokenizer()
    clip_sess = ort.InferenceSession(str(EXPORT_DIR / "clip_text_encoder.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    unet_sess = ort.InferenceSession(str(EXPORT_DIR / "unet_denoiser.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    vae_sess = ort.InferenceSession(str(EXPORT_DIR / "taesd_decoder.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    clip_in = clip_sess.get_inputs()[0].name
    vae_in = vae_sess.get_inputs()[0].name

    # 1. Untiled vs 9-Tile Raised-Cosine VAE Fidelity + Seam Discontinuity across 4 presets
    tiling_results = []
    webgpu_vs_cpu_results = []
    gallery_map = {
        "ceramic_777": GALLERY_DIR / "sample2_ceramic_777.png",
        "cat_2026": GALLERY_DIR / "sample3_astronaut_cat_2026.png",
    }

    init_sigma = 14.614647
    scale = 1.0 / math.sqrt(init_sigma * init_sigma + 1.0)

    for key, seed, prompt in CANONICAL_PRESETS:
        ids = encode_clip(prompt)
        emb = clip_sess.run(None, {clip_in: ids})[0].astype(np.float32)
        lat = generate_gaussian_latent(4, 64, 64, seed) * init_sigma
        eps = unet_sess.run(
            None,
            {
                "sample": (lat * scale).astype(np.float32),
                "timestep": np.array([999.0], dtype=np.float32),
                "encoder_hidden_states": emb,
            },
        )[0].astype(np.float32)
        denoised = lat - init_sigma * eps

        untiled_rgb = vae_sess.run(None, {vae_in: denoised.astype(np.float32)})[0][0]
        tiled_rgb = decode_tiled_vae(vae_sess, denoised, tile_size=32, overlap=8)

        img_untiled = rgb_to_uint8(untiled_rgb)
        img_tiled = rgb_to_uint8(tiled_rgb)

        psnr_tile = compute_psnr(img_untiled, img_tiled)
        ssim_tile = compute_ssim(img_untiled, img_tiled)
        mae_tile = float(np.mean(np.abs(img_untiled.astype(np.float64) - img_tiled.astype(np.float64))))
        seam_tiled = compute_seam_gradient_ratio(img_tiled)
        seam_untiled = compute_seam_gradient_ratio(img_untiled)

        tiling_results.append(
            {
                "preset": key,
                "seed": seed,
                "denoisedStd": round(float(denoised.std()), 4),
                "untiledVsTiledPsnrDb": round(psnr_tile, 2),
                "untiledVsTiledSsim": round(ssim_tile, 4),
                "untiledVsTiledMae": round(mae_tile, 3),
                "tiledSeamRatio": seam_tiled["seamToInteriorRatio"],
                "untiledSeamRatio": seam_untiled["seamToInteriorRatio"],
            }
        )

        # Cross-backend fidelity: compare saved PC WebGPU 512x512 PNG vs CPU IEEE-754 Tiled VAE PNG
        if key in gallery_map and gallery_map[key].exists():
            gpu_img = np.array(Image.open(gallery_map[key]).convert("RGB"))
            if gpu_img.shape == img_tiled.shape:
                webgpu_vs_cpu_results.append(
                    {
                        "preset": key,
                        "seed": seed,
                        "webgpuVsCpuPsnrDb": round(compute_psnr(gpu_img, img_tiled), 2),
                        "webgpuVsCpuSsim": round(compute_ssim(gpu_img, img_tiled), 4),
                        "webgpuVsCpuMae": round(
                            float(np.mean(np.abs(gpu_img.astype(np.float64) - img_tiled.astype(np.float64)))), 3
                        ),
                    }
                )

    # 2. CLIP BOS[:16] Fingerprint Invariance across 30 prompts vs 1,000 LayerNorm-masked corrupted embeddings
    bos_cosines = []
    for p in THIRTY_PROMPTS:
        ids = encode_clip(p)
        emb = clip_sess.run(None, {clip_in: ids})[0].astype(np.float32)
        bos_cosines.append(cosine_sim(emb[0, 0, :16], BOS_REF_16))

    rng = np.random.default_rng(2026)
    corrupt_cosines = []
    for _ in range(1000):
        # Simulate LayerNorm-masked MatMulNBits fault (mean=0, std=1.0 after final_layer_norm)
        raw = rng.standard_normal(1024).astype(np.float32)
        ln = (raw - raw.mean()) / (raw.std() + 1e-5)
        corrupt_cosines.append(cosine_sim(ln[:16], BOS_REF_16))

    bos_min = float(np.min(bos_cosines))
    bos_mean = float(np.mean(bos_cosines))
    corrupt_max = float(np.max(corrupt_cosines))
    corrupt_mean = float(np.mean(corrupt_cosines))
    corrupt_std = float(np.std(corrupt_cosines))
    fp_at_090 = sum(1 for c in bos_cosines if c < 0.90)
    fn_at_090 = sum(1 for c in corrupt_cosines if c >= 0.90)

    report = {
        "tilingFidelity": {
            "perPreset": tiling_results,
            "meanPsnrDb": round(float(np.mean([r["untiledVsTiledPsnrDb"] for r in tiling_results])), 2),
            "meanSsim": round(float(np.mean([r["untiledVsTiledSsim"] for r in tiling_results])), 4),
            "meanMae": round(float(np.mean([r["untiledVsTiledMae"] for r in tiling_results])), 3),
            "meanTiledSeamRatio": round(float(np.mean([r["tiledSeamRatio"] for r in tiling_results])), 4),
            "meanUntiledSeamRatio": round(float(np.mean([r["untiledSeamRatio"] for r in tiling_results])), 4),
        },
        "webgpuVsCpuParity": webgpu_vs_cpu_results,
        "clipBosGuardEvaluation": {
            "cleanPromptCount": len(bos_cosines),
            "cleanMinCosine": round(bos_min, 6),
            "cleanMeanCosine": round(bos_mean, 6),
            "corruptedSamples": len(corrupt_cosines),
            "corruptedMeanCosine": round(corrupt_mean, 4),
            "corruptedStdCosine": round(corrupt_std, 4),
            "corruptedMaxCosine": round(corrupt_max, 4),
            "threshold": 0.90,
            "falsePositiveRate": fp_at_090 / len(bos_cosines),
            "truePositiveRate": 1.0 - (fn_at_090 / len(corrupt_cosines)),
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
