import fs from 'node:fs';
import path from 'node:path';

const root = process.cwd();
const srcDir = path.join(root, 'node_modules', 'onnxruntime-web', 'dist');
const dstDir = path.join(root, 'public', 'ort');

// Keep only the active WebGPU (asyncify) + fallback WASM runtime binaries so GitHub Pages docs/ stays lean
const filesToCopy = [
  'ort-wasm-simd-threaded.asyncify.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
];

fs.mkdirSync(dstDir, { recursive: true });
for (const oldFile of fs.readdirSync(dstDir)) {
  if (!filesToCopy.includes(oldFile)) {
    fs.unlinkSync(path.join(dstDir, oldFile));
  }
}
for (const file of filesToCopy) {
  const src = path.join(srcDir, file);
  const dst = path.join(dstDir, file);
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, dst);
    console.log(`[copy-ort-wasm] Copied ${file}`);
  } else {
    console.warn(`[copy-ort-wasm] Missing ${src}`);
  }
}
