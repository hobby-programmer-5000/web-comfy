import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

const distDir = path.resolve(process.cwd(), process.argv[2] || 'docs');
const localModelsDir = path.resolve(process.cwd(), 'webcomfy_export');
const port = Number(process.env.PORT || 4174);
// Loopback only by default. Set HOST=0.0.0.0 to open the preview to phones on the same LAN.
const host = process.env.HOST || '127.0.0.1';

// True when p is root itself or a path below it (a plain prefix test would also
// accept a sibling folder such as "docs-private" for root "docs").
const inside = (root, p) => p === root || p.startsWith(root + path.sep);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.onnx': 'application/octet-stream',
  '.data': 'application/octet-stream',
  '.bin': 'application/octet-stream',
};

const server = http.createServer((req, res) => {
  let relPath;
  try {
    relPath = decodeURIComponent(new URL(req.url || '/', 'http://localhost').pathname);
  } catch {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Bad Request');
    return;
  }
  if (relPath === '/') relPath = '/index.html';

  let filePath;
  if (relPath.startsWith('/local-models/')) {
    const sub = relPath.slice('/local-models/'.length);
    filePath = path.resolve(localModelsDir, sub);
    if (!inside(localModelsDir, filePath) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Local model file not found');
      return;
    }
  } else {
    filePath = path.resolve(distDir, `.${relPath}`);
    if (!inside(distDir, filePath) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Not Found');
      return;
    }
  }

  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  res.writeHead(200, {
    'Content-Type': MIME[ext] || 'application/octet-stream',
    'Content-Length': stat.size,
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'credentialless',
    'Cache-Control': ext === '.html' || ext === '.json' ? 'no-cache' : 'public, max-age=3600',
  });
  fs.createReadStream(filePath).pipe(res);
});

server.listen(port, host, () => {
  console.log(`\nWebComfy Mobile static preview serving: ${distDir}`);
  console.log(`  Local:   http://127.0.0.1:${port}/`);
  const lanOpen = host === '0.0.0.0' || host === '::';
  if (!lanOpen) console.log('  LAN:     off (set HOST=0.0.0.0 to allow other devices on this network)');
  const nets = lanOpen ? os.networkInterfaces() : {};
  for (const list of Object.values(nets)) {
    for (const addr of list || []) {
      if (addr.family === 'IPv4' && !addr.internal) {
        console.log(`  LAN:     http://${addr.address}:${port}/ (Note: WebGPU on remote LAN phones requires HTTPS or chrome://flags/#unsafely-treat-insecure-origin-as-secure)`);
      }
    }
  }
  console.log('');
});
