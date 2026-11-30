/*!
 * Lightweight Cross-Origin Isolation Service Worker for GitHub Pages HTTPS.
 * Uses COEP: credentialless so cross-origin Hugging Face CORS weight downloads keep working
 * while enabling SharedArrayBuffer and performance.measureUserAgentSpecificMemory() on Chromium.
 * Skips forced reloads on Safari/WebKit where measureUserAgentSpecificMemory is unsupported.
 */
if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));

  self.addEventListener('fetch', (event) => {
    const req = event.request;
    if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
    // Only inject isolation headers for same-origin navigation/document & worker scripts
    const url = new URL(req.url);
    if (url.origin !== self.location.origin) return;

    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res.status === 0) return res;
          const headers = new Headers(res.headers);
          headers.set('Cross-Origin-Opener-Policy', 'same-origin');
          headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
          return new Response(res.body, {
            status: res.status,
            statusText: res.statusText,
            headers,
          });
        })
        .catch(() => fetch(req)),
    );
  });
} else {
  (() => {
    const isSafari = /^((?!chrome|android).)*safari/i.test(navigator.userAgent);
    if (window.crossOriginIsolated || isSafari) return;
    if (!('serviceWorker' in navigator) || !window.isSecureContext) return;
    if (sessionStorage.getItem('webcomfy_coi_attempted') === '1') return;

    navigator.serviceWorker
      .register('./coi-serviceworker.js')
      .then((reg) => {
        if (reg.active && !navigator.serviceWorker.controller) {
          sessionStorage.setItem('webcomfy_coi_attempted', '1');
          window.location.reload();
        } else {
          reg.addEventListener('updatefound', () => {
            const installing = reg.installing;
            if (!installing) return;
            installing.addEventListener('statechange', () => {
              if (installing.state === 'activated' && !window.crossOriginIsolated) {
                sessionStorage.setItem('webcomfy_coi_attempted', '1');
                window.location.reload();
              }
            });
          });
        }
      })
      .catch(() => {
        // Gracefully continue without COOP/COEP
      });
  })();
}
