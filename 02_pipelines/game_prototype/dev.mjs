// npm run dev  -> local server, opens the browser, reloads the page whenever a source file or asset changes
import http from 'http'; import fs from 'fs'; import path from 'path'; import { spawn } from 'child_process'; import { here, root } from './pack.mjs';
const reload = `<script>{const e=new EventSource('/__reload');e.onmessage=()=>location.reload()}</script>`, clients = new Set(); let html = '', busy = false, again = false, timer;
async function make(first) {
  if (busy) { again = true; return; } busy = true; const t = Date.now();
  try { const { build } = await import(new URL(`./pack.mjs?t=${Date.now()}`, import.meta.url));   // fresh copy: an edited pack.mjs (new asset, new data block) counts without a restart
    html = await build(reload); if (!first) { for (const c of clients) c.write('data: 1\n\n'); console.log(`  diperbarui (${Date.now() - t} ms)`); } } catch (e) { console.error('\n  ERROR, halaman lama tetap dipakai:\n  ' + e.message + '\n'); if (first) html = `<meta charset=utf-8><pre>${e.message.replace(/</g, '&lt;')}</pre>${reload}`; }
  busy = false; if (again) { again = false; make(); }
}
await make(true);
const srv = http.createServer((q, r) => {
  if (q.url === '/__reload') { r.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store' }); r.write(': ok\n\n'); clients.add(r); q.on('close', () => clients.delete(r)); return; }
  if (q.url.split('?')[0] !== '/') { r.writeHead(404); return r.end(); } r.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' }); r.end(html);
});
let port = +(process.env.PORT || 5173); srv.on('error', e => { if (e.code === 'EADDRINUSE') srv.listen(++port, '127.0.0.1'); else throw e; });
srv.on('listening', () => { const u = `http://localhost:${port}`; console.log(`\n  THE NY WAR GANG\n  Buka: ${u}\n  Berhenti: Ctrl + C\n`); if (!process.env.NO_OPEN && process.platform === 'win32') spawn('cmd', ['/c', 'start', '', u], { stdio: 'ignore', detached: true }).unref(); });
srv.listen(port, '127.0.0.1');
for (const d of [here, '07_Boxing_Glove', '08_Map_Subway', '12_Map_Sewer', '13_Map_Train', '14_Map_Snow', '15_Map_Church', '23_Map_Camp', '24_Walk_Masks', '09_Rigged_Characters'].map(d => path.resolve(root, d))) fs.watch(d, { recursive: true }, (_, f) => { if (f && !/\.(js|mjs|html|glb|json|png|wav|mp3)$/.test(f)) return; clearTimeout(timer); timer = setTimeout(() => make(), 250); });
