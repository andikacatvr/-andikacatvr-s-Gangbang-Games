// Interrogation room for the character select: bare concrete, a one-way mirror, a steel table,
// and one hanging lamp whose spotlight lands on the suspect's face (visible beam + drifting dust).
import * as T from 'three';

function tex(w, h, draw) {
  const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h);
  const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; t.anisotropy = 8; return t;
}
function rng(seed) { let s = seed; return () => (s = (s * 16807) % 2147483647) / 2147483647; }
function speckle(x, w, h, r, n, base, spread, alpha) {
  for (let i = 0; i < n; i++) { const v = base + (r() - .5) * spread | 0; x.fillStyle = `rgba(${v},${v},${v - 3},${alpha * (.4 + r() * .6)})`; x.fillRect(r() * w, r() * h, 1 + r() * 3, 1 + r() * 3); }
}
function stains(x, w, h, r, n, col, size) {
  for (let i = 0; i < n; i++) { const cx = r() * w, cy = r() * h, rad = size * (.4 + r()); const g = x.createRadialGradient(cx, cy, 0, cx, cy, rad); g.addColorStop(0, col); g.addColorStop(1, 'rgba(0,0,0,0)'); x.fillStyle = g; x.fillRect(cx - rad, cy - rad, rad * 2, rad * 2); }
}

export function makeRoom() {
  const g = new T.Group(); g.name = 'room'; const r = rng(11);
  const std = (o) => new T.MeshStandardMaterial({ roughness: .9, metalness: 0, ...o });
  const box = (w, h, d, m, x, y, z, ry = 0) => { const b = new T.Mesh(new T.BoxGeometry(w, h, d), m); b.position.set(x, y, z); b.rotation.y = ry; b.castShadow = b.receiveShadow = true; g.add(b); return b; };

  // ---- floor: worn concrete slabs
  const fl = tex(512, 512, (x, w, h) => {
    x.fillStyle = '#55544f'; x.fillRect(0, 0, w, h); speckle(x, w, h, r, 14000, 85, 50, .35); stains(x, w, h, r, 18, 'rgba(20,18,14,.35)', 70); stains(x, w, h, r, 6, 'rgba(120,115,100,.18)', 90);
    x.strokeStyle = 'rgba(18,18,16,.7)'; x.lineWidth = 3; for (let k = 0; k <= 2; k++) { x.beginPath(); x.moveTo(k * w / 2, 0); x.lineTo(k * w / 2, h); x.moveTo(0, k * h / 2); x.lineTo(w, k * h / 2); x.stroke(); }
  }); fl.wrapS = fl.wrapT = T.RepeatWrapping; fl.repeat.set(3, 3);
  const floor = new T.Mesh(new T.PlaneGeometry(9, 9), std({ map: fl, roughness: .82 })); floor.rotation.x = -Math.PI / 2; floor.position.set(0, 0, 3); floor.receiveShadow = true; g.add(floor);
  // a drain in the floor
  const drain = new T.Mesh(new T.CircleGeometry(.13, 20), std({ color: 0x15161a, metalness: .6, roughness: .5 })); drain.rotation.x = -Math.PI / 2; drain.position.set(1.4, .004, 2.2); g.add(drain);

  // ---- walls: chipped institutional green below a dado line, dirty grey above
  const wt = tex(1024, 384, (x, w, h) => {
    x.fillStyle = '#6a6b66'; x.fillRect(0, 0, w, h * .52); speckle(x, w, h * .52, r, 9000, 105, 40, .25); stains(x, w, h * .52, r, 10, 'rgba(60,50,30,.18)', 80);
    x.fillStyle = '#3e4c45'; x.fillRect(0, h * .52, w, h * .48); speckle(x, w, h, r, 3000, 70, 30, .18);
    for (let i = 0; i < 40; i++) { x.fillStyle = 'rgba(120,120,112,.55)'; const cx = r() * w, cy = h * .55 + r() * h * .42; x.beginPath(); x.ellipse(cx, cy, 3 + r() * 9, 2 + r() * 5, r() * 3, 0, 6.3); x.fill(); }
    x.fillStyle = '#23272a'; x.fillRect(0, h * .505, w, 8); x.fillStyle = '#1b1d1f'; x.fillRect(0, h - 14, w, 14);
    stains(x, w, h, r, 8, 'rgba(15,14,10,.25)', 60);
  }); wt.wrapS = T.RepeatWrapping;
  const wall = (w, x, z, ry) => { const t = wt.clone(); t.repeat.set(w / 4.5, 1); t.needsUpdate = true; const m = new T.Mesh(new T.PlaneGeometry(w, 3.2), std({ map: t })); m.position.set(x, 1.6, z); m.rotation.y = ry; m.receiveShadow = true; g.add(m); };
  wall(9, 0, .4, 0); wall(6, -3.7, 3.4, Math.PI / 2); wall(6, 3.7, 3.4, -Math.PI / 2);
  const ceil = new T.Mesh(new T.PlaneGeometry(9, 7), std({ color: 0x1a1b1d })); ceil.rotation.x = Math.PI / 2; ceil.position.set(0, 3.2, 3.4); g.add(ceil);

  // ---- one-way mirror with a steel frame, a stencil above it
  const mt = tex(512, 256, (x, w, h) => {
    const gr = x.createLinearGradient(0, 0, w, h); gr.addColorStop(0, '#1c2328'); gr.addColorStop(.5, '#0b0f12'); gr.addColorStop(1, '#141a1e'); x.fillStyle = gr; x.fillRect(0, 0, w, h);
    x.globalAlpha = .07; x.fillStyle = '#cfe3ff'; for (const [a, b] of [[60, 50], [150, 26], [330, 70], [400, 20]]) { x.beginPath(); x.moveTo(a, 0); x.lineTo(a + b, 0); x.lineTo(a + b - 140, h); x.lineTo(a - 140, h); x.fill(); }
  });
  const mirror = new T.Mesh(new T.PlaneGeometry(3.0, 1.25), new T.MeshStandardMaterial({ map: mt, roughness: .12, metalness: .55 })); mirror.position.set(-.2, 1.62, .42); g.add(mirror);
  const steel = std({ color: 0x55595d, metalness: .6, roughness: .45 });
  box(3.16, .08, .06, steel, -.2, 2.28, .44); box(3.16, .08, .06, steel, -.2, .96, .44); box(.08, 1.4, .06, steel, -1.78, 1.62, .44); box(.08, 1.4, .06, steel, 1.38, 1.62, .44);
  const st = tex(512, 64, (x, w, h) => { x.fillStyle = 'rgba(0,0,0,0)'; x.fillRect(0, 0, w, h); x.font = 'bold 44px Impact, Arial Narrow, sans-serif'; x.fillStyle = 'rgba(225,220,205,.72)'; x.textAlign = 'center'; x.fillText('INTERROGATION  02', w / 2, 48); });
  const sign = new T.Mesh(new T.PlaneGeometry(1.8, .22), new T.MeshStandardMaterial({ map: st, transparent: true, roughness: .9 })); sign.position.set(-.2, 2.55, .42); g.add(sign);

  // ---- steel table + chairs (one knocked over)
  const tbl = std({ color: 0x7a7f82, metalness: .55, roughness: .4 });
  box(1.5, .05, .78, tbl, -2.25, .76, 1.35); for (const [dx, dz] of [[-.68, -.33], [.68, -.33], [-.68, .33], [.68, .33]]) box(.045, .74, .045, tbl, -2.25 + dx, .37, 1.35 + dz);
  const folder = new T.Mesh(new T.BoxGeometry(.32, .012, .24), std({ color: 0xc9a86a })); folder.position.set(-2.05, .79, 1.3); folder.rotation.y = .3; g.add(folder);
  const chair = (x, z, ry, tip) => { const c = new T.Group(); const p = (w, h, d, px, py, pz) => { const b = new T.Mesh(new T.BoxGeometry(w, h, d), tbl); b.position.set(px, py, pz); b.castShadow = true; c.add(b); };
    p(.44, .04, .42, 0, .46, 0); p(.44, .42, .035, 0, .7, -.2); for (const [a, b] of [[-.2, -.19], [.2, -.19], [-.2, .19], [.2, .19]]) p(.035, .46, .035, a, .23, b);
    c.position.set(x, 0, z); c.rotation.y = ry; if (tip) { c.rotation.z = Math.PI / 2 - .05; c.position.y = .22; } g.add(c); };
  chair(-2.25, .75, 0, false); chair(2.5, 1.9, .7, true);

  // ---- the lamp: one bare bulb on a long cord, hanging just above the suspect's head; a big soft glow around it
  const top = new T.Vector3(0, 3.2, 3.5), cord = .92, aim = new T.Vector3(0, 1.45, 3.0);
  const pend = new T.Group(); pend.position.copy(top); g.add(pend);                                             // swings a little from the ceiling
  const cable = new T.Mesh(new T.CylinderGeometry(.006, .006, cord), std({ color: 0x111111 })); cable.position.y = -cord / 2; pend.add(cable);
  const sock = new T.Mesh(new T.CylinderGeometry(.028, .024, .07, 12), std({ color: 0x2a2620, metalness: .6, roughness: .5 })); sock.position.y = -cord - .03; pend.add(sock);
  const bulb = new T.Mesh(new T.SphereGeometry(.055, 18, 14), new T.MeshStandardMaterial({ color: 0xffffff, emissive: 0xfff1cc, emissiveIntensity: 8 })); bulb.scale.set(1, 1.3, 1); bulb.position.y = -cord - .11; pend.add(bulb);
  const halo = (size, op, stop) => { const t = tex(128, 128, (x, w, h) => { const gr = x.createRadialGradient(64, 64, 0, 64, 64, 64); gr.addColorStop(0, `rgba(255,248,225,1)`); gr.addColorStop(stop, `rgba(255,226,160,.35)`); gr.addColorStop(1, 'rgba(255,200,120,0)'); x.fillStyle = gr; x.fillRect(0, 0, w, h); });
    const s = new T.Sprite(new T.SpriteMaterial({ map: t, color: 0xffffff, transparent: true, opacity: op, blending: T.AdditiveBlending, depthWrite: false, fog: false })); s.scale.set(size, size, 1); s.position.copy(bulb.position); pend.add(s); return s; };
  const glowA = halo(.5, 1, .25), glowB = halo(2.6, .9, .12), glowC = halo(5.5, .22, .05);
  const bulbW = new T.Vector3();
  const spot = new T.SpotLight(0xffeccc, 9, 9, .62, .7, 1.5); spot.castShadow = true; spot.shadow.mapSize.set(1024, 1024); spot.shadow.bias = -.0006; spot.shadow.normalBias = .02; spot.target.position.copy(aim); g.add(spot, spot.target);
  const room = new T.PointLight(0xffd9a0, 3.2, 6.5, 1.7); g.add(room);                                            // the same bulb lighting the walls and floor around it
  const fill = new T.PointLight(0x7d95b8, 2.6, 7, 1.6); fill.position.set(2.6, 2.4, 1.2); g.add(fill);                     // cold light leaking from behind the mirror side
  const back = new T.PointLight(0xffe2b0, 1.2, 4, 1.8); back.position.set(-2.2, 2.0, 1.5); g.add(back);

  let tt = 0, flick = 0;
  const update = dt => {
    tt += dt;
    pend.rotation.z = Math.sin(tt * 1.1) * .035; pend.rotation.x = Math.sin(tt * .8 + 1) * .02;
    pend.updateMatrixWorld(true); bulb.getWorldPosition(bulbW); spot.position.copy(bulbW); spot.position.y += .8; spot.position.z += .55; room.position.copy(bulbW).y += .8;   // the lights sit above and in front of the bulb: right at it, half a metre over the head, they burnt the hair and face white
    if (flick <= 0 && Math.random() < dt * .25) flick = .12 + Math.random() * .2;                                          // the old bulb stutters now and then
    const f = flick > 0 ? (Math.random() < .5 ? .35 : 1) : 1; flick -= dt; const hum = 1 + Math.sin(tt * 23) * .015;
    spot.intensity = 9 * f * hum; room.intensity = 1.95 * f * hum; bulb.material.emissiveIntensity = 8 * f; glowA.material.opacity = f; glowB.material.opacity = .9 * f; glowC.material.opacity = .22 * f;
  };
  return { group: g, spot, update };
}

// mugshot name board: chalk-white letters on a black felt board, held at the fists
export function makeBoard(name, style, no) {
  const t = tex(512, 300, (x, w, h) => {
    x.fillStyle = '#121314'; x.fillRect(0, 0, w, h);
    x.strokeStyle = '#d9d4c4'; x.lineWidth = 6; x.strokeRect(10, 10, w - 20, h - 20); x.lineWidth = 2; x.strokeRect(20, 20, w - 40, h - 40);
    x.fillStyle = '#e8e3d2'; x.textAlign = 'center'; x.font = 'bold 30px "Courier New", monospace'; x.fillText('GIRLSTA  POLICE  DEPT.', w / 2, 62);
    let fs = 96; x.font = `bold ${fs}px Impact, "Arial Narrow", sans-serif`; while (x.measureText(name.toUpperCase()).width > w - 70) x.font = `bold ${fs -= 4}px Impact, "Arial Narrow", sans-serif`;
    x.fillText(name.toUpperCase(), w / 2, 160);
    x.font = 'bold 28px "Courier New", monospace'; x.fillText(`#${String(no).padStart(3, '0')}-${(no * 7919 % 9000 + 1000)}`, w / 2, 208); x.fillText(`${style}   12-19-26`, w / 2, 248);
    x.globalAlpha = .08; for (let i = 0; i < 900; i++) { x.fillStyle = Math.random() < .5 ? '#fff' : '#000'; x.fillRect(Math.random() * w, Math.random() * h, 2, 2); }
  });
  const g = new T.Group(), m = new T.Mesh(new T.BoxGeometry(.44, .26, .012), [0, 1, 2, 3].map(() => new T.MeshStandardMaterial({ color: 0x0c0c0d, roughness: .8 })).concat([new T.MeshStandardMaterial({ map: t, color: 0xa8a8a8, roughness: .85 }), new T.MeshStandardMaterial({ color: 0x18181a, roughness: .8 })]));
  m.castShadow = true; g.add(m); g.visible = false; return g;
}
