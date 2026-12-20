// Practical lights for the dark maps. The map walls are baked (unlit), so a lamp here is a glowing fixture plus a soft additive
// pool on the floor; a few point lights tint the fighters as they walk under them. Plus the fight highlight: a spot from above
// that follows the fight and a warm pool under the fighters' feet.
import * as T from 'three';

const tex = (() => { const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d'), r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(.3, 'rgba(255,255,255,.5)'); r.addColorStop(.65, 'rgba(255,255,255,.12)'); r.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = r; g.fillRect(0, 0, 64, 64);
  const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; return t; })();
const addMat = (color, opacity) => new T.MeshBasicMaterial({ map: tex, color, transparent: true, opacity, blending: T.AdditiveBlending, depthWrite: false, fog: false, toneMapped: false });
const solid = color => new T.MeshBasicMaterial({ color, fog: false, toneMapped: false });
const PLANE = new T.PlaneGeometry(1, 1);

class Lamps {
  constructor() { this.g = new T.Group(); this.glow = []; this.lights = []; this.t = 0; }
  // glowing sprite-like quad facing the camera's general direction (+z)
  halo(x, y, z, w, h, color, op) { const m = new T.Mesh(PLANE, addMat(color, op)); m.position.set(x, y, z); m.scale.set(w, h, 1); m.renderOrder = 4; this.g.add(m); this.glow.push({ m, op }); return m; }
  pool(x, z, r, color, op, y = .015) { const m = new T.Mesh(PLANE, addMat(color, op)); m.rotation.x = -Math.PI / 2; m.position.set(x, y, z); m.scale.set(r * 2, r * 2, 1); m.renderOrder = 3; this.g.add(m); this.glow.push({ m, op }); return m; }
  point(x, y, z, color, i, d) { const l = new T.PointLight(color, i, d, 2); l.position.set(x, y, z); this.g.add(l); this.lights.push({ l, i }); return l; }
  box(x, y, z, sx, sy, sz, mat) { const m = new T.Mesh(new T.BoxGeometry(sx, sy, sz), mat); m.position.set(x, y, z); this.g.add(m); return m; }
  // a fluorescent tube hanging under the ceiling
  tube(x, y, z, len, color, flick = false) { const housing = this.box(x, y + .05, z, len + .1, .05, .16, solid(0x1a1c1e)), tb = this.box(x, y, z, len, .045, .07, solid(color)); const h = this.halo(x, y, z + .05, len * 1.7, .8, color, .55);
    this.pool(x, z + .4, len * .95, color, .16); this.point(x, y - .2, z + .3, color, 9, 7); if (flick) this.flick = { tb, h, c: new T.Color(color) }; return h; }
  // a bare bulb on a cord
  bulb(x, y, z, top, color) { this.box(x, (y + top) / 2, z, .012, top - y, .012, solid(0x0b0b0b)); this.box(x, y + .07, z, .16, .08, .16, solid(0x202020)); const b = new T.Mesh(new T.SphereGeometry(.06, 10, 8), solid(color)); b.position.set(x, y, z); this.g.add(b);
    this.halo(x, y, z + .05, 1.1, 1.1, color, .6); this.pool(x, z, 2.1, color, .2); this.point(x, y - .1, z, color, 14, 9); }
  // a caged work lamp on a wall
  cage(x, y, z, color) { this.box(x, y, z - .06, .26, .3, .12, solid(0x161616)); this.box(x, y, z + .02, .17, .2, .06, solid(color)); this.halo(x, y, z + .1, 1.6, 1.6, color, .6); this.halo(x, y - 1.4, z + .05, 1.6, 2.6, color, .1); this.pool(x, z + 1.4, 2.0, color, .17); this.point(x, y, z + .8, color, 16, 10); }
  tick(dt, k) { this.t += dt; const f = this.flick; let fk = 1; if (f) { const s = (this.t % 7.3); fk = s > 6.6 ? (Math.sin(this.t * 61) > .2 ? 1 : .15) : 1; f.tb.material.color.copy(f.c).multiplyScalar(fk); f.h.material.opacity = .55 * fk * k; }
    for (const q of this.glow) if (q.m !== f?.h) q.m.material.opacity = q.op * k; for (const q of this.lights) q.l.intensity = q.i * k; }
}

export function makeLamps(maps) {
  const L = {};
  // station: a row of tubes under the platform ceiling, one of them on its way out
  let a = L.subway = new Lamps(); for (const x of [-8, -4, 0, 4, 8]) a.tube(x, 3.2, 1.7, 1.3, 0xdff4ff, x === 4);
  // sewer: sodium work lamps caged on the pit wall
  a = L.sewer = new Lamps(); for (const x of [-6.5, 0, 6.5]) a.cage(x, 2.6, -1.02, 0xffa040);
  // train car: ceiling strips (the baked glow strip stays bright too)
  a = L.train = new Lamps(); for (const x of [-6, -2, 2, 6]) a.tube(x, 2.24, 3.5, 1.6, 0xeaf6ff);
  // loft: bare bulbs over the floor
  a = L.camp = new Lamps(); for (const [x, z] of [[-5.5, 2.2], [0, 1.6], [5.5, 2.2]]) a.bulb(x, 3.05, z, 6.9, 0xffc27a);
  // church already has its own candles, shafts and halos
  L.church = new Lamps();
  for (const k in L) maps[k].scene.add(L[k].g);
  return L;
}

// the fight highlight: a soft spot from above and a warm pool under the fighters
export function makeHighlight(S) {
  const spot = new T.SpotLight(0xfff1dc, 55, 16, .55, .85, 2), pool = new T.Mesh(PLANE, addMat(0xffe6c2, .24)); spot.position.set(0, 6.5, 4.5); S.add(spot, spot.target);
  pool.rotation.x = -Math.PI / 2; pool.renderOrder = 3; S.add(pool); let on = 0;
  return { tick(dt, want, mid, span, y = .02) { on += ((want ? 1 : 0) - on) * Math.min(1, dt * 4); spot.intensity = 55 * on; spot.visible = pool.visible = on > .01; pool.material.opacity = .24 * on;
    spot.target.position.set(mid.x, 1, mid.z); spot.position.set(mid.x, 6.5, mid.z + 1.2); const r = 1.7 + span * .45; pool.scale.set(r * 2, r * 2, 1); pool.position.set(mid.x, y, mid.z); } };
}

// the fighter spotlights: warm overhead lamps like a cage-fight bulb. No visible beam, just a golden pool on the floor under every
// fighter, and real lamps (lit from high behind-right, so a hard shadow falls forward-left) on the most important ones: the player
// first, then player 2 / the closest brawlers. Lights never get added or removed (that would recompile every shader): a fixed set of
// slots fades out from one fighter and back in on the next.
const C = 0xffc46e, OFF = new T.Vector3(1.6, 9, -1.8), LITN = 6, SHADOWN = 3;
export function makePlayerSpot(S) {
  const slots = [...Array(LITN)].map((_, i) => { const l = new T.SpotLight(C, 0, OFF.y + 8, .42, .55, 1.4);
    if (i < SHADOWN) { l.castShadow = true; const s = l.shadow; s.mapSize.set(i ? 1024 : 2048, i ? 1024 : 2048); s.bias = -.0004; s.normalBias = .015; s.camera.near = 2; s.camera.far = OFF.y + 8; }
    S.add(l, l.target); return { l, f: null, on: 0, at: new T.Vector3() }; });
  const mk = (r, op) => { const m = new T.Mesh(PLANE, addMat(C, op)); m.rotation.x = -Math.PI / 2; m.scale.set(r * 2, r * 2, 1); m.renderOrder = 3; m.visible = false; S.add(m); return { m, op }; };
  const pools = new Map(); let t = 0;   // fighter -> { wash, core, on, at }
  const poolOf = f => { let p = pools.get(f); if (!p) pools.set(f, p = { wash: mk(2.6, .1), core: mk(1.6, .2), on: 0, at: f.p.clone() }); return p; };
  // list: fighters to light, most important first. big: the 1-2 headline fighters get the wider, brighter pool
  return { tick(dt, list, want, k = 1, y = .025) { t += dt; const fl = 1 + Math.sin(t * 1.7) * .02 + Math.sin(t * 5.3) * .01, a = Math.min(1, dt * 4), go = want ? list : [];
    const top = go.slice(0, LITN), head = new Set(go.slice(0, 2));
    // lamp slots: keep a slot on its fighter while it stays in the top set, fade the rest out, hand faded slots to new fighters
    for (const s of slots) { if (s.f && !top.includes(s.f)) s.dead = true; s.on += ((s.f && !s.dead ? 1 : 0) - s.on) * a; if (s.dead && s.on < .02) { s.f = null; s.dead = false; s.on = 0; } }
    for (const f of top) if (!slots.some(s => s.f === f)) { const s = slots.find(s => !s.f) ; if (s) { s.f = f; s.dead = false; s.on = 0; s.at.copy(f.p); } }
    for (const [i, s] of slots.entries()) { const l = s.l; if (!s.f) { l.intensity = 0; continue; } s.at.lerp(s.f.p, Math.min(1, dt * 6));
      l.intensity = (i === 0 || head.has(s.f) ? 140 : 95) * s.on * k * fl; l.position.set(s.at.x + OFF.x, OFF.y, s.at.z + OFF.z); l.target.position.set(s.at.x, .6, s.at.z); }
    // floor pools: one per fighter, fading in and out
    const live = new Set(go); for (const f of go) poolOf(f);
    for (const [f, p] of pools) { p.on += ((live.has(f) ? 1 : 0) - p.on) * a; const v = p.on > .01; p.wash.m.visible = p.core.m.visible = v; if (!v) continue; p.at.lerp(f.p, Math.min(1, dt * 6));
      const big = head.has(f) ? 1 : .8, o = p.on * k * fl * (head.has(f) ? 1 : .75);
      p.wash.m.scale.set(2.6 * 2 * big, 2.6 * 2 * big, 1); p.wash.m.material.opacity = p.wash.op * o; p.wash.m.position.set(p.at.x + .25, y, p.at.z - .2);
      p.core.m.scale.set(1.6 * 2 * big, 1.6 * 2 * big, 1); p.core.m.material.opacity = p.core.op * o; p.core.m.position.set(p.at.x, y + .002, p.at.z); } } };
}
