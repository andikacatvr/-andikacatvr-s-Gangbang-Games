// The crowd is a rubber wall. Spectators standing on the floor (hooded NPCs + the cast members watching) push a fighter back softly when she
// walks into them, a hard core stops her from ever passing through, and when she keeps leaning in, runs in or gets thrown in, one of them
// grabs her, yanks her in and shoves her back toward her opponent: the fight stays one on one.
import { B, wrap } from './fighter.js';
const R = .95, CORE = .48, K = 60, DAMP = 7, LEAN = .32, CD = 2.4, YANK = .40, END = 1.05;
const SKIP = new Set(['pair', 'track', 'climb', 'held', 'hold', 'intro', 'win']), LINES = ['GET BACK IN THERE!', 'BACK IN THE RING!', 'NOT OUR FIGHT!', 'GO ON!'];
export class Crowd {
  constructor({ npcs, G, sfx }) { this.npcs = npcs; this.G = G; this.sfx = sfx; }
  bodies() {
    const G = this.G, out = [];
    for (const c of this.npcs) if (c.map === G.map && c.o.visible && c.o.position.y < .15) out.push({ x: c.o.position.x, z: c.o.position.z, n: c });
    for (const c of G.crowd || []) if (c.obj.visible && c.p.y < .15) out.push({ x: c.p.x, z: c.p.z, f: c });
    return out;
  }
  tick(dt, F) {
    if (!dt) return; const bs = this.bodies();
    for (const f of F) {
      if (f.cw && f.st !== 'crowd') f.cw = null;   // hit out of it by the opponent
      if (f.st === 'crowd') { this.carry(f, dt); continue; }
      const rb = f.rb || (f.rb = { x: 0, z: 0 }); let touch = false;
      if (!SKIP.has(f.st) && !f.ko && f.p.y > -.3) for (const b of bs) {
        let ex = f.p.x - b.x, ez = f.p.z - b.z; const d = Math.hypot(ex, ez); if (d >= R) continue; touch = true;
        if (d < 1e-4) { ex = 0; ez = 1; } else { ex /= d; ez /= d; }
        const pen = R - d; rb.x += ex * pen * K * dt; rb.z += ez * pen * K * dt;   // spring out
        if (d < CORE) { f.p.x = b.x + ex * CORE; f.p.z = b.z + ez * CORE; }   // never through
        const vin = -(f.v.x * ex + f.v.z * ez), ready = !((b.n || b.f).cwCd > 0) && !(f.cwCd > 0);
        if (f.st === 'free' && pen > .2) f.lean = (f.lean || 0) + dt;
        if (ready && (f.st === 'thrown' || (f.st === 'free' && (f.lean > LEAN || (vin > 3.2 && pen > .12))) || (f.st === 'dizzy' && pen > .25))) { this.grab(f, b, F, ex, ez); break; }
      }
      if (!touch) f.lean = Math.max(0, (f.lean || 0) - dt * 2);
      if (Math.abs(rb.x) + Math.abs(rb.z) > .01) { f.slide(rb.x * dt, rb.z * dt); const k = Math.exp(-dt * DAMP); rb.x *= k; rb.z *= k; }
      if (f.cwCd > 0) f.cwCd -= dt;
    }
    for (const b of bs) { const c = b.n || b.f; if (c.cwCd > 0) c.cwCd -= dt; }
  }
  grab(f, b, F, ex, ez) {
    const o = F.find(q => q !== f); let dx = ex, dz = ez;
    if (o) { const ox = o.p.x - f.p.x, oz = o.p.z - f.p.z, l = Math.hypot(ox, oz) || 1; dx = ex * .55 + ox / l * .45; dz = ez * .55 + oz / l * .45; }
    let l = Math.hypot(dx, dz); if (l < .2) { dx = ex; dz = ez; l = 1; } dx /= l; dz /= l;
    f.go('crowd', 'held', { fade: .07 }); f.v.set(0, 0, 0); f.kb = null; f.rb.x = f.rb.z = 0; f.lean = 0; f.hitWall = false; f.cwCd = 1.6;
    f.cw = { bx: b.x, bz: b.z, nx: ex, nz: ez, dx, dz, t: 0, pushed: false, v: 0 };
    const g = b.n || b.f, yaw = Math.atan2(f.p.x - b.x, f.p.z - b.z); g.cwCd = CD;
    if (b.n) { b.n.busy = 1.15; b.n.yaw = yaw; b.n.a.play('shove', { fade: .1 }); } else { b.f.cwBusy = .8; b.f.yaw = yaw; b.f.a.play('shove', { fade: .1 }); }
    this.sfx('grab'); if (Math.random() < .45) this.G.shout(f, LINES[Math.floor(Math.random() * LINES.length)]);
  }
  carry(f, dt) {
    const g = f.cw; if (!g) return f.free(.2); g.t += dt;
    if (g.t < YANK) {   // yanked in toward the grabber, facing her
      const k = 1 - Math.exp(-dt * 9), tx = g.bx + g.nx * .62, tz = g.bz + g.nz * .62; f.slide((tx - f.p.x) * k, (tz - f.p.z) * k);
      f.yaw = wrap(f.yaw + wrap(Math.atan2(g.bx - f.p.x, g.bz - f.p.z) - f.yaw) * Math.min(1, dt * 14)); return;
    }
    if (!g.pushed) { g.pushed = true; g.v = 5.4; f.runYaw = f.yaw = Math.atan2(g.dx, g.dz); f.a.play('stumble', { fade: .08 }); this.sfx('whooshBig'); }
    f.slide(g.dx * g.v * dt, g.dz * g.v * dt); g.v *= Math.exp(-dt * 3.4);
    if (g.t > END) { f.cw = null; f.free(.22); }
  }
}
