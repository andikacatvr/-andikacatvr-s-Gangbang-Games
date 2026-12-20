// CPU opponent: plays through exactly the same inputs as a human
import { wrap } from './fighter.js';
const LV = [{ react: .16, think: .42, agg: .42, parry: .02, combo: .45, skill: .25 }, { react: .42, think: .26, agg: .62, parry: .06, combo: .75, skill: .5 }, { react: .72, think: .15, agg: .82, parry: .15, combo: .95, skill: .8 }], R = Math.random;
export class AI {
  constructor(level) { this.l = LV[level]; this.t = 0; this.plan = 'near'; this.hold = {}; this.side = 1; this.seen = null; this.chain = 0; }
  think(me, op, G, dt) {   // armed, Grab would throw the weapon away: mostly swing it instead
    const i = this.think0(me, op, G, dt); if (me.wpn && i.grab && !['hold', 'held'].includes(me.st) && op.st !== 'down') { i.grab = me.dist(op) > 2.4 && R() < .35; if (!i.grab) { if (R() < .35) i.heavy = true; else i.light = true; } } return i;
  }
  think0(me, op, G, dt) {
    const L = this.l, i = { mx: 0, mz: 0 }, d = me.dist(op), a = me.ang(op), f = [Math.sin(a), Math.cos(a)], s = [f[1], -f[0]], mv = (x, z) => { i.mx = f[0] * z + s[0] * x; i.mz = f[1] * z + s[1] * x; }; this.t -= dt; this.bl = (this.bl || 0) - dt; this.wait = (this.wait || 0) - dt;
    // react once to every attack that could reach
    if (op.st === 'atk' && this.seen !== op.cl + op.move + op.chain && d < 1.9) { this.seen = op.cl + op.move + op.chain; if (me.canAct() && R() < L.react) { if (op.move === 'grabTry') { if (R() < .5) i.light = true; else this.late = R() < L.parry * 2.5 ? Math.max(0, op.cl.hits[0].t / op.a.speed - op.a.t - .12) : 0, this.revG = true; } else if (R() < .22) i.dodge = true, mv(R() < .5 ? 1 : -1, 0); else { this.bl = .35 + R() * .3; this.late = R() < L.parry ? Math.max(0, op.cl.hits[0].t / op.a.speed - op.a.t - .09) : 0; } } } else if (op.st !== 'atk') this.seen = null;
    if (this.late > 0) { this.late -= dt; if (this.late <= 0 && this.revG) { this.revG = false; i.block = true; } return i; } this.revG = false; if (this.bl > 0) { i.block = true; return i; }
    if (me.st === 'held') { if (R() < dt * (3 + 7 * L.react)) i.light = true; return i; }
    if (me.st === 'pinned') { if (R() < dt * (5 + 7 * L.react)) i.light = true; return i; }        // kick out!
    if (me.st === 'down') { if (R() < dt * 4 * L.react) i.light = true; return i; }
    if (me.st === 'hold') { if (this.wait > 0) return i; this.wait = .30 + R() * .25; const danger = G.train.hitsTrack(me.p.x, 2.2), r = R(); if (me.mom >= 100) i.ulti = true; else if (me.p.z < 3.4 && (danger || r < .22)) { i.grab = true; i.mz = -1; } else if (r < .12) { i.grab = true; mv(0, 1); } else { i[r < .55 ? 'light' : 'heavy'] = true; const d = R(); if (d < .25) mv(0, 1); else if (d < .5) mv(0, -1); else if (d < .75) mv(R() < .5 ? 1 : -1, 0); } return i; }   // SmackDown: a weak or strong grapple, any direction
    if (me.st === 'atk' && me.kind === 'light') { if (me.landed && !me.told) { me.told = true; if (R() < L.combo) { const r = R(); if (me.chain >= 2 && r < .22) i.heavy = true; else if (me.chain >= 2 && r < .32 * L.skill && me.cd <= 0) i.skill = true; else i.light = true; } } return i; }
    if (!me.canAct()) return i; me.told = false;
    if (op.st === 'down' && !op.ko && !G.brawl) {                               // work him over on the floor, cover him when he's done
      const [tx, tz] = G.torso(op), dx = tx - me.p.x, dz = tz - me.p.z, l = Math.hypot(dx, dz) || 1;
      if (l > 1.1) { i.mx = dx / l; i.mz = dz / l; i.run = l > 3; return i; }
      if (this.wait <= 0) { this.wait = L.think * (.6 + R()); const f = op.hp / op.maxhp, r = R(); if (f < .55 && r < .25 + .5 * (1 - f) * L.agg) i.pin = true; else if (r < .55) i.light = true; else if (r < .8) i.heavy = true; else i.grab = true; } return i;
    }
    if (['down', 'air', 'track', 'getup', 'climb', 'pinned'].includes(op.st)) { if (op.st === 'air' && d < 3) mv(0, .6); else if (d < 2.0) mv(this.side * .5, -.8); else mv(this.side * .6, 0); return i; }
    if (op.st === 'thrown' && d < 3) { i.run = true; mv(0, 1); return i; }
    if (me.mom >= 100 && d < 2.2 && R() < dt * 3 * L.agg) { i.ulti = true; return i; }
    if (this.t <= 0) { this.t = L.think + R() * .3; const r = R(); this.plan = d > 3.2 ? (r < .45 ? 'run' : 'near') : r < L.agg ? 'near' : r < L.agg + .25 ? 'circle' : 'back'; if (R() < .3) this.side *= -1; this.seek = R() < .55; }
    const ww = this.seek && G.arms?.want(me, op); if (ww) { const dx = ww.c[0] - me.p.x, dz = ww.c[1] - me.p.z, l = Math.hypot(dx, dz) || 1; i.mx = dx / l; i.mz = dz / l; i.run = l > 2; return i; }   // go and get that bat
    if (d < 1.35 + (me.wpn ? me.wpn.k.reach * .8 : 0) && this.wait <= 0) { this.wait = L.think * (.7 + R()); const r = R(), vuln = ['dizzy', 'hit'].includes(op.st); if (op.st === 'dizzy' && r < .7) i.grab = true; else if (vuln || R() < L.agg) { if (op.st === 'block' && r < .6) i.grab = true; else if (r < .36) i.light = true; else if (r < .50) i.heavy = true; else if (r < .86) i.grab = true; else if (me.cd <= 0) i.skill = true; else i.light = true; } else if (r < .06 && d > 1.2) i.pin = true; return i; }
    if (d > 1.5 && d < 2.6 && me.cd <= 0 && R() < dt * 1.1 * L.skill) { i.skill = true; return i; }
    if (this.plan === 'run') { i.run = true; mv(0, 1); if (d < 1.9 && R() < dt * 9) i.heavy = true; } else if (this.plan === 'near') mv(this.side * .25, d > 1.05 ? 1 : 0); else if (this.plan === 'circle') mv(this.side, d > 2 ? .4 : 0); else mv(this.side * .4, d < 2.6 ? -1 : 0);
    if (me.p.z < 1.3) i.mz = Math.max(i.mz, .5);                                  // nobody likes standing next to the tracks
    return i;
  }
}
