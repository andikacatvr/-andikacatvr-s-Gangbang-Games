// Fighter = state machine + root motion. Nothing here touches the DOM or the camera; results go out through `G` (the match).
import * as T from 'three'; import { Animator, rootAt } from './anim.js';
export const INFO = {
  Kristin: { style: 'STREET FIGHTING', skill: 'Dirty Rush', ulti: 'CONCRETE JUSTICE', desc: 'All-rounder. Shoulder charge, elbows, then wild street haymakers.', hp: 120, pow: 1.0, spd: 1.0, color: 0x5d8dff, bars: [3, 3, 4] },
  Sherlyn: { style: 'WRESTLING', skill: 'Lariat', ulti: 'TIMBER SPIN', desc: 'Slow but tough. Once she grabs you, you hit the floor.', hp: 138, pow: 1.1, spd: .90, color: 0xff6a5a, bars: [5, 5, 2] },
  Brittany: { style: 'KICKBOXING', skill: 'Hurricane Kick', ulti: 'BLACKOUT', desc: 'Longest reach. Spinning kicks that knock you down.', hp: 114, pow: 1.08, spd: 1.04, color: 0xb56bff, bars: [4, 2, 4] },
  Ruth: { style: 'BOXING', skill: 'Ghost Step', ulti: '12TH ROUND', desc: 'Fastest of all. Slips the punch, then makes you pay.', hp: 104, pow: .74, spd: 1.08, color: 0xff3030, bars: [3, 2, 5] },
  Jini: { style: 'SMOKER STREET', skill: 'Ash Flick', ulti: 'LAST DRAG', desc: 'Cool as smoke. Boot kicks, cigarette burns, hot ash to the eyes.', hp: 116, pow: 1.0, spd: 1.02, color: 0x8fe3cf, bars: [3, 3, 4], cig: [-.263, .814, .056] },
  Tifa: { style: 'PUNK KICKS', skill: 'Black Boot', ulti: 'NIGHT CROW', desc: 'Goth punk in fur and boots. Knees in the clinch, a boot to the chest.', hp: 112, pow: 1.04, spd: 1.05, color: 0xff5fa8, bars: [4, 3, 4] },
  Nina: { style: 'CAPOEIRA', skill: 'Meia Lua', ulti: 'RODA FINAL', desc: 'Never stands still. Sweeps your legs, then spins a heel through your jaw.', hp: 120, pow: 1.06, spd: 1.04, color: 0xffb347, bars: [3, 3, 4] },
  Cindy: { style: 'KRAV MAGA', skill: 'Red Line', ulti: 'RED ALERT', desc: 'Red leather, no wasted moves. Palm, elbow, knee, then the sneaker through your chest.', hp: 108, pow: .94, spd: 1.03, color: 0xe0405a, bars: [4, 3, 4] },
  Roxxane: { style: 'MUAY THAI', skill: 'Eight Limbs', ulti: 'LAST ROUND', desc: 'Fists, elbows, knees and shins. She clinches you, then the round kick lands like a bat.', hp: 114, pow: 1.0, spd: 1.02, color: 0xc8823c, bars: [4, 3, 3] } ,
  Louisa: { style: 'WING CHUN', skill: 'Thorn Chain', ulti: 'BLACK HIBISCUS', desc: 'Sweet smile, rock-chick heart. Chain punches down the centre line, then both palms put you on the floor.', hp: 106, pow: .92, spd: 1.05, color: 0xb03070, bars: [3, 3, 5] }
};
export const B = { x: 9.3, z0: .32, z1: 6.75, cols: [[-7, .95], [7, .95]], cr: .52, edge: .05, camX: 12.5 };   // walkable area of the current map (main.js setMap swaps it)
const TAU = Math.PI * 2, wrap = a => ((a + Math.PI) % TAU + TAU) % TAU - Math.PI, clamp = (x, a, b) => Math.min(b, Math.max(a, x)); export { wrap, clamp };
const DOWN = new Set(['knockdown', 'launch', 'spinout']), V = new T.Vector3(), V2 = new T.Vector3();
export class Fighter {
  constructor(name, gltf, clips, fx, info) {
    this.name = name; this.i = info || INFO[name]; this.obj = gltf.scene; this.c = clips; this.a = new Animator(gltf.scene, clips); this.p = new T.Vector3(); this.yaw = 0; this.ry = 0; this.v = new T.Vector3(); this.tr = fx.trail(this.i.color); this.prev = {}; this.lim = null; this.reset(0, 2, 0); this.inp = {}; this.buf = null; this.maxhp = this.i.hp;
    if (this.i.cig) {                                                            // the cigarette rides on the right index finger: the bind pose has identity bone rotations, so a plain offset is enough
      gltf.scene.updateMatrixWorld(true); this.cigB = gltf.scene.getObjectByName('Fingers1_R'); this.cigO = new T.Vector3(...this.i.cig).sub(this.cigB.getWorldPosition(new T.Vector3())); this.cigTip = new T.Vector3(); this.head = gltf.scene.getObjectByName('Head');
      this.ember = new T.Sprite(new T.SpriteMaterial({ map: fx.tex.glow, color: 0xff5a18, blending: T.AdditiveBlending, transparent: true, depthWrite: false })); fx.s.add(this.ember); this.smT = 0; this.smC = null;
    }
    this.tip = {}; for (const s of ['_L', '_R']) { this.tip['h' + s] = [gltf.scene.getObjectByName('LowerArm' + s), gltf.scene.getObjectByName('Fingers1' + s)]; this.tip['f' + s] = [gltf.scene.getObjectByName('LowerLeg' + s), gltf.scene.getObjectByName('Toes' + s)]; }
  }
  reset(x, z, yaw) { this.maxhp = this.i.hp; this.p.set(x, 0, z); this.yaw = yaw; this.ry = 0; this.v.set(0, 0, 0); this.hp = this.i.hp; this.ghost = this.hp; this.guard = 1; this.st = 'free'; this.inv = 0; this.cd = 0; this.combo = 0; this.comboT = 0; this.chain = 0; this.t = 0; this.buf = null; this.ko = false; this.blockT = 9; this.holdN = 0; this.vy = 0; this.shake = 0; this.warp = 0; this.a.locomotion(.01); }
  get fwd() { return V.set(Math.sin(this.yaw), 0, Math.cos(this.yaw)); }
  get busy() { return this.st !== 'free' && this.st !== 'block'; }
  get hittable() { return !this.ko && this.inv <= 0 && !['down', 'getup', 'pair', 'track', 'climb', 'air', 'intro', 'win'].includes(this.st); }
  dist(o) { return Math.hypot(o.p.x - this.p.x, o.p.z - this.p.z); }
  ang(o) { return Math.atan2(o.p.x - this.p.x, o.p.z - this.p.z); }
  go(st, clip, o = {}) { this.st = st; this.t = 0; this.ry = 0; this.hitI = 0; this.ev = false; this.lastR = [0, 0, 0]; this.warp = 0; this.cl = this.a.play(clip, o); return this.cl; }
  free(f = .16) { this.st = 'free'; this.ry = 0; this.chain = 0; this.a.locomotion(f); }

  // ---------------------------------------------------------------- starting things
  attack(name, o, G, kind = 'light') {
    const c = this.go('atk', name, { fade: kind === 'light' ? .055 : .09, speed: kind === 'light' ? this.i.spd : (1 + this.i.spd) / 2 }); this.kind = kind; this.move = name; this.yaw = wrap(this.yaw + this.ry); const h = c.hits[0], d = this.dist(o), ang = Math.abs(wrap(this.ang(o) - this.yaw)); this.aim = d < (kind === 'light' ? 2.1 : 3.2) && (ang < 1.9 || d < 1.4);
    const want = h.want ?? (h.fx === 'kick' ? .86 : .74), adv = rootAt(c, h.t)[1]; this.warp = this.aim ? clamp(d - want - adv, -adv - .1, kind === 'light' ? .42 : .62) / h.t : 0; G.sound(kind === 'light' ? 'whoosh' : 'whooshBig'); if (name === 'skill') { this.cd = 7; G.shout(this, this.i.skill); } }
  canAct() { return this.st === 'free' || this.st === 'block' || (this.st === 'atk' && this.a.t >= this.cl.cancel + (this.kind === 'light' && !this.landed ? .07 : 0)) || (['hit', 'dodge'].includes(this.st) && this.a.t >= this.cl.cancel); }
  control(inp, o, G, dt) {
    this.inp = inp; const B1 = ['ulti', 'skill', 'grab', 'heavy', 'light', 'dodge'].find(k => inp[k]); if (B1) this.buf = { k: B1, t: .26 }; else if (this.buf && (this.buf.t -= dt) <= 0) this.buf = null; if (inp.block && !this.wasBlock) this.blockT = 0; else this.blockT += dt; this.wasBlock = inp.block;
    if (this.st === 'hold') return this.holdControl(inp, o, G);
    if (this.st === 'held' && B1) this.mash = (this.mash || 0) + 1;
    const b = this.buf?.k;
    if (b === 'ulti' && this.mom >= 100 && this.canAct() && this.dist(o) < 2.6 && o.hittable && o.st !== 'held') { this.buf = null; return G.pair(this, o, 'ulti'); }
    if (this.canAct() && b) {
      this.buf = null; const run = this.st === 'free' && Math.hypot(this.v.x, this.v.z) > 2.9, ch = this.st === 'atk' && this.kind === 'light' ? this.chain : 0; this.landed = false;
      if (b === 'skill' && this.cd <= 0) return this.attack('skill', o, G, 'skill');
      if (b === 'dodge') { const m = Math.hypot(inp.mx, inp.mz); let n = 'dodgeB'; if (m > .3) { const r = wrap(Math.atan2(inp.mx, inp.mz) - this.yaw); if (Math.abs(r) > .7 && Math.abs(r) < 2.4) n = r > 0 ? 'dodgeL' : 'dodgeR'; } this.go('dodge', n, { fade: .05 }); this.inv = .26; G.sound('whoosh'); return; }
      if (b === 'grab') { const A = G.arms; if (A && this.wpn) return A.toss(this); const w = A && A.near(this); if (w && !(o.hittable && this.dist(o) < 1.25)) return A.pick(this, w); this.attack('grabTry', o, G, 'grab'); return; }   // Grab: pick up / throw a weapon, else grab
      if ((b === 'light' || b === 'heavy') && run) return this.attack('runAtk', o, G, 'heavy');
      if (this.wpn && (b === 'light' || b === 'heavy')) { const n = b === 'heavy' ? 'wpnH' : 'wpn' + (ch % 3 + 1); this.attack(n, o, G, b); this.a.speed *= this.wpn.k.spd; if (b === 'light') this.chain = ch % 3 + 1; return; }   // armed: weapon swings
      if (b === 'heavy') return this.attack('heavy', o, G, 'heavy');
      if (b === 'light') { const n = ch % 4 + 1; this.attack('light' + n, o, G); this.chain = n; return; }
    }
    if (inp.block && (this.st === 'free' || (this.st === 'atk' && this.a.t >= this.cl.cancel))) { this.st = 'block'; this.a.play('block', { fade: .07 }); this.v.set(0, 0, 0); }
    if (this.st === 'block' && !inp.block && !(this.a.clip.name === 'blockHit' && !this.a.done)) this.free(.12);
    if (this.st === 'atk' && this.a.t >= this.cl.cancel && Math.hypot(inp.mx, inp.mz) > .3) this.free(.18);
  }
  holdControl(inp, o, G) {
    const b = this.buf?.k, idle = this.a.clip.name === 'hold' || this.a.t >= this.cl.cancel; if (!idle || !b) return;
    if (b === 'ulti' && this.mom >= 100) { this.buf = null; return G.pair(this, o, 'ulti'); }
    if (b === 'light' && this.holdN < 3) { this.buf = null; this.holdN++; this.cl = this.a.play('holdHit', { fade: .06 }); this.hitI = 0; this.ev = false; G.sound('whoosh'); return; }
    if (b === 'heavy' || b === 'light' || b === 'skill') { this.buf = null; return G.pair(this, o, 'throw'); }
    if (b === 'grab' || b === 'dodge') { this.buf = null; this.throwYaw = Math.hypot(inp.mx, inp.mz) > .3 ? Math.atan2(inp.mx, inp.mz) : this.yaw; this.go('shove', 'shove', { fade: .08 }); }
  }

  // ---------------------------------------------------------------- receiving
  hurt(d, G) { if (this.ko) return; this.hp = Math.max(0, this.hp - d); this.ghostT = .45; }
  take(h, by, G) {
    const heavy = h.fx !== 'punch', face = Math.abs(wrap(this.ang(by) - this.yaw)) < 1.5, arm = this.st === 'atk' && this.cl.armor && this.a.t > this.cl.armor[0] && this.a.t < this.cl.armor[1];
    if (this.st === 'block' && face) {
      if (this.blockT < .17 && by.st === 'atk') { G.parry(this, by); return 'parry'; }
      this.guard -= h.dmg * (heavy ? .030 : .016); this.hurt(h.dmg * .12, G); this.cl = this.a.play('blockHit', { fade: .03 }); this.push(by, h.push + .15); if (this.guard <= 0) { this.guard = 1; this.dizzy(1.7); G.shout(this, 'GUARD BREAK!'); return 'break'; } return 'block';
    }
    this.hurt(h.dmg * by.i.pow, G); this.yaw = this.ang(by); if (this.hp <= 0) { this.ko = true; G.ko(this, by); this.go('air', h.fx === 'punch' ? 'knockdown' : 'launch', { fade: .04 }); return 'hit'; }
    if (arm) return 'hit';
    if (h.react === 'dizzy') this.dizzy(1.9); else if (DOWN.has(h.react)) this.go('air', h.react, { fade: .04 }); else {
      let n = { head: 'hitHead', headL: 'hitHeadL', body: 'hitBody', low: 'hitLow', up: 'hitUp', stagger: 'stagger' }[h.react]; const again = this.st === 'hit' && this.lastHit === n;
      if (again && n === 'hitHead') n = 'hitHeadL'; else if (again && n === 'hitHeadL') n = 'hitHead';
      const big = n !== 'stagger' && (h.dmg >= 8 || by.chain >= 3 || (this.st === 'hit' && this.combo === 0 && by.combo >= 3)); this.lastHit = n; this.go('hit', big && this.c[n + 'H'] ? n + 'H' : n, { fade: .03 }); this.push(by, h.push * (big ? .6 : 1));
    } return 'hit';
  }
  push(by, d) { const a = by.ang(this); this.kb = { x: Math.sin(a) * d / .16, z: Math.cos(a) * d / .16, t: .16 }; }
  dizzy(t) { this.go('dizzy', 'dizzy', { fade: .12 }); this.dz = t; }

  // ---------------------------------------------------------------- every frame
  update(dt, o, G) {
    this.t += dt; this.inv -= dt; this.cd -= dt; this.guard = Math.min(1, this.guard + dt * (this.st === 'block' ? .02 : .10)); if ((this.ghostT -= dt) < 0) this.ghost += (this.hp - this.ghost) * Math.min(1, dt * 5); if ((this.comboT -= dt) < 0) this.combo = 0; this.shake = Math.max(0, this.shake - dt * 5);
    const c = this.a.clip, pt = this.a.t, inp = this.inp;
    if (this.st === 'free') {
      const m = Math.hypot(inp.mx || 0, inp.mz || 0), d = this.dist(o), run = inp.run && m > .3, sp = (run ? 4.5 : 1.95) * this.i.spd * (G.wade || 1), k = 1 - Math.exp(-dt * (m > .1 ? 11 : 14)), n = m > 1 ? 1 / m : 1; this.v.x += ((inp.mx || 0) * n * sp - this.v.x) * k; this.v.z += ((inp.mz || 0) * n * sp - this.v.z) * k;
      const want = run ? Math.atan2(this.v.x, this.v.z) : this.ang(o); this.yaw = wrap(this.yaw + wrap(want - this.yaw) * (1 - Math.exp(-dt * (run ? 12 : 9)))); this.slide(this.v.x * dt, this.v.z * dt); const s = Math.sin(this.yaw), cs = Math.cos(this.yaw); this.a.setMove(this.v.x * cs - this.v.z * s, this.v.x * s + this.v.z * cs, run || Math.hypot(this.v.x, this.v.z) > 2.5, dt);
    } else this.v.multiplyScalar(Math.exp(-dt * 12));
    this.a.update(dt); const t = this.a.t;
    // root motion out of the clip
    if (c.root && ['atk', 'dodge', 'hit', 'air', 'counter', 'getup'].includes(this.st) && this.a.clip === c) {
      const r = rootAt(c, t), dx = r[0] - this.lastR[0]; let dz = r[1] - this.lastR[1]; this.lastR = r; this.ry = r[2] * Math.PI / 180; if (this.st === 'atk' && this.aim && t < (c.hits[c.hits.length - 1]?.t ?? 0)) { this.yaw = wrap(this.yaw + wrap(this.ang(o) - this.yaw) * (1 - Math.exp(-dt * 16))); if (dz > 0 && this.dist(o) < .70) dz = 0; if (t < c.hits[0].t) dz += this.warp * dt * this.a.speed; }
      const s = Math.sin(this.yaw), k = Math.cos(this.yaw); (this.st === 'air' ? this.forced : this.slide).call(this, dx * k + dz * s, -dx * s + dz * k, G);
    }
    if (this.kb) { this.slide(this.kb.x * dt, this.kb.z * dt); if ((this.kb.t -= dt) <= 0) this.kb = null; }
    // contact frames
    if ((this.st === 'atk' || this.st === 'counter') && this.a.clip === c) while (this.hitI < c.hits.length && t >= c.hits[this.hitI].t) G.contact(this, o, c.hits[this.hitI++]);
    if (this.st === 'hold' && this.a.clip.name === 'holdHit' && !this.ev && t >= c.hits[0].t) { this.ev = true; G.holdHit(this, o, c.hits[0]); }
    if (this.st === 'shove' && !this.ev && t >= c.hits[0].t) { this.ev = true; G.shove(this, o); }
    // state ends
    const done = this.a.done;
    switch (this.st) {
      case 'atk': case 'hit': case 'dodge': case 'shove': case 'counter': if (done) this.free(); break;
      case 'block': if (done) this.a.play('block', { fade: .06 }); break;
      case 'dizzy': if (this.t > this.dz) this.free(.25); break;
      case 'hold': if (done) this.a.play('hold', { fade: .1 }); this.yaw = wrap(this.yaw); break;
      case 'held': if (done) this.a.play('held', { fade: .1 }); break;
      case 'air': if (t > c.dur * .62 && !this.ev) { this.ev = true; G.land(this); } if (done) { this.st = 'down'; this.t = 0; this.yaw = wrap(this.yaw + this.ry); this.ry = 0; this.a.play('lie', { fade: .2 }); } break;
      case 'down': if (!this.ko && this.t > .55 + (1 - this.hp / this.maxhp) * .5) { this.go('getup', 'getup', { fade: .14, speed: 1.15 }); this.inv = 1.35; } break;
      case 'getup': this.yaw = wrap(this.yaw + wrap(this.ang(o) - this.yaw) * (1 - Math.exp(-dt * 5))); if (done) this.free(); break;
      case 'thrown': { const s = 5.6 * dt; this.yaw = this.runYaw; this.forced(Math.sin(this.yaw) * s, Math.cos(this.yaw) * s, G); if (this.st === 'thrown' && this.t > 1.0) this.dizzy(.7); break; }
      case 'track': this.vy -= 13 * dt; this.p.y = Math.max(-1.13, this.p.y + this.vy * dt); this.p.z += (-1.55 - this.p.z) * Math.min(1, dt * 3); if (this.p.y <= -1.12 && !this.ev) { this.ev = true; this.t = 0; G.land(this, true); } if (this.ev && G.train.hitsTrack(this.p.x)) return G.trainHit(this); if (this.ev && this.t > 1.5 && !this.ko) { this.go('climb', 'climb', { fade: .12 }); this.yaw = 0; this.p.set(clamp(this.p.x, -B.x + .3, B.x - .3), 0, .42); this.inv = 1.6; } break;
      case 'climb': if (done) this.free(); break;
    }
  }
  slide(dx, dz) { const p = this.p; p.x = clamp(p.x + dx, -B.x, B.x); p.z = clamp(p.z + dz, B.z0, B.z1); for (const [cx, cz] of B.cols) { const ex = p.x - cx, ez = p.z - cz, r = Math.hypot(ex, ez); if (r < B.cr) { p.x = cx + ex / (r || 1) * B.cr; p.z = Math.max(B.z0, cz + ez / (r || 1) * B.cr); } } }
  // being thrown around: walls, columns, the train and the tracks all answer
  forced(dx, dz, G) {
    const p = this.p; p.x += dx; p.z += dz; if (this.hitWall) { p.x = clamp(p.x, -B.x, B.x); p.z = clamp(p.z, B.z0, B.z1); return; }
    if (p.z < B.edge) return G.edge(this); for (const [cx, cz] of B.cols) { const ex = p.x - cx, ez = p.z - cz, r = Math.hypot(ex, ez); if (r < B.cr && p.y < 1) { p.x = cx + ex / r * B.cr; p.z = cz + ez / r * B.cr; return G.wall(this, ex / r, ez / r, 'metal'); } }
    if (p.z > B.z1) { p.z = B.z1; return G.wall(this, 0, -1, 'slam'); } if (Math.abs(p.x) > B.x) { const s = Math.sign(p.x); p.x = s * B.x; return G.wall(this, -s, 0, 'slam'); }
  }
  present(fx, rdt) {                                                             // pose -> scene graph, limb trail
    this.a.apply(); this.obj.position.copy(this.p); if (this.shake > 0) { this.obj.position.x += Math.sin(performance.now() * .09) * .022 * this.shake; } this.obj.rotation.y = this.yaw + this.ry; this.obj.updateMatrixWorld(true);
    if (this.cigB) this.smokeFx(fx, rdt);
    let best = null, bs = 0; for (const k in this.tip) { const q = this.tip[k][1].getWorldPosition(V2), pr = this.prev[k] || (this.prev[k] = q.clone()), s = q.distanceTo(pr) / Math.max(rdt, .004); pr.copy(q); if (s > bs) { bs = s; best = k; } }
    const act = ['atk', 'counter', 'pair'].includes(this.st) && this.isAtk !== false && bs > 4.2, k = act ? Math.min(.75, (bs - 4.2) / 7) : 0; this.tk = Math.max(k, (this.tk || 0) * Math.exp(-rdt * 14)); const lim = act ? best : this.lim; if (lim) { const [a, b] = this.tip[lim]; a.getWorldPosition(V); b.getWorldPosition(V2); V.lerp(V2, .72); fx.trailPush(this.tr, V, V2, this.tk * (this.hot ? 1.3 : 1), lim !== this.lim); this.lim = lim; } else this.tr.o.visible = false;
  }
  smokeFx(fx, rdt) {
    const tip = this.cigTip.copy(this.cigO); this.cigB.localToWorld(tip); const c = this.a.clip, t = this.a.t, puffing = c.smoke && (c.name !== 'idle' || !this.a.loco || this.a.w.idle > .5);
    this.ember.position.copy(tip); const s = .035 + Math.random() * .012 + (this.hot ? .02 : 0); this.ember.scale.set(s, s, 1); if (Math.random() < rdt * 9) fx.wisp(tip);
    if (this.smC !== c) { this.smC = c; this.smT = t; return; } const a = this.smT; this.smT = t; if (!puffing || t < a) return;
    for (const e of c.smoke) if (c.loop ? Math.floor((t - e) / c.dur) > Math.floor((a - e) / c.dur) : a < e && e <= t) {       // breathe out: from the mouth, the way the head faces
      const m = this.head.localToWorld(V2.set(0, -.026, .12)), f = this.head.getWorldDirection(V).multiplyScalar(c.name === 'idle' || c.name === 'win' || c.name === 'intro' ? .5 : 1.4); fx.smoke(m.clone(), c.name === 'ulti' ? 1.8 : .9, [f.x, f.y + .25, f.z]);
    }
  }
}
