// Fighter = state machine + root motion. Nothing here touches the DOM or the camera; results go out through `G` (the match).
import * as T from 'three'; import { Animator, rootAt, sample, BONES } from './anim.js'; import { Ragdoll } from './rag.js';
// sex: which tab of the character select the fighter sits in (F = Characters_Female, M = Characters_Male)
export const INFO = {
  Kristin: { sex: 'F', style: 'STREET FIGHTING', skill: 'Dirty Rush', ulti: 'CONCRETE JUSTICE', desc: 'All-rounder. Shoulder charge, elbows, then wild street haymakers.', hp: 120, pow: 1.0, spd: 1.0, color: 0x5d8dff, bars: [3, 3, 4] },
  Sherlyn: { sex: 'F', style: 'WRESTLING', skill: 'Lariat', ulti: 'TIMBER SPIN', desc: 'Slow but tough. Once she grabs you, you hit the floor.', hp: 138, pow: 1.1, spd: .90, color: 0xff6a5a, bars: [5, 5, 2] },
  Brittany: { sex: 'F', style: 'KICKBOXING', skill: 'Hurricane Kick', ulti: 'BLACKOUT', desc: 'Longest reach. Spinning kicks that knock you down.', hp: 114, pow: 1.08, spd: 1.04, color: 0xb56bff, bars: [4, 2, 4] },
  Jini: { sex: 'F', style: 'SMOKER STREET', skill: 'Ash Flick', ulti: 'LAST DRAG', desc: 'Cool as smoke. Boot kicks, cigarette burns, hot ash to the eyes.', hp: 116, pow: 1.0, spd: 1.02, color: 0x8fe3cf, bars: [3, 3, 4], cig: [-.263, .814, .056] },
  Tifa: { sex: 'F', style: 'PUNK KICKS', skill: 'Black Boot', ulti: 'NIGHT CROW', desc: 'Goth punk in fur and boots. Knees in the clinch, a boot to the chest.', hp: 112, pow: 1.04, spd: 1.05, color: 0xff5fa8, bars: [4, 3, 4] },
  Nina: { sex: 'F', style: 'CAPOEIRA', skill: 'Meia Lua', ulti: 'RODA FINAL', desc: 'Never stands still. Sweeps your legs, then spins a heel through your jaw.', hp: 120, pow: 1.06, spd: 1.04, color: 0xffb347, bars: [3, 3, 4] },
  Cindy: { sex: 'F', style: 'KRAV MAGA', skill: 'Red Line', ulti: 'RED ALERT', desc: 'Red leather, no wasted moves. Palm, elbow, knee, then the sneaker through your chest.', hp: 108, pow: .94, spd: 1.03, color: 0xe0405a, bars: [4, 3, 4] },
  Kirana: { sex: 'F', style: 'TAEKWONDO', skill: 'Night Lotus', ulti: 'SILENT BLOSSOM', desc: 'Quiet girl in a black zip jacket. Smiles politely, then three kicks land before you see the first.', hp: 106, pow: 1.0, spd: 1.07, color: 0x6a5a52, bars: [3, 4, 4] },
  Lucius: { sex: 'M', style: 'BARE KNUCKLE', skill: 'Grave Kiss', ulti: 'BLACK FEATHER', desc: 'Pale, silent, bald as a skull. Headbutts, hooks and an overhand that buries you.', hp: 126, pow: 1.08, spd: .95, color: 0x8c9bb4, bars: [4, 4, 2] },
  Mikell: { sex: 'M', style: 'PENCAK SILAT', skill: 'Harimau Lapar', ulti: 'JURUS TERAKHIR', desc: 'School kid, short fuse. Low silat stance, open palms, and a crescent kick that ends recess.', hp: 104, pow: 1.0, spd: 1.06, color: 0xd8d4c8, bars: [3, 3, 4] },
  Lee: { sex: 'M', style: 'KENKA KARATE', skill: 'Tetsu Ken', ulti: 'BANCHO RUSH', desc: 'Delinquent banchou in an open gakuran. Straight karate punches, a rising elbow and a front kick through your gut.', hp: 110, pow: 1.04, spd: 1.02, color: 0x2a2a30, bars: [4, 3, 3] },
  Steve: { sex: 'M', style: 'SAVATE', skill: 'Chasse Noir', ulti: 'COUP DE GRACE', desc: 'Drifter in black leather. Says nothing, keeps his distance, and lets the boots do the talking.', hp: 102, pow: 1.02, spd: 1.08, color: 0x3a3533, bars: [3, 4, 3] },
  Jacob: { sex: 'M', style: 'STREET BOXING', skill: 'Gold Rush', ulti: 'LAST ROUND', desc: 'Tank top, gold chains, messy hair over the eyes. Hands up, chin down, and a left hook that finds your liver.', hp: 108, pow: 1.05, spd: 1.05, color: 0xc9a227, bars: [4, 3, 3] }
};
export const HPX = 1.5;
// Def Jam style health: every hit drops the bar at once, but only KEEP of it is for good. The rest (hpr, the orange
// part of the bar) creeps back at REG of max HP a second, once REDELAY seconds pass without a hit; every new hit
// restarts that wait, so a beating keeps the bar going down. Hits take little (DMG) and plain hits stop at 1 HP:
// under DANGER the bar flashes and only a finishing blow (strong strike, knockdown, grapple / finisher slam, wall) is K.O.
export const KEEP = .6, REG = .035, REDELAY = 1.2, DMG = .6, DANGER = .18;
// grapples out of the lock-up: J (weak) / K (strong) + direction; n = no direction, f = toward him, b = away, s = sideways
export const GRAPPLE = { light: { n: 'gSlam', f: 'gSnap', s: 'gNeck', b: 'gKnee' }, heavy: { n: 'throw', f: 'gSuplex', s: 'gSpine', b: 'gBack' } };
export const BTN = ['ulti', 'skill', 'grab', 'heavy', 'light', 'dodge', 'taunt'];
for (const k in INFO) INFO[k].hp = Math.round(INFO[k].hp * HPX);
export const CATS = { F: 'FEMALE', M: 'MALE' };                                  // character select tabs: every fighter has sex F or M
export const B = { x: 9.3, z0: .32, z1: 6.75, cols: [[-7, .95], [7, .95]], cr: .52, edge: .05, camX: 12.5 };   // walkable area of the current map (main.js setMap swaps it)
const TAU = Math.PI * 2, wrap = a => ((a + Math.PI) % TAU + TAU) % TAU - Math.PI, clamp = (x, a, b) => Math.min(b, Math.max(a, x)); export { wrap, clamp };
const DOWN = new Set(['knockdown', 'launch', 'spinout']), V = new T.Vector3(), V2 = new T.Vector3(), Q1 = new T.Quaternion(), Q2 = new T.Quaternion(), Q3 = new T.Quaternion(), AX = new T.Vector3();
// flinch: an additive spring on top of whatever clip is playing, so every blow snaps the head and torso without restarting the body
const FK = 420, FC = 2 * .42 * Math.sqrt(FK), FLB = [['Spine', 'c', .45], ['Chest', 'c', .55], ['Neck', 'h', .4], ['Head', 'h', .6]];
export class Fighter {
  constructor(name, gltf, clips, fx, info) {
    this.name = name; this.i = info || INFO[name]; this.obj = gltf.scene; this.c = clips; this.a = new Animator(gltf.scene, clips); this.p = new T.Vector3(); this.yaw = 0; this.ry = 0; this.v = new T.Vector3(); this.tr = fx.trail(this.i.color); this.prev = {}; this.lim = null; this.reset(0, 2, 0); this.inp = {}; this.buf = null; this.maxhp = this.i.hp;
    if (this.i.cig) {                                                            // the cigarette rides on the right index finger: the bind pose has identity bone rotations, so a plain offset is enough
      gltf.scene.updateMatrixWorld(true); this.cigB = gltf.scene.getObjectByName('Fingers1_R'); this.cigO = new T.Vector3(...this.i.cig).sub(this.cigB.getWorldPosition(new T.Vector3())); this.cigTip = new T.Vector3(); this.head = gltf.scene.getObjectByName('Head');
      this.ember = new T.Sprite(new T.SpriteMaterial({ map: fx.tex.glow, color: 0xff5a18, blending: T.AdditiveBlending, transparent: true, depthWrite: false })); fx.s.add(this.ember); this.smT = 0; this.smC = null;
    }
    if (clips.heavy && !clips.ultiTry) { const h = clips.heavy.hits[0]; clips.ultiTry = { ...clips.heavy, name: 'ultiTry', hits: [{ ...h, dmg: 0, push: 0, react: 'ulti', range: h.range + .15 }] }; }   // the finisher has to land: a heavy swing that starts it on contact
    this.fl = { c: [new T.Vector3(), new T.Vector3()], h: [new T.Vector3(), new T.Vector3()] }; this.flB = FLB.map(([n, k, w]) => [gltf.scene.getObjectByName(n), this.fl[k][0], w]);
    this.tip = {}; for (const s of ['_L', '_R']) { this.tip['h' + s] = [gltf.scene.getObjectByName('LowerArm' + s), gltf.scene.getObjectByName('Fingers1' + s)]; this.tip['f' + s] = [gltf.scene.getObjectByName('LowerLeg' + s), gltf.scene.getObjectByName('Toes' + s)]; }
    this.bodyB = ['Hips', 'Head'].map(n => gltf.scene.getObjectByName(n)); this.calibrate();
  }
  reset(x, z, yaw) { this.rag = null; this.vyaw = null; this.bn = 0; this.maxhp = this.i.hp; this.p.set(x, 0, z); this.yaw = yaw; this.ry = 0; this.v.set(0, 0, 0); this.hp = this.i.hp; this.ghost = this.hp; this.hpr = 0; this.recT = 0; this.guard = 1; this.st = 'free'; this.inv = 0; this.cd = 0; this.combo = 0; this.comboT = 0; this.chain = 0; this.t = 0; this.buf = null; this.ko = false; this.dmg = this.dmS = this.dmT = 0; this.blockT = 9; this.holdN = 0; this.mash = 0; this.to = null; this.pickedBy = null; this.finT = 0; this.vy = 0; this.shake = 0; this.warp = 0; this.a.locomotion(.01); this.a.still(); for (const k in this.fl) { this.fl[k][0].set(0, 0, 0); this.fl[k][1].set(0, 0, 0); } }
  get fwd() { return V.set(Math.sin(this.yaw), 0, Math.cos(this.yaw)); }
  get busy() { return this.st !== 'free' && this.st !== 'block'; }
  get hittable() { return !this.ko && this.inv <= 0 && !['down', 'getup', 'pair', 'track', 'climb', 'air', 'intro', 'win'].includes(this.st); }
  dist(o) { return Math.hypot(o.p.x - this.p.x, o.p.z - this.p.z); }
  ang(o) { return Math.atan2(o.p.x - this.p.x, o.p.z - this.p.z); }
  go(st, clip, o = {}) { this.kbk = 1; this.st = st; this.t = 0; this.ry = 0; this.hitI = 0; this.ev = false; this.lastR = [0, 0, 0]; this.warp = 0; this.cl = this.a.play(clip, o); return this.cl; }
  free(f = .16) { this.st = 'free'; this.ry = 0; this.chain = 0; this.a.locomotion(f); }

  // ---------------------------------------------------------------- starting things
  attack(name, o, G, kind = 'light') {
    this.atkS = kind === 'light' ? this.i.spd : (1 + this.i.spd) / 2; const c = this.go('atk', name, { fade: kind === 'light' ? .04 : .06, speed: this.atkS * 1.35 }); this.kind = kind; this.move = name; this.yaw = wrap(this.yaw + this.ry); const h = c.hits[0], d = this.dist(o), ang = Math.abs(wrap(this.ang(o) - this.yaw)); this.aim = d < (kind === 'light' ? 1.75 : 2.5) && (ang < 1.25 || d < 1.0); this.turnMax = { light: 6, grab: 5, heavy: 3.2, skill: 4 }[kind] ?? 4.5; this.trackT = h.t * .38;   /* Def Jam style: the swing commits, a sidestep makes it whiff */
    const want = h.want ?? (c.reach?.[0] > .2 ? clamp(c.reach[0] + .14, .55, 1.2) : h.fx === 'kick' ? .86 : .74), adv = rootAt(c, h.t)[1]; this.warp = this.aim ? clamp(d - want - adv, -adv - .1, kind === 'grab' ? .24 : kind === 'light' ? .36 : name === 'runAtk' ? .5 : .45) / h.t : 0; G.sound(kind === 'light' ? 'whoosh' : 'whooshBig'); if (name === 'skill') { this.cd = 7; G.shout(this, this.i.skill); } }
  rec() { return this.cl.cancel + (this.landed ? 0 : this.kind === 'light' ? .11 : this.kind === 'grab' ? .12 : .18); }   // a whiff leaves you open
  canAct() { return this.st === 'free' || this.st === 'block' || (this.st === 'atk' && this.a.t >= this.rec()) || (['hit', 'dodge', 'gnd', 'lift', 'taunt', 'uncover'].includes(this.st) && this.a.t >= this.cl.cancel); }
  gdir(inp) { const m = Math.hypot(inp.mx || 0, inp.mz || 0); if (m < .3) return 'n'; const r = Math.abs(wrap(Math.atan2(inp.mx, inp.mz) - this.yaw)); return r < .8 ? 'f' : r > 2.35 ? 'b' : 's'; }
  control(inp, o, G, dt) {
    this.inp = inp; const B1 = BTN.find(k => inp[k]); if (B1) this.buf = { k: B1, t: .26 }; else if (this.buf && (this.buf.t -= dt) <= 0) this.buf = null; if (inp.block && !this.wasBlock) this.blockT = 0; else this.blockT += dt; this.wasBlock = inp.block;
    if (this.st === 'hold') return this.holdControl(inp, o, G);
    if (B1 && ['held', 'down'].includes(this.st)) { this.mash++; if (this.st === 'down') this.t += .07; }   // mash: break the hold, get up sooner
    const b = this.buf?.k;
    if (b === 'ulti' && this.mom >= 100 && this.canAct() && o.st !== 'held') { this.buf = null; this.mom = 50; this.attack('ultiTry', o, G, 'heavy'); G.sound('charge'); G.shout(this, this.i.ulti + '!'); return; }   // not automatic any more: a whiff or a block costs half the bar
    if (this.canAct() && b) {
      this.buf = null; const run = this.st === 'free' && Math.hypot(this.v.x, this.v.z) > 2.9, ch = this.st === 'atk' && this.kind === 'light' ? this.chain : 0; this.landed = false;
      if (b !== 'dodge' && b !== 'skill' && b !== 'taunt' && G.groundOK(this, o)) return G.ground(this, o, b);   // he's down: stomp, drop, pick up
      if (b === 'taunt') { if (this.st === 'atk') return; this.go('taunt', 'taunt', { fade: .12 }); G.gain(this, 16); G.shout(this, 'TAUNT!'); return; }
      if (b === 'skill' && this.cd <= 0) return this.attack('skill', o, G, 'skill');
      if (b === 'dodge') { const m = Math.hypot(inp.mx, inp.mz); let n = 'dodgeB'; if (m > .3) { const r = wrap(Math.atan2(inp.mx, inp.mz) - this.yaw); if (Math.abs(r) > .7 && Math.abs(r) < 2.4) n = r > 0 ? 'dodgeL' : 'dodgeR'; } this.go('dodge', n, { fade: .05 }); this.inv = .26; G.sound('whoosh'); return; }
      if (b === 'grab') { const A = G.arms; if (A && this.wpn) return A.toss(this); const w = A && A.near(this); if (w && !(o.hittable && this.dist(o) < 1.25)) return A.pick(this, w); this.attack('grabTry', o, G, 'grab'); return; }   // Grab: pick up / throw a weapon, else grab
      if ((b === 'light' || b === 'heavy') && run) return this.attack('runAtk', o, G, 'heavy');
      if (this.wpn && (b === 'light' || b === 'heavy')) { const n = b === 'heavy' ? 'wpnH' : 'wpn' + (ch % 3 + 1); this.attack(n, o, G, b); this.a.speed *= this.wpn.k.spd; if (b === 'light') this.chain = ch % 3 + 1; return; }   // armed: weapon swings
      if (b === 'heavy') return this.attack('heavy', o, G, 'heavy');
      if (b === 'light') { const n = ch % 3 + 1; this.attack('light' + [1, 2, 4][n - 1], o, G); this.chain = n; return; }   // three-strike strings, the last one staggers
    }
    if (inp.block && (this.st === 'free' || (this.st === 'atk' && this.a.t >= this.cl.cancel))) { this.st = 'block'; this.a.play('block', { fade: .07 }); this.v.set(0, 0, 0); }
    if (this.st === 'block' && !inp.block && !(this.a.clip.name === 'blockHit' && !this.a.done)) this.free(.12);
    if (this.st === 'atk' && this.a.t >= this.rec() && Math.hypot(inp.mx, inp.mz) > .3) this.free(.22);
  }
  holdControl(inp, o, G) {
    const b = this.buf?.k, idle = this.a.clip.name === 'hold' || this.a.t >= this.cl.cancel; if (!idle || !b) return;
    if (b === 'ulti' && this.mom >= 100) { this.buf = null; return G.pair(this, o, 'ulti'); }
    if (b === 'skill' && this.holdN < 3) { this.buf = null; this.holdN++; this.cl = this.a.play('holdHit', { fade: .06 }); this.hitI = 0; this.ev = false; G.sound('whoosh'); return; }   // dirty shots in the clinch
    if (b === 'heavy' || b === 'light') { this.buf = null; return G.pair(this, o, GRAPPLE[b][this.gdir(inp)]); }
    if (b === 'grab' || b === 'dodge') { this.buf = null; this.throwYaw = Math.hypot(inp.mx, inp.mz) > .3 ? Math.atan2(inp.mx, inp.mz) : this.yaw; this.go('shove', 'shove', { fade: .08 }); }
  }

  // ---------------------------------------------------------------- receiving
  // by: who hit me. head / core: angular kick (rad/s) for the neck+head and the spine+chest; + tips away from him, - folds toward him. tw: twist about the vertical
  flinch(by, head, core, tw = 0, dir = null) {
    let dx = dir ? dir.x : this.p.x - by.p.x, dz = dir ? dir.z : this.p.z - by.p.z; const l = Math.hypot(dx, dz) || 1; dx /= l; dz /= l; AX.set(dz, 0, -dx);   // up x dir: tips the top of the body along dir
    this.fl.h[1].addScaledVector(AX, head).y += tw; this.fl.c[1].addScaledVector(AX, core).y += tw * .5;
  }
  // the blow as a physical impulse: direction of the fist / foot when it landed (falls back to 'away from the attacker'),
  // lat = how much of it is sideways across my face (+: turns me toward +yaw), up = how much is upward (uppercuts, rising kicks)
  impulse(by) {
    const away = V.set(this.p.x - by.p.x, 0, this.p.z - by.p.z); if (away.lengthSq() < 1e-6) away.set(Math.sin(by.yaw), 0, Math.cos(by.yaw)); away.normalize();
    const d = new T.Vector3(); if (by.svOk && by.sv && by.sv.lengthSq() > 1) d.copy(by.sv).normalize(); else d.copy(away);
    if (d.x * away.x + d.z * away.z < .15) d.addScaledVector(away, .6).normalize();   // a hand pulling back still pushes the target away
    const fx = Math.sin(this.yaw), fz = Math.cos(this.yaw), lat = fz * d.x - fx * d.z, up = d.y, flat = new T.Vector3(d.x, 0, d.z); if (flat.lengthSq() < 1e-4) flat.copy(away); flat.normalize();
    return { dir: d, flat, lat, up };
  }
  flinchFor(h, by, s = 1) {   // the reaction to a blow, by where it landed
    const I = this.imp || this.impulse(by), r0 = h.react, k0 = s * Math.min(1.5, .75 + (h.dmg || 6) / 16), lat = I.lat, tw = lat * (h.fx === 'kick' ? 3 : 5) * k0, upB = Math.max(0, I.up) * 6 * k0;
    if (r0 === 'body' || r0 === 'heldHit') return this.flinch(by, -2.5 * k0, -6 * k0, tw * .3, I.flat);
    if (r0 === 'low') return this.flinch(by, -1.5 * k0, 2 * k0, tw * .4, I.flat);
    if (r0 === 'up' || I.up > .45) return this.flinch(by, 10 * k0 + upB, 3 * k0, tw * .5, I.flat);
    if (r0 === 'head' || r0 === 'headL') return this.flinch(by, 7 * k0 + upB * .5, 2.5 * k0, tw, I.flat);
    return this.flinch(by, 6 * k0, 3.5 * k0, tw * .6, I.flat);
  }
  flinchStep(dt) { for (const k in this.fl) { const [x, v] = this.fl[k]; if (x.lengthSq() < 1e-8 && v.lengthSq() < 1e-6) continue; v.addScaledVector(x, -FK * dt).multiplyScalar(Math.max(0, 1 - FC * dt)); x.addScaledVector(v, dt); } }
  flinchApply() {   // world-space rotation R on a bone: local' = (P^-1 R P) local, P = the parent's world rotation
    for (const [b, x, w] of this.flB) { const a = x.length() * w; if (a < 1e-4) continue; Q1.setFromAxisAngle(AX.copy(x).normalize(), a); b.parent.getWorldQuaternion(Q2); Q3.copy(Q2).invert().multiply(Q1).multiply(Q2); b.quaternion.premultiply(Q3); b.updateMatrixWorld(true); }
  }
  get danger() { return !this.ko && this.hp <= this.maxhp * DANGER; }
  hurt(d, G, fin) { if (this.ko) return; const h0 = this.hp; this.hp = fin && this.danger ? 0 : Math.max(Math.min(h0, 1), h0 - d * DMG); const took = h0 - this.hp; if (took > 0) { if (!(this.dmT > 0)) this.dmg = this.dmS = 0; this.dmg += took; this.dmT = 1.8; } this.hpr = this.hp > 0 ? Math.min(this.maxhp - this.hp, (this.hpr || 0) + (h0 - this.hp) * (1 - KEEP)) : 0; this.ghostT = .45; this.recT = REDELAY; }
   // dmg: the running total the HUD counts up
  take(h, by, G) {
    const heavy = h.fx !== 'punch', face = Math.abs(wrap(this.ang(by) - this.yaw)) < 1.5, arm = this.st === 'atk' && this.cl.armor && this.a.t > this.cl.armor[0] && this.a.t < this.cl.armor[1];
    if (this.st === 'block' && face) {
      if (this.blockT < .17 && by.st === 'atk') { G.parry(this, by); return 'parry'; }
      this.guard -= h.dmg * (heavy ? .030 : .016); this.hurt(h.dmg * .12, G); this.cl = this.a.play('blockHit', { fade: .05 }); this.flinch(by, 1.5, 1.5); this.push(by, h.push + .15); if (this.guard <= 0) { this.guard = 1; this.dizzy(1.7); G.shout(this, 'GUARD BREAK!'); return 'break'; } return 'block';
    }
    this.hurt(h.dmg * by.i.pow, G, by.kind !== 'light' || DOWN.has(h.react)); this.yaw = this.ang(by); const I = this.imp = this.impulse(by); this.spinS = Math.abs(I.lat) > .08 ? Math.sign(I.lat) : (Math.random() < .5 ? -1 : 1); this.flinchFor(h, by, DOWN.has(h.react) || this.hp <= 0 ? .6 : 1); if (this.hp <= 0) { this.ko = true; G.ko(this, by); this.fallAlong(I); this.go('air', h.fx === 'punch' ? 'knockdown' : 'launch', { fade: .04 }); this.kbk = 1.25; this.imp = null; this.ragdoll(I, h); return 'hit'; }
    if (arm) { this.flinchFor(h, by, .5); this.imp = null; return 'hit'; }
    if (h.react === 'dizzy') this.dizzy(1.9); else if (DOWN.has(h.react)) { this.fallAlong(I); this.go('air', h.react, { fade: .04 }); this.kbk = clamp(.75 + (h.push || 0) * .9 + (h.dmg >= 14 ? .1 : 0), .8, 1.3); } else {
      let n = { head: 'hitHead', headL: 'hitHeadL', body: 'hitBody', low: 'hitLow', up: 'hitUp', stagger: 'stagger' }[h.react]; const again = this.st === 'hit' && this.lastHit === n;
      if ((n === 'hitHead' || n === 'hitHeadL') && Math.abs(I.lat) > .2) n = this.headTurn('hitHead') * I.lat >= 0 ? 'hitHead' : 'hitHeadL'; else if (again && n === 'hitHead') n = 'hitHeadL'; else if (again && n === 'hitHeadL') n = 'hitHead';   /* which way the head snaps follows the blow */
      const big = n !== 'stagger' && (h.dmg >= 8 || by.chain >= 3 || (this.st === 'hit' && this.combo === 0 && by.combo >= 3)); this.lastHit = n; this.go('hit', big && this.c[n + 'H'] ? n + 'H' : n, { fade: again ? .07 : .05 });   /* the flinch carries the snap, so the clip can blend in softer */ this.push(by, h.push * (big ? .6 : 1), I.flat);
    } this.imp = null; return 'hit';
  }
  headTurn(n) {   // + : the clip turns the face toward +yaw.  Bind pose bones are identity, so chaining Spine..Head locals is enough
    const H = this.hT || (this.hT = {}); if (n in H) return H[n]; const c = this.c[n]; if (!c) return H[n] = 0;
    const out = new Float32Array(BONES.length * 4 + 3); sample(c, c.dur * .3, out); const q = new T.Quaternion();
    for (const b of ['Spine', 'Chest', 'Neck', 'Head']) { const i = BONES.indexOf(b) * 4; q.multiply(Q1.set(out[i], out[i + 1], out[i + 2], out[i + 3])); }
    const f = V2.set(0, 0, 1).applyQuaternion(q); return H[n] = Math.sign(Math.atan2(f.x, f.z));
  }
  calibrate() {   // pose the skeleton at every hit frame (origin, facing +z, no root motion): the striking limb and its reach
    const buf = new Float32Array(BONES.length * 4 + 3), N = BONES.length, b = this.a.b, o = this.obj, p0 = o.position.clone(), r0 = o.rotation.y; o.position.set(0, 0, 0); o.rotation.y = 0;
    for (const c of Object.values(this.c)) { if (!c.hits?.length || c.reach) continue; c.reach = []; c.limb = [];
      for (const h of c.hits) { sample(c, h.t, buf); for (let i = 0; i < N; i++) b[i].quaternion.set(buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2], buf[i * 4 + 3]); b[0].position.set(buf[N * 4], buf[N * 4 + 1], buf[N * 4 + 2]); o.updateMatrixWorld(true);
        let best = null, z = -9; for (const k in this.tip) { if ((h.fx === 'kick') !== (k[0] === 'f') && h.fx !== 'heavy') continue; const q = this.tip[k][1].getWorldPosition(V); if (q.z > z) { z = q.z; best = k; } } c.reach.push(z); c.limb.push(best); } }
    o.position.copy(p0); o.rotation.y = r0; o.updateMatrixWorld(true);
  }
  gap(k, o) {   // metres between my fist / foot k and the other fighter's body (a capsule from shin height to the head)
    const q = this.tip[k][1].getWorldPosition(V), a = o.bodyB[0].getWorldPosition(V2).setY(.25), d = o.bodyB[1].getWorldPosition(new T.Vector3()).sub(a), l2 = d.lengthSq() || 1, t = clamp(V.clone().sub(a).dot(d) / l2, 0, 1);
    return q.distanceTo(a.addScaledVector(d, t)) - (t > .85 ? .13 : .17);
  }
  ragdoll(I, h) {   // K.O.: physics takes the body from the pose on screen, pushed the way the blow went
    try { this.rag = new Ragdoll(this.obj, { flat: I.flat, up: I.up, power: clamp(1.6 + (h?.dmg || 10) * .07 + (h && h.fx !== 'punch' ? .4 : 0), 1.8, 3.6) }, this.p.y); } catch (e) { console.warn('ragdoll', e); this.rag = null; }
  }
  fallAlong(I) { const back = Math.atan2(-I.flat.x, -I.flat.z), e = wrap(back - this.yaw); this.yaw = wrap(this.yaw + clamp(e, -.7, .7)); }   // fall the way the blow pushed, within 40 deg of straight back
  push(by, d, dir) { const a = dir ? Math.atan2(dir.x, dir.z) : by.ang(this); this.kb = { x: Math.sin(a) * d / .16, z: Math.cos(a) * d / .16, t: .16 }; }
  dizzy(t) { this.go('dizzy', 'dizzy', { fade: .12 }); this.dz = t; }

  // ---------------------------------------------------------------- every frame
  update(dt, o, G) {
    this.t += dt; this.inv -= dt; this.cd -= dt; this.finT -= dt; this.guard = Math.min(1, this.guard + dt * (this.st === 'block' ? .02 : .10)); if (this.hpr > 0 && !this.ko && (this.recT -= dt) < 0 && this.st !== 'held' && this.st !== 'pair') { const g = Math.min(this.hpr, this.maxhp * REG * dt); this.hp += g; this.hpr -= g; } if (this.ko) this.hpr = 0; if ((this.ghostT -= dt) < 0) this.ghost += (this.hp + (this.hpr || 0) - this.ghost) * Math.min(1, dt * 5); if ((this.comboT -= dt) < 0) this.combo = 0; this.shake = Math.max(0, this.shake - dt * 5); if (this.dmT > 0) { this.dmT -= dt; this.dmS += (this.dmg - this.dmS) * Math.min(1, dt * 9); } this.flinchStep(dt);
    const c = this.a.clip, pt = this.a.t, inp = this.inp;
    if (this.st === 'free') {
      const m = Math.hypot(inp.mx || 0, inp.mz || 0), d = this.dist(o), run = inp.run && m > .3, sp = (run ? 4.5 : 1.95) * this.i.spd * (G.wade || 1), k = 1 - Math.exp(-dt * (m > .1 ? 11 : 14)), n = m > 1 ? 1 / m : 1; this.v.x += ((inp.mx || 0) * n * sp - this.v.x) * k; this.v.z += ((inp.mz || 0) * n * sp - this.v.z) * k;
      const want = run ? Math.atan2(this.v.x, this.v.z) : this.ang(o); this.yaw = wrap(this.yaw + wrap(want - this.yaw) * (1 - Math.exp(-dt * (run ? 12 : 9)))); this.slide(this.v.x * dt, this.v.z * dt); const s = Math.sin(this.yaw), cs = Math.cos(this.yaw); this.a.setMove(this.v.x * cs - this.v.z * s, this.v.x * s + this.v.z * cs, run || Math.hypot(this.v.x, this.v.z) > 2.5, dt);
    } else this.v.multiplyScalar(Math.exp(-dt * 12));
    if (this.st === 'atk' && this.a.clip === this.cl && this.cl.hits?.length && this.atkS) {   // snap: wind-up and strike fast, a beat on impact, a quicker way back to guard
      const t = this.a.t, h0 = this.cl.hits[0].t, hl = this.cl.hits[this.cl.hits.length - 1].t; this.a.speed = this.atkS * (t < h0 ? 1.35 : t < hl - .02 ? 1.2 : t < hl + .05 ? 1.0 : 1.12);
    }
    this.a.update(dt); const t = this.a.t;
    // root motion out of the clip
    if (c.root && ['atk', 'dodge', 'hit', 'air', 'counter', 'getup', 'uncover'].includes(this.st) && this.a.clip === c) {
      const r = rootAt(c, t), dx = r[0] - this.lastR[0]; let dz = r[1] - this.lastR[1]; this.lastR = r; this.ry = r[2] * Math.PI / 180 * (c.name === 'spinout' ? this.spinS || 1 : 1); if (this.st === 'atk' && this.aim && t < (c.hits[c.hits.length - 1]?.t ?? 0)) { if (t < this.trackT) { const e = wrap(this.ang(o) - this.yaw), m = this.turnMax * dt; this.yaw = wrap(this.yaw + clamp(e, -m, m)); } if (dz > 0 && this.dist(o) < .70) dz = 0; if (t < c.hits[0].t) dz += this.warp * dt * this.a.speed; }
      const s = Math.sin(this.yaw), k = Math.cos(this.yaw); const kb = this.st === 'air' ? this.kbk || 1 : 1; (this.st === 'air' ? this.forced : this.slide).call(this, (dx * k + dz * s) * kb, (-dx * s + dz * k) * kb, G);
    }
    if (this.kb) { this.slide(this.kb.x * dt, this.kb.z * dt); if ((this.kb.t -= dt) <= 0) this.kb = null; }
    if (this.to) { const k = 1 - Math.exp(-dt * 16); if (!['gnd', 'lift'].includes(this.st)) this.to = null; else { this.slide((this.to.x - this.p.x) * k, (this.to.z - this.p.z) * k); this.yaw = wrap(this.yaw + wrap(this.to.yaw - this.yaw) * k); } }   // step into place over a lying man
    if (this.st === 'gnd' && this.a.clip === c) while (this.hitI < c.hits.length && t >= c.hits[this.hitI].t) G.groundHit(this, o, c.hits[this.hitI++]);
    // contact frames
    if ((this.st === 'atk' || this.st === 'counter') && this.a.clip === c) while (this.hitI < c.hits.length && t >= c.hits[this.hitI].t) {
      const h = c.hits[this.hitI], k = c.limb?.[this.hitI];
      if (k && this.st === 'atk' && h.dmg > 0 && !['grab', 'ulti', 'x'].includes(h.react) && o.hittable && o.bodyB && !this.wpn) {   // strikes: contact is where the fist / foot really is
        const g = this.gap(k, o); if (g > .03 && t < h.t + .1) break;                  // still on its way: try next frame
        if (g > .28) { this.hitI++; continue; }                                         // never got there: a whiff
        if (g > .03) { const a = this.ang(o), m = Math.min(g - .02, .14), n = g - .02 - m; this.p.x += Math.sin(a) * m; this.p.z += Math.cos(a) * m; o.p.x -= Math.sin(a) * n; o.p.z -= Math.cos(a) * n; }   // close the last few cm: the blow is seen to land
      }
      G.contact(this, o, c.hits[this.hitI++]);
    }
    if (this.st === 'hold' && this.a.clip.name === 'holdHit' && !this.ev && t >= c.hits[0].t) { this.ev = true; G.holdHit(this, o, c.hits[0]); }
    if (this.st === 'shove' && !this.ev && t >= c.hits[0].t) { this.ev = true; G.shove(this, o); }
    // state ends
    const done = this.a.done;
    switch (this.st) {
      case 'atk': case 'hit': case 'dodge': case 'shove': case 'counter': case 'gnd': case 'lift': case 'taunt': case 'uncover': if (done) this.free(this.st === 'atk' && this.kind !== 'light' ? .26 : .2); break;
      case 'block': if (done) this.a.play('block', { fade: .06 }); break;
      case 'dizzy': if (this.t > this.dz) this.free(.25); break;
      case 'hold': if (done) this.a.play('hold', { fade: .1 }); this.yaw = wrap(this.yaw); break;
      case 'held': if (done) this.a.play('held', { fade: .1 }); break;
      case 'air': if (t > (c.land ?? c.dur * .62) && !this.ev) { this.ev = true; G.land(this); } if (done) { this.st = 'down'; this.t = 0; this.yaw = wrap(this.yaw + this.ry); this.ry = 0; this.a.play('lie', { fade: .2 }); } break;
      case 'down': if (this.a.clip.name !== 'lie' && done) this.a.play('lie', { fade: .15 }); if (!this.ko && this.t > .9 + (1 - this.hp / this.maxhp) * 1.5) { this.go('getup', 'getup', { fade: .14, speed: 1.15 }); this.inv = 1.35; } break;   // the more beaten, the longer on the floor
      case 'getup': this.yaw = wrap(this.yaw + wrap(this.ang(this.pickedBy || o) - this.yaw) * (1 - Math.exp(-dt * 5))); if (done) { if (this.pickedBy) { this.pickedBy = null; this.dizzy(1.5); } else this.free(); } break;   // picked up: on his feet but out of it
      case 'thrown': { const s = 5.6 * dt; this.yaw = this.runYaw; this.forced(Math.sin(this.yaw) * s, Math.cos(this.yaw) * s, G); if (this.st === 'thrown' && this.t > 1.0) this.dizzy(.7); break; }
      case 'track': this.vy -= 13 * dt; this.p.y = Math.max(-1.13, this.p.y + this.vy * dt); this.p.z += (-1.55 - this.p.z) * Math.min(1, dt * 3); if (this.p.y <= -1.12 && !this.ev) { this.ev = true; this.t = 0; G.land(this, true); } if (this.ev && G.train.hitsTrack(this.p.x)) return G.trainHit(this); if (this.ev && this.t > 1.5 && !this.ko) { this.go('climb', 'climb', { fade: .12 }); this.yaw = 0; this.p.set(clamp(this.p.x, -B.x + .3, B.x - .3), 0, .42); this.inv = 1.6; } break;
      case 'climb': if (done) this.free(); break;
      case 'crowd': break;   // grabbed and shoved by the crowd, moved by crowd.js
    }
  }
  slide(dx, dz) { const p = this.p, ok = B.ok;
    if (!ok) { p.x = clamp(p.x + dx, -B.x, B.x); p.z = clamp(p.z + dz, B.z0, B.z1); }
    else { const out = !ok(p.x, p.z), nx = clamp(p.x + dx, -B.x, B.x); if (out || ok(nx, p.z)) p.x = nx; const nz = clamp(p.z + dz, B.z0, B.z1); if (out || ok(p.x, nz)) p.z = nz; }   // free-roam maps: the walk mask, one axis at a time so you slide along walls
    for (const [cx, cz] of B.cols) { const ex = p.x - cx, ez = p.z - cz, r = Math.hypot(ex, ez); if (r < B.cr) { p.x = cx + ex / (r || 1) * B.cr; p.z = Math.max(B.z0, cz + ez / (r || 1) * B.cr); } } }
  // being thrown around: walls, columns, the train and the tracks all answer
  forced(dx, dz, G) {
    const p = this.p, ox = p.x, oz = p.z, ok = B.ok; p.x += dx; p.z += dz; if (this.hitWall) { p.x = clamp(p.x, -B.x, B.x); p.z = clamp(p.z, B.z0, B.z1); if (ok && !ok(p.x, p.z, .2) && ok(ox, oz, .2)) { p.x = ox; p.z = oz; } return; }
    if (p.z < B.edge) return G.edge(this);
    if (ok && !ok(p.x, p.z, .2) && ok(ox, oz, .2)) { p.x = ox; p.z = oz; let nx = -dx, nz = -dz; if (ok(ox + dx, oz, .2)) nx = 0; else if (ok(ox, oz + dz, .2)) nz = 0; const l = Math.hypot(nx, nz) || 1; return G.wall(this, nx / l, nz / l, B.wk || 'slam'); }  /* thrown into a wall, a bench, a pillar */ for (const [cx, cz] of B.cols) { const ex = p.x - cx, ez = p.z - cz, r = Math.hypot(ex, ez); if (r < B.cr && p.y < 1) { p.x = cx + ex / r * B.cr; p.z = cz + ez / r * B.cr; return G.wall(this, ex / r, ez / r, 'metal'); } }
    if (p.z > B.z1) { p.z = B.z1; return G.wall(this, 0, -1, 'slam'); } if (Math.abs(p.x) > B.x) { const s = Math.sign(p.x); p.x = s * B.x; return G.wall(this, -s, 0, 'slam'); }
  }
  present(fx, rdt) {                                                             // pose -> scene graph, limb trail
    if (this.rag) { this.p.x = this.rag.hip.x; this.p.z = this.rag.hip.z; }   // the body is where the ragdoll lies
    this.a.apply(); this.obj.position.copy(this.p); if (this.shake > 0) { this.obj.position.x += Math.sin(performance.now() * .09) * .022 * this.shake; } const ry = this.yaw + this.ry; this.vyaw = this.vyaw == null || this.st === 'pair' ? ry : this.vyaw + wrap(ry - this.vyaw) * (1 - Math.exp(-rdt * 22)); this.obj.rotation.y = this.vyaw; if (this.bn > 0) { this.bn -= rdt; this.obj.position.y += Math.sin(Math.max(0, 1 - this.bn / .3) * Math.PI) * .075; } this.obj.updateMatrixWorld(true); this.flinchApply(); if (this.rag) { this.rag.step(Math.min(rdt, 1 / 30)); this.rag.apply(); }
    if (this.cigB) this.smokeFx(fx, rdt);
    let best = null, bs = 0; const sv = this.sv || (this.sv = new T.Vector3()); for (const k in this.tip) { const q = this.tip[k][1].getWorldPosition(V2), pr = this.prev[k] || (this.prev[k] = q.clone()), s = q.distanceTo(pr) / Math.max(rdt, .004); if (s > bs && rdt > 0) { bs = s; best = k; sv.subVectors(q, pr).divideScalar(Math.max(rdt, .004)); } pr.copy(q); }   // sv: the striking fist / foot's velocity, read by the victim in take()
    if (rdt > 0) this.svOk = ['atk', 'counter', 'pair'].includes(this.st) && bs > 2.5;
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
