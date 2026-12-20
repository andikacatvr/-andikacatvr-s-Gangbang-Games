// TAWURAN (gang war): pick any fighter, she brings her own gang; pick a rival gang and fight it out in the sewer, with a few bystanders caught in the middle.
// The hooded crowd NPCs (22_NPC_Crowd) share the fighters' skeleton, so a crew member is simply a Fighter on an NPC body that borrows a fighter's
// move set: your crew fights like you, the rival crew like its boss. Named gang members fight too. Everyone runs through the same Fighter / AI code as 1v1.
import * as T from 'three'; import { clone as skClone } from 'three/examples/jsm/utils/SkeletonUtils.js';
import { Fighter, INFO, B, wrap } from './fighter.js'; import { AI } from './ai.js';

// every fighter belongs to one gang. crew = rival members besides the boss (named members included); hp / pow = rival boss HP multiplier and crew punch; tier scales both crews
export const GANGS = [
  { id: 'concrete', name: 'CONCRETE QUEENS', boss: 'Kristin', members: ['Jini', 'Kirana'], color: 0x5d8dff, crew: 10, hp: 1.4, pow: .52, tier: 0, desc: 'Iron Street brawlers. Elbows, haymakers, a cigarette burn, and one quiet girl who kicks.' },
  { id: 'pit', name: 'PIT DOLLS', boss: 'Sherlyn', members: ['Tifa'], color: 0xff6a5a, crew: 10, hp: 1.7, pow: .53, tier: 1, desc: 'Wrestlers and punks. They grab you and drag you down.' },
  { id: 'blackout', name: 'BLACKOUT GIRLS', boss: 'Brittany', members: ['Nina', 'Cindy'], color: 0xb56bff, crew: 15, hp: 2.0, pow: .4, tier: 2, desc: 'The biggest gang in the city. Kicks from every angle.' },
  { id: 'crows', name: 'NIGHT CROWS', boss: 'Lucius', members: ['Mikell', 'Lee', 'Steve', 'Jacob'], color: 0x8c9bb4, crew: 12, hp: 1.9, pow: .5, tier: 2, desc: 'One pale man, two schoolboys with short fuses, a drifter in black leather, a boxer in gold chains, and their hooded ghosts. Nobody talks, everybody bleeds.' }];
export const gangOf = n => GANGS.find(g => g.boss === n || g.members.includes(n));
export const TEAM = { pc: 0xffcf3c, ally: 0x36c4ff, enemy: 0xff3434, calm: 0xc8c2b4, mad: 0xff9a2a };
const ALLIES = 10, BYSTANDERS = 4, POOL = ALLIES + Math.max(...GANGS.map(g => g.crew)) + BYSTANDERS, R = Math.random;
const NOPUSH = new Set(['down', 'air', 'track', 'climb', 'getup', 'pair', 'held', 'hold', 'thrown']);

// ---------------------------------------------------------------- health ring on the floor under every fighter: team colour, 12 notches, white = damage just taken
const RING = new T.RingGeometry(.34, .45, 72, 1).rotateX(-Math.PI / 2);
const ringMat = () => new T.ShaderMaterial({
  transparent: true, depthWrite: false,
  uniforms: { hp: { value: 1 }, gh: { value: 1 }, sel: { value: 0 }, a: { value: 1 }, t: { value: 0 }, col: { value: new T.Color() } },
  vertexShader: 'varying vec2 q; void main(){ q = position.xz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
  fragmentShader: `uniform float hp, gh, sel, a, t; uniform vec3 col; varying vec2 q;
  void main(){
    float r = length(q), u = fract(atan(q.x, -q.y) / 6.2831853 + 1.);
    float band = smoothstep(.34, .353, r) * smoothstep(.45, .437, r), s = fract(u * 12.), notch = smoothstep(0., .06, s) * smoothstep(1., .94, s);
    vec3 c = vec3(.05); float al = .5;
    if (u < gh) { c = vec3(1.); al = .9; }
    if (u < hp) { c = col * (1.1 + .35 * sel * (.5 + .5 * sin(t * 9.))); al = .95; }
    gl_FragColor = vec4(c, al * band * mix(.25, 1., notch) * a);
  }` });

// a coloured band round the left upper arm: the NPC body has one texture for skin and clothes, so the crew colour goes on a band
function armband(o) {
  const ua = o.getObjectByName('UpperArm_L'), d = o.getObjectByName('LowerArm_L').position.clone(), L = d.length(); d.normalize();
  const m = new T.Mesh(new T.CylinderGeometry(.074, .068, .085, 14, 1, true), new T.MeshStandardMaterial({ roughness: .7, metalness: 0, side: T.DoubleSide }));
  m.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), d); m.position.copy(d).multiplyScalar(L * .4); m.castShadow = true; m.frustumCulled = false; ua.add(m); return m;
}

export class Brawl {
  // o = { S: scene, fx, G: the match, chars: named fighters, npc: [male gltf, female gltf], say(text, colour, ms, big) }
  constructor(o) { Object.assign(this, o); this.pool = []; this.all = []; this.allies = []; this.enemies = []; this.calm = []; this.by = new Map(); this.t = 0; }
  make(i) {
    const o = skClone(this.npc[i % 2].scene); o.visible = false; this.S.add(o);
    const f = new Fighter('Crew', { scene: o }, this.chars.Kristin.c, this.fx, { hp: 40, pow: .55, spd: .95, color: TEAM.enemy, skill: '', ulti: '' });
    f.grunt = true; f.band = armband(o); f.mom = 0; f.tr.o.visible = false; return f;
  }
  ring(f) { if (!f.ring) { f.ring = new T.Mesh(RING, ringMat()); f.ring.renderOrder = 6; f.ring.frustumCulled = false; this.S.add(f.ring); } f.ring.material.uniforms.a.value = 1; f.ring.visible = true; }

  // ---------------------------------------------------------------- one fight: your gang on the left, the rival gang on the right, bystanders in between
  start(rival, pcName, lvl) {
    this.stop(); const C = this.chars, mine = this.mine = gangOf(pcName), k = rival.tier; this.rival = rival; this.lvl = lvl; this.result = null; this.waiting = true; this.lockT = 0; this.pt = 0; this.kos = 0;
    while (this.pool.length < POOL) this.pool.push(this.make(this.pool.length));
    const all = this.all = [], gl = Math.max(0, lvl - 1), calmStyle = ['Nina', 'Cindy', 'Tifa', 'Jini'].find(n => n !== pcName);
    const put = (f, team, x, z, yaw) => {
      f.reset(x, z, yaw); Object.assign(f, { team, tg: null, lastBy: null, fled: false, fleeT: 0, eng: false, nin: {}, grudge: team === 2 ? new Set() : null, mom: 0, thinkT: R() * .4, side: R() < .5 ? 1 : -1, hitWall: false, inp: {} });
      f.dm = f.dm || { p: new T.Vector3(), hittable: false, st: 'none', ko: false }; f.obj.visible = true; f.st = 'intro'; f.a.play('intro', { fade: .01, at: R() * .4 }); this.ring(f); all.push(f); return f; };
    let n = 0; const grunt = (style, info, band) => { const f = this.pool[n++]; f.c = f.a.c = C[style].c; f.a.loco = null; f.i = info; f.tr.m.uniforms.c.value.setHex(info.color); f.band.visible = band != null; if (band != null) f.band.material.color.setHex(band); return f; };
    const named = nm => { const f = C[nm], o = INFO[nm]; f.i0 = o; f.i = { ...o, hp: Math.round(o.hp * .8), pow: o.pow * .75 }; f.lt = true; return f; };   // a named gang member on the AI side: a little softer than in 1v1
    const pc = this.pc = put(C[pcName], 0, -5.4, 3.6, Math.PI / 2); pc.pc = true; pc.ai = null;
    const boss = this.boss = put(C[rival.boss], 1, 8.7, 3.6, -Math.PI / 2); boss.boss = true; boss.maxhp = boss.hp = boss.ghost = Math.round(boss.i.hp * rival.hp); boss.ai = new AI(lvl);
    const ally = { hp: 42 + 4 * k, pow: .5 + .04 * lvl, spd: .96, color: TEAM.ally, skill: '', ulti: '' }, foe = { hp: 42 + 2 * k, pow: rival.pow + .06 * lvl, spd: .95, color: TEAM.enemy, skill: '', ulti: '' }, by = { hp: 34, pow: .5, spd: .97, color: TEAM.calm, skill: '', ulti: '' };
    const mates = [mine.boss, ...mine.members].filter(m => m !== pcName), lts = rival.members;
    this.allies = []; for (let j = 0; j < ALLIES; j++) { const f = put(j < mates.length ? named(mates[j]) : grunt(pcName, ally, mine.color), 0, -8.7 + (j >= 5 ? 1.5 : 0) + (R() - .5) * .3, 1.0 + ((j + 2) % 5) * 1.3, Math.PI / 2); f.ai = new AI(f.lt ? lvl : gl); this.allies.push(f); }
    this.enemies = []; for (let j = 0; j < rival.crew; j++) { const f = put(j < lts.length ? named(lts[j]) : grunt(rival.boss, foe, rival.color), 1, 4.4 + Math.floor(j / 5) * 1.4 + (R() - .5) * .3, 1.0 + ((j + 2) % 5) * 1.3, -Math.PI / 2); f.ai = new AI(f.lt ? lvl : gl); this.enemies.push(f); }
    this.calm = []; for (const [x, z] of [[-1.7, 6.3], [1.3, 6.4], [-.5, .9], [2.4, .8]].slice(0, BYSTANDERS)) { const f = put(grunt(calmStyle, by, null), 2, x, z, Math.atan2(-x, 3.6 - z)); f.ai = new AI(0); this.calm.push(f); }
  }
  stop() {
    for (const f of this.all) { if (f.ring) f.ring.visible = false; f.tr.o.visible = false; if (f.grunt) f.obj.visible = false; if (f.i0) { f.i = f.i0; f.maxhp = f.i.hp; } for (const q of ['pc', 'boss', 'lt', 'i0', 'team', 'tg', 'lastBy', 'fled', 'grudge', 'eng', 'nin', 'ai']) delete f[q]; }
    this.all = []; this.allies = []; this.enemies = []; this.calm = []; this.by = new Map();
  }

  // ---------------------------------------------------------------- who fights whom
  hostile(a, b) {                                        // NPC rule: the two crews always, a bystander only with a crew that hit her
    if (a === b || !b || b.ko || !b.obj.visible) return false;
    if (a.team === 2) return a.grudge.has(b.team); if (b.team === 2) return b.grudge.has(a.team);
    return a.team !== b.team && !a.fled && !b.fled;
  }
  canHit(a, b) { return this.hostile(a, b) || (a.pc && b && b.team === 2 && !b.ko && b.obj.visible); }   // the player can start trouble with anyone
  ok(f, o) { return o && o.obj.visible && !o.ko && (f.pc ? this.canHit(f, o) : this.hostile(f, o)); }
  loud(f) { const pc = this.pc; return f.pc || f.boss || f.tg === pc || (f.lastBy === pc && ['hit', 'air', 'thrown', 'track', 'held'].includes(f.st)); }   // only fights that touch the player get hit-stop, shake and every sound
  look(f) {                                              // what the fighter faces / aims at: the target, or a point ahead when there is none
    const H = this.G.H; if (H && H.a === f) return H.o;
    if (f.tg && f.tg.obj.visible) return f.tg;
    const d = f.dm, s = Math.hypot(f.v.x, f.v.z); let a = f.yaw;
    if (s > .5) a = Math.atan2(f.v.x, f.v.z); else if (!f.pc && f.team !== 1 && !this.pc.ko) a = f.ang(this.pc);
    d.p.set(f.p.x + Math.sin(a) * 3.5, 0, f.p.z + Math.cos(a) * 3.5); return d;
  }
  load(o) { return this.by.get(o)?.length || 0; }
  pick(f) {
    const pc = this.pc;
    if (f.boss) { let best = pc.ko ? null : pc, bs = pc.ko ? 1e9 : f.dist(pc) - 1.8; for (const o of this.all) if (o !== pc && this.hostile(f, o)) { const s = f.dist(o); if (s < bs && s < 1.5) { best = o; bs = s; } } return best; }
    let best = null, bs = 1e9;
    for (const o of this.all) {
      if (!this.hostile(f, o)) continue; let s = f.dist(o);
      if (f.team === 0) s += o.dist(pc) * .3;              // your crew stays round its leader
      if (o.boss && this.waiting) s += 8;                   // nobody rushes a boss who is still watching from the back
      if (o.pc) s -= .6;                                    // rivals love to jump the leader
      s += (o === f.tg ? -.6 : 0) + this.load(o) * .9;      // spread out instead of all piling on one
      if (s < bs) { bs = s; best = o; }
    }
    return best;
  }
  aim(inp) {                                             // the player's lock: nearest in the stick direction, enemies first, calm bystanders only when you walk right into them
    const f = this.pc, mv = Math.hypot(inp.mx || 0, inp.mz || 0) > .3, dir = mv ? Math.atan2(inp.mx, inp.mz) : f.yaw; let best = null, bs = 1e9;
    for (const o of this.all) {
      if (!this.ok(f, o)) continue; const d = f.dist(o); if (d > 9) continue;
      let s = d + Math.abs(wrap(f.ang(o) - dir)) * (mv ? 1.6 : .8); if (o.team === 2 && !o.grudge.has(0)) s += 2.2; if (o === f.tg) s -= .8;
      if (s < bs) { bs = s; best = o; }
    }
    return best;
  }
  cycle() {                                              // Tab: next target by distance, held for 2 s
    const f = this.pc, L = this.all.filter(o => this.ok(f, o) && f.dist(o) < 9).sort((x, y) => f.dist(x) - f.dist(y)); if (!L.length) return;
    f.tg = L[(L.indexOf(f.tg) + 1) % L.length]; this.lockT = 2;
  }
  wake() { if (!this.waiting) return; this.waiting = false; this.say(this.boss.name.toUpperCase() + ' JOINS THE FIGHT!', '#' + this.boss.i.color.toString(16).padStart(6, '0'), 1600); }

  // ---------------------------------------------------------------- every frame, before the fighters move
  think(dt, inp, live) {
    const pc = this.pc, all = this.all;
    if (this.waiting && !this.result && (this.enemies.filter(f => !f.ko).length <= this.enemies.length / 2 || (!pc.ko && pc.dist(this.boss) < 3.2) || this.boss.hp < this.boss.maxhp)) this.wake();
    this.lockT -= dt; this.pt -= dt;
    if (!['hold', 'pair', 'shove'].includes(pc.st) && (!this.ok(pc, pc.tg) || (this.pt <= 0 && this.lockT <= 0 && pc.st !== 'atk'))) { this.pt = .15; pc.tg = this.aim(inp); }
    for (const f of all) {
      if (f.pc || f.ko || !f.obj.visible) continue;
      if (f.fled) { f.fleeT += dt; if (Math.abs(f.p.x) > B.x - .2 || f.fleeT > 5) { f.obj.visible = false; f.tr.o.visible = false; f.ring.visible = false; } continue; }
      f.thinkT -= dt; if (!this.ok(f, f.tg) || f.thinkT <= 0) { f.thinkT = .5 + R() * .5; f.tg = this.pick(f); }
    }
    // only the nearest few on the same target close in; the rest circle and wait their turn
    const by = this.by = new Map(); for (const f of all) if (f.tg && !f.pc && !f.ko && f.obj.visible && !f.fled) { const L = by.get(f.tg) || []; L.push(f); by.set(f.tg, L); }
    for (const [o, L] of by) { L.sort((a, b) => a.dist(o) - b.dist(o)); const K = o.pc ? [2, 3, 4][this.lvl] ?? 3 : 2; L.forEach((f, j) => f.eng = f.boss || j < K); }
    for (const f of all) f.nin = !f.pc && !f.ko && f.obj.visible && (live || f.fled) ? this.input(f, dt) : {};
  }
  input(f, dt) {
    const i = {}, o = f.tg, mv = (x, z, run, k = 1) => { const l = Math.hypot(x, z) || 1; i.mx = x / l * k; i.mz = z / l * k; i.run = run; };
    if (f.fled) { mv(Math.sign(f.p.x) || 1, (3.6 - f.p.z) * .2, true); return i; }
    if (!o) { const pc = this.pc; if (f.team === 0 && !pc.ko) { const d = f.dist(pc); if (d > 2.6) mv(pc.p.x - f.p.x - 1.2, pc.p.z - f.p.z + f.side * .9, d > 5); } return i; }
    if (f.boss && this.waiting) return i;
    if (!f.eng) {
      const d = f.dist(o), a = f.ang(o), x = Math.sin(a), z = Math.cos(a); if ((f.swT = (f.swT || 0) - dt) <= 0) { f.swT = 1 + R() * 2; f.side = -f.side; }
      const near = d < 2.2 ? -1 : d > 3.1 ? 1 : 0; mv(x * near + z * f.side * .6, z * near - x * f.side * .6, d > 5, near ? 1 : .55); if (o.st === 'atk' && d < 2 && R() < .5) { i.block = true; }
      return i;
    }
    const j = f.ai.think(f, o, this.G, dt); if (f.grunt) j.grab = j.skill = j.ulti = false; if (!o.pc) j.grab = j.ulti = false; return j;
  }

  // ---------------------------------------------------------------- a blow lands on everyone in its arc (up to 3), the attacker's target first
  contact(a, h) {
    const G = this.G, grab = h.react === 'grab', L = [];
    for (const o of this.all) if (o !== a && o.obj.visible && (a.pc ? this.canHit(a, o) : this.hostile(a, o))) L.push(o);
    L.sort((x, y) => (x === a.tg ? 0 : 1) - (y === a.tg ? 0 : 1) || a.dist(x) - a.dist(y));
    let n = 0; for (const o of L) {
      if (grab && !(a.pc || o.pc)) continue;
      if (!G.hit1(a, o, h)) continue; n++; this.struck(o, a); if (grab) { a.tg = o; break; } if (n >= 3) break;
    }
  }
  struck(o, a) {
    o.lastBy = a; if (o.boss) this.wake();
    if (o.team === 2 && !o.grudge.has(a.team)) {             // hit a bystander and she (and maybe her friends) remember it
      o.grudge.add(a.team); o.tg = a; o.thinkT = 1.5;
      if (a.pc) { this.say('BYSTANDER IS MAD!', '#ff9a2a', 900); for (const q of this.calm) if (q !== o && !q.ko && q.dist(o) < 3.5 && R() < .5) q.grudge.add(a.team); }
    } else if (!o.pc && !o.boss && this.hostile(o, a) && R() < .6) { o.tg = a; o.thinkT = 1.2; }   // turn on whoever hit you
  }
  ko(f, by) {
    const G = this.G; if (this.result) return;
    if (f.pc) { this.result = 'lose'; G.over = true; G.overT = 0; G.winner = by && !by.ko ? by : this.boss; G.sl = { t: 1.5, v: .22 }; this.say('JUMPED!', '#ff3b2e', 2000, true); return 'big'; }
    if (f.boss) {
      this.result = 'win'; G.over = true; G.overT = 0; G.winner = this.pc; G.sl = { t: 1.5, v: .22 }; this.say('BOSS DOWN!', '#ffcf3c', 2000, true);
      for (const e of this.enemies) if (!e.ko) { e.fled = true; e.tg = null; } for (const q of this.calm) q.grudge.clear(); return 'big';
    }
    if (by?.pc) this.kos++;
    if (f.team === 1) { const left = this.enemies.filter(e => !e.ko).length; if (by?.pc || left === 0) this.say(left ? left + ' LEFT' : 'CREW WIPED OUT!', '#ff6b5b', 800); }
    else if (f.team === 0 && !this.allies.some(e => !e.ko)) this.say('YOUR CREW IS DOWN!', '#36c4ff', 1400);
  }
  celebrate() {
    const win = this.result === 'win';
    for (const f of this.all) if (f.obj.visible && !f.ko && !f.fled && !f.pc && f.st === 'free' && f.team === (win ? 0 : 1)) { f.st = 'win'; f.a.play('cheer', { fade: .3, at: R() }); }
  }

  // ---------------------------------------------------------------- after the fighters move
  separate() {
    const L = this.all.filter(f => f.obj.visible && !NOPUSH.has(f.st));
    for (let i = 0; i < L.length; i++) for (let j = i + 1; j < L.length; j++) {
      const a = L[i], b = L[j], d = a.dist(b); if (d >= .58) continue; const u = (.58 - d) / 2, g = d > 1e-4 ? a.ang(b) : R() * 6.28;
      a.slide(-Math.sin(g) * u, -Math.cos(g) * u); b.slide(Math.sin(g) * u, Math.cos(g) * u);
    }
  }
  rings(rt) {
    this.t += rt; const tg = this.pc.tg;
    for (const f of this.all) {
      const r = f.ring, u = r.material.uniforms; if (!f.obj.visible) { r.visible = false; continue; }
      u.a.value += ((f.ko ? (f.st === 'down' ? 0 : .7) : 1) - u.a.value) * Math.min(1, rt * 2.5); r.visible = u.a.value > .02; if (!r.visible) continue;
      r.position.set(f.p.x, Math.max(f.p.y, -1.2) + .035, f.p.z);
      u.col.value.setHex(TEAM[f.pc ? 'pc' : f.team === 0 ? 'ally' : f.team === 1 ? 'enemy' : f.grudge.size ? 'mad' : 'calm'], T.LinearSRGBColorSpace);
      u.hp.value = f.hp / f.maxhp; u.gh.value = f.ghost / f.maxhp; const sel = f === tg ? 1 : 0; u.sel.value = sel; u.t.value = this.t;
      const s = (f.boss ? 1.35 : f.pc ? 1.12 : f.lt ? 1.15 : 1) * (sel ? 1.08 + .04 * Math.sin(this.t * 8) : 1); r.scale.set(s, 1, s);
    }
  }
  counts() { return [this.allies.filter(f => !f.ko).length, this.enemies.filter(f => !f.ko && !f.fled).length + (this.boss.ko ? 0 : 1)]; }
}
