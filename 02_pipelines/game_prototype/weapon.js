// Street weapons: a bat, a crowbar, a lead pipe, a stop sign off its post, a bottle. They lie around the arena (the crowd throws more in);
// Grab next to one picks it up, Light / Heavy swing it (the wpn* clips), Grab while armed throws it. Every blow wears it down until it breaks,
// and whoever gets knocked down, grabbed or KO'd drops it. Works the same in 1v1 and in the tawuran (G.all).
import * as T from 'three'; import { B, wrap } from './fighter.js';
export const ARMS = {
  bat:     { name: 'BASEBALL BAT', dmg: 1.45, reach: .45, dur: 9,  spd: 1.0,  snd: 'wood',  len: .86 },
  crowbar: { name: 'CROWBAR',      dmg: 1.65, reach: .45, dur: 14, spd: .95,  snd: 'metal', len: .90 },
  pipe:    { name: 'LEAD PIPE',    dmg: 1.55, reach: .35, dur: 11, spd: 1.0,  snd: 'metal', len: .76 },
  sign:    { name: 'STOP SIGN',    dmg: 1.9,  reach: .75, dur: 6,  spd: .82,  snd: 'metal', len: 1.25, heavy: 'launch' },
  bottle:  { name: 'BOTTLE',       dmg: 2.4,  reach: .1,  dur: 1,  spd: 1.08, snd: 'glass', len: .30, react: 'stagger' },
};
const GRIP_PALM = -.022, GRIP_FWD = .012, GRIP_TILT = .87, TYPES = Object.keys(ARMS), DROP = new Set(['air', 'down', 'thrown', 'track', 'held', 'climb', 'getup']), V = new T.Vector3(), V2 = new T.Vector3(), Q = new T.Quaternion();
const std = (c, o = {}) => new T.MeshStandardMaterial({ color: c, roughness: .75, metalness: 0, ...o });
function signTex() {
  const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d'), oct = (r, col) => { g.beginPath(); for (let i = 0; i < 8; i++) { const a = Math.PI / 8 + i * Math.PI / 4; g.lineTo(64 + Math.cos(a) * r, 64 + Math.sin(a) * r); } g.closePath(); g.fillStyle = col; g.fill(); };
  g.fillStyle = '#777'; g.fillRect(0, 0, 128, 128); oct(64, '#eee'); oct(57, '#b3171c'); g.fillStyle = '#f2f2f2'; g.font = 'bold 34px Arial'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('STOP', 64, 66);
  for (let i = 0; i < 260; i++) { g.fillStyle = `rgba(40,30,20,${Math.random() * .25})`; g.fillRect(Math.random() * 128, Math.random() * 128, 1 + Math.random() * 3, 1 + Math.random() * 3); }   // scuffs
  const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; return t;
}
let SIGN;
// every weapon is modelled with the grip at the origin and the business end up +Y
function build(type) {
  const g = new T.Group(), add = (geo, m, x = 0, y = 0, z = 0) => { const o = new T.Mesh(geo, m); o.position.set(x, y, z); o.castShadow = true; g.add(o); return o; };
  if (type === 'bat') {
    const pr = [[0, -.075], [.03, -.075], [.032, -.06], [.016, -.05], [.014, .2], [.022, .42], [.033, .62], [.035, .76], [.03, .785], [0, .79]].map(([r, y]) => new T.Vector2(r, y));
    add(new T.LatheGeometry(pr, 12), std(0xc0904f, { roughness: .6 })); add(new T.CylinderGeometry(.0165, .0165, .2, 10, 1, true), std(0x151515), 0, .03, 0);   // grip tape
  } else if (type === 'crowbar') {
    add(new T.CylinderGeometry(.013, .013, .82, 6), std(0x9e2a20, { metalness: .5, roughness: .5 }), 0, .3, 0);
    const hook = add(new T.TorusGeometry(.045, .013, 6, 10, Math.PI * 1.1), std(0x9e2a20, { metalness: .5, roughness: .5 }), .045, .71, 0); hook.rotation.z = 0;
    const tip = add(new T.BoxGeometry(.03, .06, .008), std(0x55585c, { metalness: .7, roughness: .4 }), 0, -.13, 0); tip.rotation.z = .25;
  } else if (type === 'pipe') {
    const m = std(0x8c8f92, { metalness: .6, roughness: .45 }); add(new T.CylinderGeometry(.021, .021, .78, 10), m, 0, .3, 0);
    add(new T.CylinderGeometry(.028, .028, .07, 10), m, 0, .67, 0); const st = add(new T.CylinderGeometry(.021, .021, .09, 10), m, .05, .67, 0); st.rotation.z = Math.PI / 2;   // the elbow it was ripped off with
    add(new T.CylinderGeometry(.026, .026, .05, 10), m, 0, -.08, 0);
  } else if (type === 'sign') {
    add(new T.BoxGeometry(.032, 1.2, .032), std(0x8a8d90, { metalness: .5, roughness: .5 }), 0, .42, 0);
    SIGN = SIGN || signTex(); const p = add(new T.CylinderGeometry(.24, .24, .01, 8), [std(0x777777), std(0xffffff, { map: SIGN }), std(0x777777, { map: SIGN })], 0, .86, .02); p.rotation.x = Math.PI / 2; p.rotation.y = Math.PI / 8;
  } else {
    const glass = std(0x2e6b38, { roughness: .2, transparent: true, opacity: .8 });
    const pr = [[0, -.04], [.012, -.04], [.013, .07], [.02, .1], [.036, .14], [.037, .29], [.03, .3], [0, .3]].map(([r, y]) => new T.Vector2(r, y));
    add(new T.LatheGeometry(pr, 12), glass); add(new T.CylinderGeometry(.0375, .0375, .07, 12, 1, true), std(0xe8d9a8), 0, .22, 0);   // label
  }
  return g;
}

export class Arms {
  constructor({ S, fx, G, sfx, msg, human }) { this.S = S; this.fx = fx; this.G = G; this.sfx = sfx; this.msg = msg; this.human = human; this.items = []; this.next = 20; this.cap = 3; this.el = document.getElementById('wpn');
    this.ringG = new T.RingGeometry(.26, .33, 32); this.ringG.rotateX(-Math.PI / 2); }
  // ---------------------------------------------------------------- spawning and cleanup
  clear() { for (const w of this.items) { if (w.holder) w.holder.wpn = null; if (w.res) w.res.pickW = null; w.mesh.removeFromParent(); w.ring.removeFromParent(); } this.items = []; if (this.el) this.el.className = ''; }
  reset(fighters, n = 3, cap = n) {
    this.clear(); this.cap = cap; this.next = 16 + Math.random() * 8; for (const f of fighters) { f.wpn = null; f.pickW = null; }
    const bag = [...TYPES].sort(() => Math.random() - .5); for (let i = 0; i < n; i++) { const w = this.make(bag[i % bag.length]), at = this.spot(fighters); this.lay(w, at[0], at[1]); }
  }
  spot(fighters) {   // somewhere open: not on top of anyone, off the platform edge
    for (let k = 0; k < 40; k++) { const x = (Math.random() * 2 - 1) * Math.min(B.x - 1.2, 11), z = Math.max(1.5, B.z0 + .5) + Math.random() * (B.z1 - .5 - Math.max(1.5, B.z0 + .5)); if ((!B.ok || B.ok(x, z, .4)) && fighters.every(f => !f.obj.visible || Math.hypot(f.p.x - x, f.p.z - z) > 1.6) && this.items.every(w => w.st !== 'floor' || w.mesh.position.distanceTo(V.set(x, w.mesh.position.y, z)) > 1.2)) return [x, z]; }
    return [(Math.random() * 2 - 1) * 4, 3.6];
  }
  make(type) {
    const k = ARMS[type], mesh = build(type), ring = new T.Mesh(this.ringG, new T.MeshBasicMaterial({ color: 0xffd23c, transparent: true, opacity: .5, blending: T.AdditiveBlending, depthWrite: false })); ring.renderOrder = 2;
    const w = { type, k, dur: k.dur, mesh, ring, st: 'floor', holder: null, res: null, v: new T.Vector3(), spin: new T.Vector3(), t: 0 }; this.items.push(w); return w;
  }
  lay(w, x, z) {   // flat on the floor, centred on (x, z)
    const yaw = Math.random() * 6.28; w.st = 'floor'; w.holder = null; this.S.add(w.mesh, w.ring); w.mesh.quaternion.setFromEuler(new T.Euler(Math.PI / 2, 0, yaw, 'YXZ'));
    V.set(0, 1, 0).applyQuaternion(w.mesh.quaternion); w.mesh.position.set(x - V.x * w.k.len * .45, w.type === 'sign' ? .035 : .03, z - V.z * w.k.len * .45); w.ring.position.set(x, .02, z); w.ring.visible = true; w.c = [x, z];
  }
  // ---------------------------------------------------------------- holding
  grip(f) {   // where the fist closes, in Hand_R space (the knuckle and thumb bones sit at fixed offsets, so any pose works): handle across the palm, business end out of the thumb side
    const H = f.obj.getObjectByName('Hand_R'); f.obj.updateMatrixWorld(true); const P = n => f.obj.getObjectByName(n).getWorldPosition(new T.Vector3());
    const h = P('Hand_R'), fi = P('Fingers1_R'), th = P('Thumb_R'), d = fi.clone().sub(h).normalize(), t = th.clone().sub(h); t.addScaledVector(d, -t.dot(d)).normalize().negate();   // this rig's Thumb bone sits on the pinky side of the fist axis
    const x = new T.Vector3().crossVectors(t, d).normalize(), g = fi.clone().addScaledVector(d, GRIP_FWD).addScaledVector(x, GRIP_PALM);   // x = the palm normal
    const hq = H.getWorldQuaternion(new T.Quaternion()), hs = H.getWorldScale(new T.Vector3());
    f.gripP = H.worldToLocal(g); const c = Math.cos(GRIP_TILT), sn = Math.sin(GRIP_TILT), y = t.clone().multiplyScalar(c).addScaledVector(d, sn), z = d.clone().multiplyScalar(c).addScaledVector(t, -sn);   // leaned forward over the knuckles: a straight arm swings it flat
    f.gripQ = hq.invert().multiply(new T.Quaternion().setFromRotationMatrix(new T.Matrix4().makeBasis(x, y, z))); f.gripS = 1 / hs.x; f.handR = H;
  }
  near(f, r = .95) { let best = null, bd = r; for (const w of this.items) { if (w.st !== 'floor' || w.res) continue; const d = Math.hypot(w.c[0] - f.p.x, w.c[1] - f.p.z); if (d < bd) { bd = d; best = w; } } return best; }
  pick(f, w) { w.res = f; f.pickW = w; f.go('atk', 'pickup', { fade: .08 }); f.kind = 'grab'; f.move = 'pickup'; f.aim = false; this.sfx('whoosh'); }
  attach(f) {
    const w = f.pickW; f.pickW = null; if (!w || w.st !== 'floor' || w.res !== f || f.wpn) { if (w) w.res = null; return; }
    this.grip(f); w.res = null; w.st = 'held'; w.holder = f; f.wpn = w; w.ring.removeFromParent(); f.handR.add(w.mesh); w.mesh.position.copy(f.gripP); w.mesh.quaternion.copy(f.gripQ); w.mesh.scale.setScalar(f.gripS);
    this.sfx('grab'); if (this.loud(f)) this.msg(w.k.name + '!', '#ffd23c', 700);
  }
  detach(w) { const m = w.mesh; m.getWorldPosition(V); m.getWorldQuaternion(Q); m.removeFromParent(); this.S.add(m); m.position.copy(V); m.quaternion.copy(Q); m.scale.setScalar(1); if (w.holder) w.holder.wpn = null; w.holder = null; }
  drop(f) {   // knocked out of the hand: bounces off to the side
    const w = f.wpn; if (!w) return; const by = f; this.detach(w); w.st = 'fall'; w.from = by; const a = Math.random() * 6.28; w.v.set(Math.cos(a) * 1.6, 2.2, Math.sin(a) * 1.6); w.spin.set(Math.random() * 8, Math.random() * 4, Math.random() * 8);
  }
  toss(f) { f.go('atk', 'wThrow', { fade: .07 }); f.kind = 'heavy'; f.move = 'wThrow'; f.aim = false; this.sfx('whooshBig'); }
  release(f) {
    const w = f.wpn; if (!w) return; this.detach(w); w.st = 'fly'; w.from = f; w.t = 0; const y = f.yaw; w.v.set(Math.sin(y) * 13, .9, Math.cos(y) * 13); w.spin.set(0, 0, 0); w.mesh.position.y = Math.max(w.mesh.position.y, 1.15);
    w.mesh.quaternion.setFromEuler(new T.Euler(Math.PI / 2, 0, -y, 'YXZ')); w.axis = new T.Vector3(Math.cos(y), 0, -Math.sin(y)); w.hit = new Set();
  }
  loud(f) { return !this.G.quiet && (!this.G.brawl || f.pc || f.boss); }
  // ---------------------------------------------------------------- fighting with it
  mod(a, h) {   // the blow of an armed fighter: harder, longer, and it wears the weapon down
    const c = a.a.clip?.name, w = a.wpn; if (!w || !(c?.startsWith('wpn') || c === 'runAtk')) return h; const k = w.k;
    return { ...h, dmg: h.dmg * k.dmg, range: h.range + k.reach, fx: h.fx === 'punch' ? 'kick' : h.fx, react: c === 'wpnH' && k.heavy ? k.heavy : k.react && !['knockdown', 'launch'].includes(h.react) ? k.react : h.react, push: h.push + .1, w };
  }
  struck(a, o, p, r) {
    const w = a.wpn; if (!w || r === 'parry') return; this.sfx(w.k.snd); w.dur -= r === 'hit' ? 1 : .5;
    if (w.dur <= 0) this.shatter(w, p, a);
  }
  shatter(w, p, f) {
    if (w.holder) this.detach(w); w.mesh.removeFromParent(); w.ring.removeFromParent(); this.items = this.items.filter(q => q !== w); const glass = w.type === 'bottle', wood = w.type === 'bat';
    this.sfx(glass ? 'glass' : wood ? 'wood' : 'metal'); const c = glass ? 0x5fae6a : wood ? 0xc0904f : 0x8a8d90;
    for (let i = 0; i < (glass ? 22 : 12); i++) { const a = Math.random() * 6.28, s = 1 + Math.random() * 3; this.fx.one('dust', p, { v: [Math.cos(a) * s, 1 + Math.random() * 3, Math.sin(a) * s], s0: glass ? .05 : .07, s1: .03, life: .5 + Math.random() * .4, g: 9, a: .95, c }); }
    if (f && this.loud(f)) this.msg(glass ? 'BOTTLE SMASHED!' : w.k.name + ' BROKE!', '#ffd23c', 800);
  }
  // ---------------------------------------------------------------- every frame
  tick(dt, rt, fighters) {
    const G = this.G; for (const w of [...this.items]) {
      w.t += dt;
      if (w.st === 'held') { const f = w.holder; if (!f || !f.obj.visible) { this.detach(w); this.lay(w, w.mesh.position.x, w.mesh.position.z); continue; } if (f.ko || DROP.has(f.st) || (f.st === 'pair' && f.isAtk === false)) { this.drop(f); continue; } w.mesh.visible = !(f.st === 'pair' || f.st === 'hold'); continue; }
      if (w.st === 'floor') { w.ring.material.opacity = .28 + .22 * Math.sin(performance.now() * .006); if (w.res && !(w.res.st === 'atk' && w.res.move === 'pickup')) { w.res.pickW = null; w.res = null; } continue; }
      const m = w.mesh; m.position.addScaledVector(w.v, dt); w.v.y -= 9.8 * dt;
      if (w.st === 'fly') {
        w.v.y += 9.8 * dt * .85; m.rotateOnWorldAxis(w.axis, dt * 18);   // a flat, spinning throw
        for (const o of fighters) { if (o === w.from || w.hit.has(o) || !o.obj.visible || !o.hittable || (G.brawl && !G.brawl.ok(w.from, o))) continue; if (Math.hypot(o.p.x - m.position.x, o.p.z - m.position.z) > .6) continue;
          w.hit.add(o); const f = w.from, p = m.position.clone(); p.y = Math.max(p.y, 1.1); f.yaw = f.ang(o); const r = o.take({ dmg: 10 * w.k.dmg, range: 9, react: w.k.heavy ? 'knockdown' : 'stagger', fx: 'heavy', push: .45 }, f, G); if (o.st === 'block') o.yaw = o.ang(f);
          if (r === 'hit') { G.impact(p, 1.2, { stop: .07 }); o.shake = 1.3; this.sfx('heavy'); G.gain(f, 12); f.combo++; f.comboT = 1.5; if (this.loud(f) || this.loud(o)) this.msg('NAILED!', '#ffd23c', 700); } else this.fx.hit(p, .45, 0x9fc4ff);
          this.sfx(w.k.snd); if (w.type === 'bottle' || (w.dur -= 2) <= 0) { this.shatter(w, p, f); break; } w.st = 'fall'; w.v.set(-w.v.x * .12, 2, -w.v.z * .12); w.spin.set(6, 3, 6); break; }
        if (w.st === 'fly' && (Math.abs(m.position.x) > B.x + .6 || m.position.z < B.z0 - .4 || m.position.z > B.z1 + .4 || w.t > 1.2)) { this.sfx(w.k.snd); w.st = 'fall'; w.v.set(-w.v.x * .1, 1.5, -w.v.z * .1); w.spin.set(6, 3, 6); m.position.x = Math.max(-B.x, Math.min(B.x, m.position.x)); m.position.z = Math.max(B.z0 + .2, Math.min(B.z1, m.position.z)); }
        continue;
      }
      // falling: tumble, then settle where it lands (back inside the arena)
      m.rotation.x += w.spin.x * dt; m.rotation.y += w.spin.y * dt; m.rotation.z += w.spin.z * dt;
      if (m.position.y <= .05 && w.v.y < 0) { const x = Math.max(-B.x + .6, Math.min(B.x - .6, m.position.x)), z = Math.max(Math.max(1.5, B.z0 + .5), Math.min(B.z1 - .4, m.position.z)); if (w.type === 'bottle' && w.v.y < -5) { this.shatter(w, m.position.clone()); continue; } if (B.ok && !B.ok(x, z, .2)) { const s = this.spot(fighters); w.v.set(0, 0, 0); this.lay(w, s[0], s[1]); continue; } this.sfx(w.type === 'bat' ? 'wood' : w.type === 'bottle' ? 'block' : 'metal'); this.lay(w, x, z); }
    }
    // the CPU picks up what it walks over
    for (const f of fighters) if (f.obj.visible && !this.human(f) && !f.wpn && !f.pickW && f.st === 'free' && !f.ko && Math.random() < dt * 4) { const w = this.near(f, .8); if (w) this.pick(f, w); }
    // the crowd throws something in now and then
    if (G.introT <= 0 && !G.over && (this.next -= dt) <= 0) { this.next = 18 + Math.random() * 10; if (this.items.length < this.cap) { const w = this.make(TYPES[Math.floor(Math.random() * TYPES.length)]), [x, z] = this.spot(fighters); this.S.add(w.mesh); w.st = 'fall'; w.mesh.position.set(x + (Math.random() < .5 ? -1.5 : 1.5), 3.4, z - 1); w.v.set((x - w.mesh.position.x) / .8, 0, (z - w.mesh.position.z) / .8); w.spin.set(7, 2, 5); this.msg('THE CROWD THROWS IN A ' + w.k.name + '!', '#ffd23c', 1200); } }
    this.hint(fighters);
  }
  want(me, op) {   // CPU: is there a weapon worth walking to?
    if (me.wpn || me.pickW) return null; const w = this.near(me, 3.6); return w && me.dist(op) > 1.5 ? w : null;
  }
  hint(fighters) {
    if (!this.el) return; const p = fighters.find(f => this.human(f) && f.obj.visible); let t = '', c = '';
    if (p?.wpn) { const w = p.wpn; t = `<b>${w.k.name}</b> <i>${'▮'.repeat(Math.ceil(w.dur))}${'▯'.repeat(Math.max(0, w.k.dur - Math.ceil(w.dur)))}</i> <small>GRAB = THROW</small>`; c = 'on'; }
    else if (p && p.st === 'free') { const w = this.near(p); if (w) { t = `<small>GRAB</small> <b>PICK UP ${w.k.name}</b>`; c = 'on'; } }
    if (this.el.className !== c) this.el.className = c; if (this.el.innerHTML !== t) this.el.innerHTML = t;
  }
}
