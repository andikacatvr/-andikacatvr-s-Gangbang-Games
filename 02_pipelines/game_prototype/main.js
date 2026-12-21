import * as T from 'three'; import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'; import { clone as skClone } from 'three/examples/jsm/utils/SkeletonUtils.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js'; import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js'; import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js'; import { FilmPass } from 'three/examples/jsm/postprocessing/FilmPass.js'; import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js'; import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { readClips, rootAt, Animator } from './anim.js'; import { Fighter, INFO, CATS, B, wrap, clamp, BTN } from './fighter.js'; import { AI } from './ai.js'; import { Crowd } from './crowd.js'; import { FX } from './fx.js'; import * as snd from './audio.js'; import { makeRoom, makeBoard } from './room.js'; import { Brawl, GANGS, gangOf } from './gang.js'; import { Arms } from './weapon.js'; import { makeLamps, makeHighlight, makePlayerSpot } from './lamps.js';
const $ = s => document.querySelector(s), NAMES = Object.keys(INFO), V = new T.Vector3(), V2 = new T.Vector3(), hex = c => '#' + c.toString(16).padStart(6, '0');
const bytes = id => { const s = atob(document.getElementById(id).textContent.trim()), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a.buffer; };

// ================================================================== renderer, light, stage
const R = new T.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' }); R.setPixelRatio(Math.min(devicePixelRatio, 1.25)); R.shadowMap.enabled = true; R.shadowMap.type = T.PCFShadowMap; $('#view').appendChild(R.domElement);
const S = new T.Scene(), BG = new T.Color(0x050607); S.background = BG; const cam = new T.PerspectiveCamera(42, 1, .08, 160), fx = new FX(S);
const hemi = new T.HemisphereLight(0xfff3da, 0x7c8690, 2.9), key = new T.DirectionalLight(0xfff0d0, 2.3), rim = new T.DirectionalLight(0x9db8ff, 1.3); rim.position.set(-3, 3, -6); key.castShadow = true; key.shadow.mapSize.set(512, 512); Object.assign(key.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 1, far: 16 }); key.shadow.bias = -.0008; key.shadow.normalBias = .02; S.add(hemi, key, key.target, rim);
const floor = new T.Mesh(new T.PlaneGeometry(52, 8), new T.ShadowMaterial({ opacity: .62 })); floor.rotation.x = -Math.PI / 2; floor.position.set(0, .012, 4); floor.receiveShadow = true; S.add(floor);
const ROOM = makeRoom(); ROOM.group.visible = false; S.add(ROOM.group);
const BOARDS = {}, HL = new T.Vector3(), HR = new T.Vector3();
function holdBoard(n) { const f = chars[n]; let b = BOARDS[n]; if (!b) { b = BOARDS[n] = makeBoard(n, INFO[n].style, NAMES.indexOf(n) + 1); b.userData.hl = f.obj.getObjectByName('Hand_L'); b.userData.hr = f.obj.getObjectByName('Hand_R'); S.add(b); }
  const on = G.mode === 'select' && f.obj.visible && f.a.clip?.name === 'mugshot'; b.visible = on; if (!on) return; f.obj.updateMatrixWorld(true); b.userData.hl.getWorldPosition(HL); b.userData.hr.getWorldPosition(HR);
  b.position.copy(HL).add(HR).multiplyScalar(.5); b.position.x += Math.sin(f.yaw) * .06; b.position.z += Math.cos(f.yaw) * .06; b.position.y -= .115; b.rotation.set(0, f.yaw, 0); }
const comp = new EffectComposer(R), bloom = new UnrealBloomPass(new T.Vector2(256, 256), .45, .4, .93); comp.addPass(new RenderPass(S, cam)); comp.addPass(bloom); comp.addPass(new FilmPass(.38, false));
const pixel = new ShaderPass({ uniforms: { tDiffuse: { value: null }, res: { value: new T.Vector2(1, 1) }, px: { value: 3 } }, vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
  fragmentShader: `uniform sampler2D tDiffuse; uniform vec2 res; uniform float px; varying vec2 vUv;
  void main(){ vec3 c = texture2D(tDiffuse, vUv).rgb;
    c = pow(c, vec3(1.3)) * vec3(1.0, .9, .76) * .95;                                      // warm, dark night grade (no pixelation)
    gl_FragColor = vec4(c, 1.); }` });
comp.addPass(pixel); comp.addPass(new OutputPass());   // night colour grade   // snow map only: LED bloom + film grain
const resize = () => { const w = innerWidth, h = innerHeight; R.setSize(w, h); comp.setPixelRatio(R.getPixelRatio()); comp.setSize(w, h); pixel.uniforms.res.value.set(w * R.getPixelRatio(), h * R.getPixelRatio()); pixel.uniforms.px.value = Math.round(3 * R.getPixelRatio()); cam.aspect = w / h; cam.updateProjectionMatrix(); }; addEventListener('resize', resize); resize();
const draw = () => G.map === 'snow' ? comp.render() : R.render(S, cam);
function barricades() {
  const c = document.createElement('canvas'); c.width = 256; c.height = 32; const g = c.getContext('2d'); g.fillStyle = '#c9c2ae'; g.fillRect(0, 0, 256, 32); g.fillStyle = '#b8371f'; for (let x = -32; x < 256; x += 64) { g.beginPath(); g.moveTo(x, 32); g.lineTo(x + 32, 0); g.lineTo(x + 64, 0); g.lineTo(x + 32, 32); g.fill(); } const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace;
  const pm = new T.MeshBasicMaterial({ map: t, color: 0xb0a890 }), lm = new T.MeshBasicMaterial({ color: 0x2e2a24 }), m = []; for (const s of [-1, 1]) for (const z of [1.45, 3.6, 5.75]) { for (const y of [.55, .95]) { const b = new T.Mesh(new T.BoxGeometry(.05, .2, 1.9), pm); b.position.set(s * 9.95, y, z); m.push(b); } for (const dz of [-.75, .75]) for (const dx of [-.16, .16]) { const l = new T.Mesh(new T.BoxGeometry(.05, 1.1, .07), lm); l.position.set(s * 9.95 + dx, .53, z + dz); l.rotation.z = dx * 1.7; m.push(l); } } const grp = new T.Group(); grp.add(...m); S.add(grp); barGrp = grp; return [pm, lm];
}
const ui = { msg(t, c = '#fff', ms = 900, big = false) { if (G.quiet) return; const e = document.createElement('div'); e.className = 'msg' + (big ? ' big' : ''); e.textContent = t; e.style.color = c; const q = $('#msgs'); q.appendChild(e); while (q.children.length > 2) q.firstChild.remove(); setTimeout(() => e.remove(), ms); } };

// ================================================================== trains
class Trains {
  constructor(gltf) { this.m = new T.AnimationMixer(gltf.scene); this.m.clipAction(gltf.animations[0]).play(); this.n = gltf.scene.getObjectByName('Train_A'); this.b = gltf.scene.getObjectByName('Train_B'); this.t = 17; this.v = 0; this.x = 0; this.said = -1; }
  update(dt) { const o = this.n.position.x, ob = this.b.position.x; this.t += dt; const k = Math.floor(this.t / 24), p = this.t % 24; this.m.setTime(p); this.x = this.n.position.x; if (dt > 0) { const v = (this.x - o) / dt; this.v = Math.abs(v) > 60 ? 0 : v; } const near = x => Math.max(0, 1 - Math.max(0, Math.abs(x) - 23) / 60), vb = Math.abs(ob - this.b.position.x) / Math.max(dt, .001); snd.train(near(this.x) * Math.min(1, Math.abs(this.v) / 13) * .7 + near(this.b.position.x) * (vb > 1 && vb < 60 ? .4 : 0)); if (G.on && p > .7 && this.said !== k) { this.said = k; snd.sfx('chime'); this.hornAt = this.t + 1.5; } if (this.hornAt && this.t > this.hornAt) { this.hornAt = 0; if (G.on) snd.sfx('horn'); } }
  at(x, lead = 0) { return Math.abs(x - this.x) < 23.2 + lead * Math.abs(this.v); }
  hitsTrack(x, lead = 0) { return (Math.abs(this.v) > 1.5 || lead === 0) && this.at(x, lead); }
}

// ================================================================== sewer flood: the map's own 24 s loop drives the water and the pipes
class Flood {
  constructor(gltf) { this.m = new T.AnimationMixer(gltf.scene); this.m.clipAction(gltf.animations[0]).play(); this.w = gltf.scene.getObjectByName('Water'); this.g = [1, 2, 3].map(k => gltf.scene.getObjectByName('Gush_' + k)); this.e = gltf.scene.getObjectByName('Sewer_Map').userData; this.t = 4; this.said = -1; this.level = 0; this.x = 0; this.v = 0;
    this.mats = new Set(); gltf.scene.traverse(o => { if (o.isMesh && /water|gush/.test(o.material.name)) { this.mats.add(o.material); o.material.map.wrapS = o.material.map.wrapT = T.RepeatWrapping; o.renderOrder = 2; } }); }
  reset() { this.t = 4; this.said = -1; }
  update(dt) {
    this.t += dt; const L = this.e.loop || 24, k = Math.floor(this.t / L), p = this.t % L; this.m.setTime(p); this.level = Math.max(0, this.w.position.y); this.w.visible = this.w.position.y > -.01; const gush = this.g[0].scale.y > .05;
    for (const m of this.mats) m.map.offset.y -= dt * (m.name.includes('gush') ? 1.6 : .015);
    G.wade = 1 - .3 * Math.min(1, Math.max(0, (this.level - .1) / .3)); snd.train(gush ? .55 : this.level > .1 ? .12 : 0);
    if (G.on && p > (this.e.warn || 10.8) && this.said !== k) { this.said = k; ui.msg('⚠ WATER RISING!', '#8fe0ff', 2400); snd.sfx('chime'); }
    if (gush && Math.random() < dt * 22) { const o = this.g[Math.floor(Math.random() * 3)]; V.set(0, 0, .95).applyQuaternion(o.quaternion); o.getWorldPosition(V2); const d = o.name === 'Gush_3' ? [1.15, 0] : [0, 1.15]; fx.splash(V2.set(V2.x + d[0], Math.max(.03, this.level), V2.z + d[1]), .35); }
  }
  at() { return false; } hitsTrack() { return false; }
}
// ================================================================== subway car: the map's 40 s loop slides the world past the car (station -> tunnel -> station)
class Ride {
  constructor(gltf) { this.m = new T.AnimationMixer(gltf.scene); this.m.clipAction(gltf.animations[0]).play(); this.e = gltf.scene.getObjectByName('Train_Map').userData; this.near = gltf.scene.getObjectByName('Near'); this.t = 2; this.said = {}; this.x = 0; this.v = 0; this.a = 0; this.dim = 1; this.fl = 0;
    gltf.scene.traverse(o => { if (o.isMesh && /glass/.test(o.material.name)) o.renderOrder = 2; }); }
  reset() { this.t = 2; this.said = {}; this.fl = 0; this.dim = 1; }
  push() { return -this.a * .09; }                                              // inertia: pulling out pushes everyone back, braking forward
  speed(p) { const e = this.e, s = (a, b) => { const t = clamp((p - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }; return e.vmax * (s(e.depart, e.cruise) - s(e.brake, e.stop)); }
  update(dt) {
    this.t += dt; const e = this.e, k = Math.floor(this.t / e.loop), p = this.t % e.loop; this.m.setTime(p);
    this.v = this.speed(p); this.a = (this.speed(p + .05) - this.speed(p - .05)) / .1; const r = this.v / e.vmax;
    snd.train(.06 + .5 * r); if (G.on) { if (r > .1) G.shake = Math.max(G.shake, .006 + .01 * r); if (r > .5 && Math.random() < dt * .6) G.shake = Math.max(G.shake, .035); }
    const say = (id, at, f) => { if (G.on && p >= at && this.said[id] !== k) { this.said[id] = k; f(); } };
    say('close', e.close[0] - .6, () => { ui.msg('⚠ DOORS CLOSING', '#ffd23c', 1800); snd.sfx('chime'); });
    say('go', e.depart, () => { ui.msg('TRAIN DEPARTING!', '#ffd23c', 1600); snd.sfx('horn'); });
    say('other', e.other[0] + 1.2, () => { snd.sfx('whooshBig'); G.shake = Math.max(G.shake, .08); });
    say('brake', e.brake, () => { ui.msg('⚠ TRAIN BRAKING!', '#ff8a3c', 1600); snd.sfx('metal'); });
    say('arrive', e.stop + .3, () => { ui.msg('IRON STREET STATION', '#ffffff', 1600); snd.sfx('chime'); });
    if (this.fl > 0) { this.fl -= dt; this.dim = this.fl > 0 && Math.sin(this.fl * 55) > .1 ? .3 : 1; } else { this.dim = 1; if (r > .8 && Math.random() < dt * .07) this.fl = .45; }
    this.near.visible = cam.position.z < 5.0;                                    // camera-side benches only while the camera is inside the car
  }
  at() { return false; } hitsTrack() { return false; }
}
// ================================================================== snowy square: blizzard gusts every 30 s (fog thickens, wind shoves), screens cycle ads, signals, falling snow
class Blizzard {
  constructor(gltf) {
    const sc = gltf.scene; this.m = new T.AnimationMixer(sc); this.m.clipAction(gltf.animations[0]).play(); this.e = sc.getObjectByName('Snow_Map').userData; this.t = 3; this.said = -1; this.x = 0; this.v = 0; this.wind = 0; this.gust = 0;
    this.scr = []; this.steam = []; sc.traverse(o => { if (o.isMesh) { const n = o.material.name; if (/screen/.test(n) && !this.scr.includes(o.material)) { o.material.map.wrapT = T.RepeatWrapping; o.material.fog = false; this.scr.push(o.material); } if (/halo|pool/.test(n)) { o.material.blending = T.AdditiveBlending; o.material.depthWrite = false; o.material.fog = false; o.renderOrder = 3; this.halo = o.material; } if (/steam/.test(n)) { o.material.map.wrapT = T.RepeatWrapping; o.material.depthWrite = false; o.renderOrder = 2; if (!this.steam.includes(o.material)) this.steam.push(o.material); } } });
    this.sig = ['Sig_G', 'Sig_Y', 'Sig_R', 'Sig_W'].map(n => sc.getObjectByName(n)); this.suv = sc.getObjectByName('SUV_Lights'); this.bar = sc.getObjectByName('Barrier_Lights'); this.alarmT = 0;
    this.pal = [0xff2f6a, 0x2f8dff, 0xffa31f, 0x7a3cff, 0x18e0c0, 0xff4a20].map(c => new T.Color(c)); this.cA = new T.Color(); this.cB = new T.Color();   // LED spill on the fighters, changes with the ads
    this.lA = new T.PointLight(0xffffff, 45, 0, 2); this.lA.position.set(-9.5, 4.5, 1.5); this.lB = new T.PointLight(0xffffff, 45, 0, 2); this.lB.position.set(9.5, 4.5, 2); this.lC = new T.PointLight(0xffffff, 18, 0, 2); this.lC.position.set(0, 4, -2); sc.add(this.lA, this.lB, this.lC);
    this.spill = ['Spill_L', 'Spill_R'].map(n => { const o = sc.getObjectByName(n), m = o.children[0]?.material || o.material, c = m.clone(); o.traverse(q => { if (q.isMesh) q.material = c; }); return c; });
    const N1 = 5200, N = N1 + 6000, p = new Float32Array(N * 3); for (let i = 0; i < N; i++) { const far = i >= N1; p[i * 3] = (Math.random() - .5) * (far ? 27 : 30); p[i * 3 + 1] = Math.random() * (far ? 24 : 12); p[i * 3 + 2] = far ? -4 - Math.random() * 40 : (Math.random() - .5) * 26; }
    const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(p, 3)); this.col = new Float32Array(N * 3).fill(.6); g.setAttribute('color', new T.BufferAttribute(this.col, 3)); const c = document.createElement('canvas'); c.width = c.height = 32; const x = c.getContext('2d'), gr = x.createRadialGradient(16, 16, 0, 16, 16, 16); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(.4, 'rgba(255,255,255,.55)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); x.fillStyle = gr; x.fillRect(0, 0, 32, 32);
    this.flakes = new T.Points(g, new T.PointsMaterial({ size: .04, map: new T.CanvasTexture(c), transparent: true, depthWrite: false, vertexColors: true, blending: T.AdditiveBlending })); this.flakes.frustumCulled = false; sc.add(this.flakes); this.N = N; this.N1 = N1;
    // LED emitters (from the map): each screen tints the snow in front of it and throws a soft beam of light into the air
    this.off = { A: 0, B: 3.5, C: 1.75, D: 5.25 }; this.em = (this.e.emit || []).map(e => ({ ...e, P: new T.Vector3(...e.p), Nn: new T.Vector3(...e.n), r2: Math.max(9, new T.Vector3(...e.u).length() * new T.Vector3(...e.v).length() * .45), c: new T.Color() }));
    this.beams = this.em.map(e => { const P = e.P, U = new T.Vector3(...e.u).multiplyScalar(.5), Vv = new T.Vector3(...e.v).multiplyScalar(.5), L = 7 + Math.sqrt(e.r2) * .8, end = P.clone().addScaledVector(e.Nn, L).add(new T.Vector3(0, -L * .35, 0)), q = [];
      for (const [a, b] of [[1, 1], [1, -1], [-1, -1], [-1, 1]]) q.push(P.clone().addScaledVector(U, a).addScaledVector(Vv, b), end.clone().addScaledVector(U, a * 1.7).addScaledVector(Vv, b * 1.7));
      const pos = [], col = []; for (let k = 0; k < 4; k++) { const a0 = q[k * 2], a1 = q[k * 2 + 1], b0 = q[((k + 1) % 4) * 2], b1 = q[((k + 1) % 4) * 2 + 1]; for (const v of [a0, b0, b1, a0, b1, a1]) { pos.push(v.x, v.y, v.z); const s0 = v === a0 || v === b0 ? 1 : 0; col.push(s0, s0, s0); } }
      const bg = new T.BufferGeometry(); bg.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); bg.setAttribute('color', new T.Float32BufferAttribute(col, 3)); const m = new T.MeshBasicMaterial({ vertexColors: true, transparent: true, blending: T.AdditiveBlending, depthWrite: false, side: T.DoubleSide, fog: false });
      const mesh = new T.Mesh(bg, m); mesh.frustumCulled = false; mesh.renderOrder = 4; sc.add(mesh); const d = P.distanceTo(new T.Vector3(0, 2, 10)); e.fade = Math.exp(-((.012 * d) ** 2)); return m; });
    this.el = sc.getObjectByName('ElTrain'); this.el.visible = false;
    const NS = 2600, sp = new Float32Array(NS * 6); for (let i = 0; i < NS; i++) { sp[i * 6] = (Math.random() - .5) * 20; sp[i * 6 + 1] = Math.random() * 8; sp[i * 6 + 2] = (Math.random() - .5) * 14; }
    const sg = new T.BufferGeometry(); sg.setAttribute('position', new T.BufferAttribute(sp, 3)); this.streak = new T.LineSegments(sg, new T.LineBasicMaterial({ color: 0xb8c8e8, transparent: true, opacity: .25, blending: T.AdditiveBlending, depthWrite: false })); this.streak.frustumCulled = false; sc.add(this.streak); this.NS = NS;
    const NP = 500, pp = new Float32Array(NP * 3), pc = new Float32Array(NP * 3); this.ph = new Float32Array(NP); for (let i = 0; i < NP; i++) { this.ph[i] = Math.random(); pp[i * 3] = (Math.random() - .5) * 22; pp[i * 3 + 1] = .03; pp[i * 3 + 2] = Math.random() * 12 - 3; }
    const rc = document.createElement('canvas'); rc.width = rc.height = 32; const rx = rc.getContext('2d'); rx.strokeStyle = 'rgba(255,255,255,.9)'; rx.lineWidth = 2.5; rx.beginPath(); rx.ellipse(16, 16, 13, 13, 0, 0, 7); rx.stroke(); rx.fillStyle = 'rgba(255,255,255,.6)'; rx.fillRect(14, 14, 4, 4);
    const pg = new T.BufferGeometry(); pg.setAttribute('position', new T.BufferAttribute(pp, 3)); pg.setAttribute('color', new T.BufferAttribute(pc, 3)); this.splash = new T.Points(pg, new T.PointsMaterial({ size: .16, map: new T.CanvasTexture(rc), transparent: true, depthWrite: false, vertexColors: true, blending: T.AdditiveBlending })); this.splash.frustumCulled = false; sc.add(this.splash); this.NP = NP; this.fl = 0;
    this.boltM = new T.MeshBasicMaterial({ color: 0xdfe8ff, transparent: true, opacity: 0, blending: T.AdditiveBlending, depthWrite: false, side: T.DoubleSide, fog: false }); this.bolt = new T.Mesh(new T.BufferGeometry(), this.boltM); this.bolt.frustumCulled = false; this.bolt.renderOrder = 5; sc.add(this.bolt); this.nx = 5; this.th = -1; this.re = -1;
    this.fog = new T.FogExp2(0x12131a, .012); this.bg = this.fog.color; this.hemi = 1.5; this.key = 1.4; this.prev = new Map();
  }
  reset() { this.t = 3; this.said = -1; this.gust = 0; this.wind = 0; }
  strike() {   // a jagged bolt (with a couple of forks) somewhere over the city, a double flash, thunder a moment later
    const pos = [], seg = (a, b, w) => { const d = new T.Vector3().subVectors(b, a), sd = new T.Vector3(-d.y, d.x, 0).normalize().multiplyScalar(w); for (const v of [a.clone().sub(sd), a.clone().add(sd), b.clone().add(sd), a.clone().sub(sd), b.clone().add(sd), b.clone().sub(sd)]) pos.push(v.x, v.y, v.z); };
    const side = Math.random() < .5 ? -1 : 1, x0 = side * (25 + Math.random() * 45), z0 = -55 - Math.random() * 50, run = (x, y, z, n, w, dy) => { let p = new T.Vector3(x, y, z); for (let i = 0; i < n; i++) { const q = p.clone().add(new T.Vector3((Math.random() - .5) * 7, -dy * (.6 + Math.random() * .8), (Math.random() - .5) * 3)); seg(p, q, w); if (w > .2 && Math.random() < .18) run(q.x, q.y, q.z, 4, w * .45, dy * .8); p = q; } };
    if (Math.random() < .6) {   // most bolts hit the street right behind the fight (between the el and the screen building), so they show in the fight camera
      const gx = (Math.random() < .5 ? -1 : 1) * (2 + Math.random() * 7), gz = -11 - Math.random() * 3; let p = new T.Vector3(gx + (Math.random() - .5) * 10, 75, gz);
      for (let i = 1; i <= 14; i++) { const t = i / 14, q = i === 14 ? new T.Vector3(gx, 0, gz) : new T.Vector3(p.x + (gx - p.x) * .25 + (Math.random() - .5) * 3.5, 75 * (1 - t) + (Math.random() - .5) * 2, gz + (Math.random() - .5) * 1.5); seg(p, q, .22); if (i < 11 && Math.random() < .3) run(q.x, q.y, q.z, 3, .1, 3.5); p = q; }
      V.set(gx, .3, gz); fx.hit(V, 2.6, 0xc8dcff); fx.dust(V, 1.6, 0x9fb0c8); }
    else run(x0, 95, z0, 14, .9, 5.5);
    const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); this.bolt.geometry.dispose(); this.bolt.geometry = g;
    this.fl = 1; this.re = .12 + Math.random() * .1; this.th = .4 + Math.random() * 1.2; this.nx = (this.gust > .3 ? 2.5 : 7) + Math.random() * 8; }
  push() { return this.wind * .55; }
  alarm() { if (this.alarmT <= 0) { this.alarmT = 4; snd.sfx('alarm'); ui.msg('CAR ALARM!', '#ffb030', 1000); } }
  update(dt) {
    this.t += dt; const L = this.e.loop || 24; this.m.setTime(this.t % L);
    const ge = this.e.gust_every || 30, gl = this.e.gust_len || 7, gp = this.t % ge, k = Math.floor(this.t / ge), on = gp > ge - gl - 1.2 ? Math.min(1, (gp - (ge - gl - 1.2)) / 1.2) * Math.min(1, (ge - gp) / 1.5) : 0;
    this.gust += (on - this.gust) * Math.min(1, dt * 2.5); const dir = k % 2 ? -1 : 1; this.storm = .35 + .65 * this.gust; this.wind = (this.gust * dir + .3 * Math.sin(this.t * .13)) * (1 + .35 * Math.sin(this.t * 3.1)); this.windV = .45 * dir * (1 - this.gust) + this.wind;
    if (G.on && gp > ge - gl - 1.2 && this.said !== k) { this.said = k; ui.msg('⚠ DOWNPOUR!', '#cfe0ff', 2200); this.strike(); }
    const ep0 = (this.t + 20) % 32, xx0 = ep0 < 7.5 ? (-120 + 240 * ep0 / 7.5) : 999, rum = Math.max(0, 1 - Math.abs(xx0) / 90) * .55;
    this.fog.density = .016 + .022 * this.gust; bloom.strength = .5 + .35 * this.gust; const tc = this.lA.color, tk = .07 * (1 - .5 * this.gust); this.fog.color.setRGB(.07 + .16 * this.gust + tc.r * tk, .075 + .17 * this.gust + tc.g * tk, .1 + .19 * this.gust + tc.b * tk); snd.train(Math.max(.16 + .4 * this.gust, rum)); if (G.on && this.gust > .3) G.shake = Math.max(G.shake, .01 * this.gust);
    for (const m of this.scr) m.map.offset.y = Math.floor((this.t + (this.off[m.name.slice(-1)] || 0)) / 7) % 4 * .25;
    const lk = 1 + .6 * this.gust; for (const [i, e] of this.em.entries()) { const f = Math.floor((this.t + (this.off[e.m] || 0)) / 7) % 4, cc = this.e.avg?.[e.m]?.[e.s]?.[f] || [1, 1, 1]; e.c.setRGB(cc[0], cc[1], cc[2]); this.beams[i].color.copy(e.c).multiplyScalar(.045 * e.fade * lk); }
    // the el train: crosses overhead every 32 s
    const ep = (this.t + 20) % 32; this.el.visible = ep < 7.5; if (this.el.visible) { const d = Math.floor((this.t + 20) / 32) % 2 ? -1 : 1, xx = d * (-120 + 240 * ep / 7.5); this.el.position.x = xx; if (G.on && Math.abs(xx) < 45) G.shake = Math.max(G.shake, .006); }
    const st = (this.t / 3.5) | 0, fr = Math.min(1, (this.t % 3.5) / .6), flash = 1 + .5 * Math.max(0, 1 - (this.t % 3.5) / .25);
    this.cA.copy(this.pal[st % 6]).lerp(this.pal[(st + 1) % 6], 0).lerp(this.pal[(st + 3) % 6], 1 - fr).lerp(this.pal[st % 6], fr); this.cB.copy(this.pal[(st + 2) % 6]);
    this.lA.color.lerp(this.cA, Math.min(1, dt * 3)); this.lB.color.lerp(this.cB, Math.min(1, dt * 3)); this.lC.color.copy(this.lA.color).lerp(this.lB.color, .5);
    const lit = (1 - .55 * this.gust) * flash; this.lA.intensity = 120 * lit; this.lB.intensity = 120 * lit; this.lC.intensity = 40 * lit; this.spill[0].color.copy(this.lA.color).multiplyScalar(lit); this.spill[1].color.copy(this.lB.color).multiplyScalar(lit); if (this.halo) this.halo.opacity = .85 * flash * (1 - .3 * this.gust);
    if (this.bar) this.bar.visible = (this.t * 1.6) % 1 < .45;
    for (const m of this.steam) m.map.offset.y -= dt * .12;
    const cyc = this.t % 18; this.sig[0].visible = cyc < 8; this.sig[1].visible = cyc >= 8 && cyc < 10.5; this.sig[2].visible = cyc >= 10.5; this.sig[3].visible = cyc >= 8 || (cyc % 1) < .5;
    this.alarmT -= dt; if (this.suv) this.suv.visible = this.alarmT > 0 ? (this.t * 6) % 1 < .5 : (this.t * 1.4) % 1 < .5;
    const a = this.flakes.geometry.attributes.position, p = a.array, C = this.col, cx = cam.position.x, cz = cam.position.z - 6, fall = 10 + 5 * this.gust, wx = this.windV * 3, base = .3 * (1 - .25 * this.gust), em = this.em;
    for (let i = 0; i < this.N; i++) { const j = i * 3; p[j] += wx * dt; p[j + 1] -= fall * dt * (.8 + (i % 5) * .08);
      if (i < this.N1) { if (p[j + 1] < 0) p[j + 1] += 12; if (p[j] - cx > 15) p[j] -= 30; else if (p[j] - cx < -15) p[j] += 30; if (p[j + 2] - cz > 13) p[j + 2] -= 26; else if (p[j + 2] - cz < -13) p[j + 2] += 26; }
      else { if (p[j + 1] < 0) p[j + 1] += 24; if (p[j] > 13.5) p[j] -= 27; else if (p[j] < -13.5) p[j] += 27; if (p[j + 2] > -4) p[j + 2] -= 40; else if (p[j + 2] < -44) p[j + 2] += 40; }
      let r = base, gg = base, b = base * 1.08;
      for (let k = 0; k < em.length; k++) { const e = em[k], dx = p[j] - e.P.x, dy = p[j + 1] - e.P.y, dz = p[j + 2] - e.P.z, d2 = dx * dx + dy * dy + dz * dz; if (d2 > 700) continue; const fr = dx * e.Nn.x + dy * e.Nn.y + dz * e.Nn.z, w = 1.5 * lk * (fr > 0 ? 1 : .12) / (1 + d2 / e.r2); r += e.c.r * w; gg += e.c.g * w; b += e.c.b * w; }
      C[j] = r; C[j + 1] = gg; C[j + 2] = b; }
    this.flakes.geometry.attributes.color.needsUpdate = true;
    if (G.f) for (const f of (G.all || G.f)) { if (!f.obj.visible) continue; const pv = this.prev.get(f), sp = pv ? Math.hypot(f.p.x - pv.x, f.p.z - pv.z) / Math.max(dt, 1e-3) : 0; this.prev.set(f, f.p.clone()); f.snT = (f.snT || 0) - dt;   // kicked-up snow under the feet
      if (f.p.y < .08 && sp > .6 && sp < 15 && f.snT <= 0) { const run = sp > 3; f.snT = run ? .07 : .13;
        for (let k = 0; k < (run ? 4 : 2); k++) { V.set(f.p.x + (Math.random() - .5) * .3, .05, f.p.z + (Math.random() - .5) * .25); const a = Math.random() * 6.28, v = .4 + Math.random() * .8 + sp * .08; fx.one('dust', V, { v: [Math.cos(a) * v, .9 + Math.random() * 1.3, Math.sin(a) * v], s0: .05 + Math.random() * .04, s1: .015, life: .25 + Math.random() * .2, g: 9, a: .8, c: 0xa8bcd6 }); }
        if (Math.random() < .5) fx.one('dust', V, { v: [0, .1, 0], s0: .1, s1: .45, life: .35, a: .3, drag: 3, c: 0x8fa2bc }); } }
    const sa = this.streak.geometry.attributes.position, q = sa.array, vx = wx * 1.4, vy = -(fall * 1.5 + 4), ln = .035 + .01 * this.storm, ccx = cam.position.x, ccz = cam.position.z - 4;
    for (let i = 0; i < this.NS; i++) { const j = i * 6; q[j] += vx * dt; q[j + 1] += vy * dt; if (q[j + 1] < 0) q[j + 1] += 8; if (q[j] - ccx > 10) q[j] -= 20; else if (q[j] - ccx < -10) q[j] += 20; if (q[j + 2] - ccz > 7) q[j + 2] -= 14; else if (q[j + 2] - ccz < -7) q[j + 2] += 14;
      q[j + 3] = q[j] - vx * ln; q[j + 4] = q[j + 1] - vy * ln; q[j + 5] = q[j + 2]; }
    sa.needsUpdate = true; this.streak.material.opacity = .16 + .2 * this.storm;
    const spp = this.splash.geometry.attributes.position.array, spc = this.splash.geometry.attributes.color.array, rate = 2.2 + 2 * this.gust;
    for (let i = 0; i < this.NP; i++) { let f = this.ph[i] + dt * rate; if (f >= 1) { f -= 1; spp[i * 3] = cam.position.x + (Math.random() - .5) * 22; spp[i * 3 + 2] = Math.random() * 12 - 3; } this.ph[i] = f; const k2 = (1 - f) * .45; spc[i * 3] = k2; spc[i * 3 + 1] = k2 * 1.05; spc[i * 3 + 2] = k2 * 1.15; }
    this.splash.geometry.attributes.position.needsUpdate = this.splash.geometry.attributes.color.needsUpdate = true;
    this.nx -= dt; if (this.nx <= 0) this.strike(); if (this.re > 0 && (this.re -= dt) <= 0) this.fl = Math.max(this.fl, .85); if (this.th > 0 && (this.th -= dt) <= 0) snd.sfx('thunder');
    this.fl = Math.max(0, this.fl - dt * 3.2); hemi.intensity = this.hemi + this.fl * 7; this.boltM.opacity = Math.min(.85, this.fl * 1.4); this.fog.color.addScalar(this.fl * .16); bloom.strength += this.fl * .3;
    a.needsUpdate = true; this.flakes.material.size = .04 + .015 * this.gust;
  }
  at() { return false; } hitsTrack() { return false; }
}
// ================================================================== church skatepark at night: lightning through the glass, a loose skateboard rolling through the halfpipe
class Chapel {
  constructor(gltf) {
    const sc = gltf.scene; this.e = sc.getObjectByName('Church_Map').userData; this.board = sc.getObjectByName('Board'); this.flames = sc.getObjectByName('Flames'); this.neon = sc.getObjectByName('Neon'); this.glass = []; this.add = [];
    sc.traverse(o => { if (!o.isMesh) return; const n = o.material.name; if (/glass/.test(n) && !this.glass.includes(o.material)) this.glass.push(o.material); if (/shaft|halo|pool/.test(n)) { o.material.blending = T.AdditiveBlending; o.material.depthWrite = false; o.material.fog = false; o.renderOrder = 3; if (!this.add.includes(o.material)) this.add.push(o.material); } });
    this.fog = new T.FogExp2(0x07080e, .011); this.bg = this.fog.color; this.hemi = 1.25; this.key = 1.3; this.dim = 1;
    this.warm = [-6, 6].map(x => { const l = new T.PointLight(0xffb070, 70, 0, 2); l.position.set(x, 7.5, 4.8); sc.add(l); return l; }); this.moon = new T.PointLight(0x6f8fff, 120, 0, 2); this.moon.position.set(0, 12, -14); sc.add(this.moon);
    const N = 500, p = new Float32Array(N * 3); for (let i = 0; i < N; i++) { p[i * 3] = (Math.random() - .5) * 30; p[i * 3 + 1] = Math.random() * 12; p[i * 3 + 2] = -Math.random() * 26 + 6; }
    const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(p, 3)); this.dust = new T.Points(g, new T.PointsMaterial({ size: .035, color: 0xffe2b0, transparent: true, opacity: .55, depthWrite: false })); this.dust.frustumCulled = false; sc.add(this.dust); this.N = N;
    this.reset();
  }
  reset() { this.t = 0; this.bt = 8; this.on = false; this.board.visible = false; this.flash = 0; this.nextL = 6 + Math.random() * 6; this.thunder = -1; this.dim = 1; }
  pos(u) { const F = this.e.flat || 9.4, Rr = this.e.radius || 3.2, a = Math.abs(u), s = Math.sign(u) || 1; if (a <= F) return [u, .03, 0]; const th = Math.min(Math.PI / 2, (a - F) / Rr); return [s * (F + Rr * Math.sin(th)), .03 + Rr * (1 - Math.cos(th)), s * th]; }
  update(dt) {
    this.t += dt; const F = this.e.flat || 9.4, Rr = this.e.radius || 3.2, top = F + Rr * Math.PI / 2;
    // lightning: a few flickers, thunder a moment later
    this.nextL -= dt; if (this.nextL <= 0) { this.nextL = (this.e.lightning_every || 23) * (.7 + Math.random() * .6); this.fl = [0, .09, .22, .5].map(t => this.t + t); this.thunder = this.t + .6 + Math.random() * .8; }
    let f = 0; if (this.fl) for (const t0 of this.fl) { const d = this.t - t0; if (d > 0 && d < .25) f = Math.max(f, (1 - d / .25) * (t0 === this.fl[0] ? 1 : .7)); }
    this.flash = f; if (this.thunder > 0 && this.t > this.thunder) { this.thunder = -1; snd.sfx('thunder'); if (G.on) G.shake = Math.max(G.shake, .02); }
    for (const m of this.glass) m.color.setScalar(1 + 2.6 * f); for (const m of this.add) m.opacity = 1 + 2 * f; this.dim = 1 + .9 * f; this.moon.intensity = 120 + 900 * f; hemi.intensity = this.hemi + 1.5 * f;
    const fl = .85 + .15 * Math.sin(this.t * 23) * Math.sin(this.t * 7.3); this.flames.scale.set(1, fl, 1); for (const l of this.warm) l.intensity = 70 * (.95 + .05 * fl); this.neon.visible = Math.sin(this.t * 1.7) > -.97;
    const a = this.dust.geometry.attributes.position, p = a.array; for (let i = 0; i < this.N; i++) { const j = i * 3; p[j] += Math.sin(this.t * .3 + i) * .05 * dt; p[j + 1] -= .05 * dt; if (p[j + 1] < 0) p[j + 1] += 12; } a.needsUpdate = true;
    // the loose board: drops in from one deck, rolls back and forth, then it is taken away
    if (!this.on) { this.bt -= dt; if (this.bt <= 0 && G.on) { this.on = true; this.side = Math.random() < .5 ? -1 : 1; this.u = this.side * (top - .05); this.v = 0; this.z = 1.4 + Math.random() * 4.8; this.life = 0; this.board.visible = true; ui.msg('⚠ LOOSE BOARD!', '#ffd23c', 1600); snd.sfx('wood'); } snd.train(0); return; }
    this.life += dt; const q = this.pos(this.u), acc = Math.abs(this.u) > F ? -Math.sign(this.u) * 9.8 * Math.sin(q[2] * Math.sign(this.u)) : 0; this.v += acc * dt; this.v *= 1 - .09 * dt; this.u += this.v * dt;
    if (Math.abs(this.u) > top) { this.u = Math.sign(this.u) * top; this.v = -this.v * .5; snd.sfx('wood'); }
    const [x, y, rz] = this.pos(this.u); this.board.position.set(x, y, this.z); this.board.rotation.set(0, 0, rz); snd.train(Math.min(.3, Math.abs(this.v) * .04));
    if (G.on && Math.abs(this.u) <= F && Math.abs(this.v) > 2) for (const fi of (G.all || G.f)) if (fi.obj.visible && fi.p.y < .1 && !['air', 'down', 'track', 'held', 'pair', 'thrown'].includes(fi.st) && !fi.ko && Math.abs(fi.p.x - x) < .45 && Math.abs(fi.p.z - this.z) < .5) { this.trip(fi); this.v *= .35; }
    if (this.life > 16 || (this.life > 7 && Math.abs(this.v) < .4 && Math.abs(this.u) < F)) { this.on = false; this.board.visible = false; this.bt = (this.e.board_every || 20) * (.8 + Math.random() * .4); snd.train(0); }
  }
  trip(f) { f.hurt(Math.min(6, Math.max(0, f.hp - 1)), G); f.go('air', 'spinout', { fade: .04 }); ui.msg('TRIPPED!', '#ffd23c', 1300, true); snd.sfx('heavy'); snd.sfx('wood'); V.copy(f.p); V.y = .3; fx.dust(V, 1.2); G.shake = Math.max(G.shake, .05); }
  at() { return false; } hitsTrack() { return false; }
}
// ================================================================== THE CAMP: a gang's loft hideout. The ceiling fan turns; every ~28 s the power cuts out (lamps die and flicker back, the neon stays on)
class Camp {
  constructor(gltf) { const sc = gltf.scene; this.e = sc.getObjectByName('Camp_Map').userData; this.fan = sc.getObjectByName('Fan'); this.neon = sc.getObjectByName('Neon'); sc.traverse(o => { if (o.isMesh && /neon/.test(o.material.name)) { o.material.depthWrite = false; o.renderOrder = 3; } }); this.bg = new T.Color(0x0a0807); this.hemi = 2.1; this.key = 1.8; this.reset(); }
  reset() { this.t = 0; this.next = (this.e.out_every || 28) * .6; this.out = 0; this.dim = 1; this.said = false; }
  update(dt) {
    this.t += dt; this.fan.rotation.y -= dt * (this.out > 0 ? 1.2 : 5.5); this.next -= dt;
    if (this.next <= 1.3 && !this.said) { this.said = true; if (G.on) { ui.msg('⚠ POWER CUT!', '#ff5fa8', 1400); snd.sfx('chime'); } }
    if (this.next <= 0) { this.next = (this.e.out_every || 28) * (.85 + Math.random() * .3); this.out = this.e.out_len || 3.6; this.said = false; if (G.on) { snd.sfx('metal'); G.shake = Math.max(G.shake, .02); } }
    let k = 1; if (this.out > 0) { this.out -= dt; const L = this.e.out_len || 3.6, u = L - this.out; k = u < .35 ? (Math.random() < .5 ? .25 : 1) : this.out < .6 ? (Math.random() < .55 ? .22 : 1) : .22; }
    this.dim += (k - this.dim) * Math.min(1, dt * 22); hemi.intensity = this.hemi * (.3 + .7 * this.dim); key.intensity = this.key * this.dim;
    this.neon.visible = this.out > 0 || Math.sin(this.t * 2.3) > -.985 || Math.random() < .5;
  }
  at() { return false; } hitsTrack() { return false; }
}
const LIT = { subway: .17, sewer: .2, train: .15, church: .32, camp: .26 }; let lamps = {}, hl = null, ps = null;   /* night maps run darker; the rain square keeps its own light */
const MAPS = {
  subway: { B: { x: 9.3, z0: .32, z1: 6.75, cols: [[-7, .95], [7, .95]], cr: .52, edge: .05, camX: 12.5 }, crowd: i => [i % 2 ? 10.6 : -10.6, 0, 2.4 + i * .9] },
  sewer: { B: { x: 9.7, z0: -.35, z1: 6.75, cols: [], cr: .52, edge: -.36, camX: 9.6 }, crowd: i => [[-3.2, 1.4, 5.6][i] ?? 0, 1.8, -2.1 - (i % 2) * .4] },
  train: { B: { x: 9.4, z0: 2.25, z1: 4.75, cols: [[-8.1, 3.5], [-2.9, 3.5], [2.9, 3.5], [8.1, 3.5]], cr: .3, edge: 2.24, camX: 9.6, camZ0: 3.4 }, crowd: i => [[-10.1, 0, 3.1], [10.1, 0, 3.9], [-10.1, 0, 4.0]][i] ?? [10.1, 0, 3.1] },
  snow: { B: { x: 9.3, z0: .32, z1: 6.75, cols: [], cr: .52, edge: .31, camX: 11, ly: 1.4 }, crowd: i => [[-5.5, 0, -2.0], [4.2, 0, -2.2], [-2.0, 0, -2.3]][i] ?? [6, 0, -2] },
  church: { B: { x: 9.3, z0: .32, z1: 6.75, cols: [], cr: .52, edge: .31, camX: 11 }, crowd: i => [[-13.6, 3.53, 3.6], [13.8, 3.53, 5.2], [-4.5, .6, -2.6]][i] ?? [4.8, .6, -2.8] },
  camp: { B: { x: 9.3, z0: .32, z1: 6.75, cols: [], cr: .52, edge: .31, camX: 11 }, crowd: i => [[-5.6, .35, -1.4], [6.0, .35, -1.6], [-2.6, 3.45, -1.5], [2.8, 3.45, -1.5], [-7.4, 3.45, -1.6], [7.6, 3.45, -1.6], [.2, 3.45, -1.7], [-.2, .35, -1.8]][i] ?? [9.6, 0, 1.4] } };
// hooded crowd NPCs (22_NPC_Crowd): [x, y, z, kind, model] per map; kind c = arms-up cheering, p = hands in the hoodie pocket. They live inside the map scene, so the room / other maps hide them
const NPC_BACK = { subway: .9, sewer: 0, train: 0, snow: 1.0, church: .8, camp: .9 };   // how far the second row stands behind (0 = ledge/wall, no room)
const NPC_SPOTS = {
  subway: [[-10.9, 0, 1.2, 'c', 0], [-11.4, 0, 3.0, 'p', 1], [-10.8, 0, 4.6, 'c', 1], [-11.3, 0, 6.1, 'p', 0], [10.9, 0, 1.6, 'p', 1], [11.4, 0, 3.4, 'c', 0], [10.8, 0, 5.1, 'c', 1], [11.3, 0, 6.4, 'p', 0]],
  sewer: [[-7.0, 1.8, -2.2, 'c', 0], [-5.4, 1.8, -2.5, 'p', 1], [-1.3, 1.8, -2.4, 'c', 1], [0.1, 1.8, -2.6, 'p', 0], [3.0, 1.8, -2.4, 'c', 0], [4.3, 1.8, -2.6, 'p', 1], [7.0, 1.8, -2.2, 'c', 1]],
  train: [[-10.6, 0, 2.6, 'p', 0], [-10.7, 0, 4.6, 'c', 1], [10.6, 0, 2.7, 'c', 0], [10.7, 0, 4.5, 'p', 1]],
  snow: [[-8.2, 0, -2.4, 'c', 1], [-7.0, 0, -3.0, 'p', 0], [-3.6, 0, -2.7, 'c', 0], [-0.4, 0, -2.6, 'p', 1], [1.6, 0, -2.9, 'c', 1], [5.7, 0, -2.6, 'p', 0], [7.8, 0, -2.3, 'c', 0], [8.6, 0, -3.1, 'p', 1]],
  camp: [[-9.4, 3.45, -1.2, 'c', 0], [-6.2, 3.45, -1.25, 'p', 1], [-4.0, 3.45, -1.2, 'c', 1], [-1.3, 3.45, -1.25, 'p', 0], [1.4, 3.45, -1.2, 'c', 0], [4.1, 3.45, -1.25, 'c', 1], [6.4, 3.45, -1.2, 'p', 0], [9.4, 3.45, -1.25, 'c', 1], [-8.6, .35, -.9, 'p', 1], [-3.6, .35, -1.0, 'c', 0], [3.6, .35, -.9, 'p', 0], [8.7, .35, -1.0, 'c', 1], [11.0, 0, 1.0, 'p', 0], [11.3, 0, 7.6, 'c', 1]],
  church: [[-13.6, 3.53, 2.4, 'c', 0], [-13.4, 3.53, 4.8, 'p', 1], [13.8, 3.53, 3.6, 'c', 1], [13.6, 3.53, 6.4, 'p', 0], [-6.6, .6, -2.7, 'c', 1], [-2.7, .6, -2.9, 'p', 0], [2.4, .6, -3.0, 'c', 0], [6.8, .6, -2.7, 'p', 1]] };
// denser crowd: fill the gaps between neighbouring spots and add a second row one step further from the ring
{ const rnd = (() => { let q = 7; return () => (q = q * 16807 % 2147483647) / 2147483647; })();
  for (const m in NPC_SPOTS) { const L = NPC_SPOTS[m], add = [], back = NPC_BACK[m] ?? .9;
    for (let i = 0; i < L.length; i++) { const [x, y, z] = L[i], side = Math.abs(x) > 9.5 && Math.abs(z - 3.6) < 4;
      const out = side ? [Math.sign(x), 0] : [0, -1], j = () => (rnd() - .5) * .3;
      if (back > 0) add.push([x + out[0] * back + j(), y, z + out[1] * back + j(), rnd() < .5 ? 'c' : 'p', rnd() < .5 ? 0 : 1]);
      const n = L[i + 1]; if (n && n[1] === y && Math.hypot(n[0] - x, n[2] - z) > 1.6 && Math.hypot(n[0] - x, n[2] - z) < 4.5) add.push([(x + n[0]) / 2 + j(), y, (z + n[2]) / 2 + j() + (side ? 0 : -.35), rnd() < .5 ? 'c' : 'p', rnd() < .5 ? 0 : 1]); }
    L.push(...add); } }
// hand-placed extras where the ring spots fall outside the fight camera: subway sides of the near platform, train passengers at the car ends and doors
{ const X = { subway: [[-9.9, 0, 1.4], [-9.8, 0, 2.6], [-9.9, 0, 4.0], [-9.8, 0, 5.4], [9.9, 0, 1.8], [9.8, 0, 3.0], [9.9, 0, 4.4], [9.8, 0, 5.8], [-8.4, 0, 7.5], [-7.2, 0, 7.8], [-6.0, 0, 7.5], [-4.9, 0, 7.9], [4.9, 0, 7.9], [6.0, 0, 7.5], [7.2, 0, 7.8], [8.4, 0, 7.5]],
    train: [[-8.9, 0, 2.5], [-9.0, 0, 3.4], [-8.8, 0, 4.4], [8.9, 0, 2.6], [9.0, 0, 3.6], [8.8, 0, 4.4], [-5.5, 0, 2.05], [5.5, 0, 2.05]] };
  let r = 3; for (const m in X) for (const [x, y, z] of X[m]) { r = r * 16807 % 2147483647; NPC_SPOTS[m].push([x, y, z, r % 2 ? 'c' : 'p', (r >> 3) % 2]); } }
const npcs = []; let crowd = null;
function npcTick(rt) {
  const show = !(G.mode === 'title' || G.mode === 'menu' || G.mode === 'select');   // tour + room: no people
  if (npcTick.show !== show) { npcTick.show = show; for (const c of npcs) c.o.visible = show; }
  if (!show) return;
  const hype = G.hypeT > 0;
  for (const c of npcs) {
    if (c.map !== G.map) continue;
    if (c.busy > 0) { c.busy -= rt; c.o.rotation.y = c.yaw; c.a.update(rt * (G.stop > 0 ? 0 : 1)); c.a.apply(); continue; }   /* mid grab-and-shove (crowd.js) */
    const w = c.kind === 'c' ? (hype ? 'cheer' : c.base) : (hype && c.hot ? 'cheer2' : c.base); if (c.a.clip.name !== w) c.a.play(w, { fade: .3, at: c.off });
    const f = G.f; let tx = 0, tz = 3.6; if (f) { tx = (f[0].p.x + f[1].p.x) / 2; tz = (f[0].p.z + f[1].p.z) / 2; }
    const yaw = Math.atan2(tx - c.o.position.x, tz - c.o.position.z); c.yaw += wrap(yaw - c.yaw) * Math.min(1, rt * 2.5); c.o.rotation.y = c.yaw;
    c.a.update(rt * c.sp); c.a.apply();
  }
}
// free roam: each map's walk mask (24_Walk_Masks, baked by walk_pipeline/bake_walk.py) widens the arena to the whole floor; sewer and train keep their box
const WALK = { subway: { x: 25.2, z1: 7.6, camX: 24, camZ: 7.55 }, snow: { x: 28, z0: -5, z1: 10.5, edge: -99, camX: 28, camZ: 10.6 }, church: { x: 23, z0: -7.5, z1: 17.4, edge: -99, camX: 23, camZ: 17.4 }, camp: { x: 11.5, z1: 9.7, camX: 11.2, camZ: 9.55 } };
async function loadWalk() {
  const W = JSON.parse($('#walk').textContent);
  for (const n in WALK) { if (!W.png[n]) continue; const im = new Image(); im.src = 'data:image/png;base64,' + W.png[n]; await im.decode(); const c = document.createElement('canvas'); c.width = im.width; c.height = im.height; const g = c.getContext('2d'); g.drawImage(im, 0, 0); const d = g.getImageData(0, 0, c.width, c.height).data, a = new Uint8Array(c.width * c.height);
    for (let i = 0; i < a.length; i++) a[i] = d[i * 4] > 128 && d[i * 4 + 1] > 128 ? 1 : 0; const w = c.width, h = c.height, x0 = W.x0, z0 = W.z0, s = W.cell, at = (x, z) => { const i = Math.floor((x - x0) / s), j = Math.floor((z - z0) / s); return i >= 0 && j >= 0 && i < w && j < h && a[j * w + i] === 1; };
    MAPS[n].ok = (x, z, r = .26) => at(x, z) && at(x + r, z) && at(x - r, z) && at(x, z + r) && at(x, z - r); Object.assign(MAPS[n].B, WALK[n]); }
}
function setMap(n) {
  G.map = n; const M = MAPS[n]; Object.assign(B, { camZ0: .35 }, M.B); B.ok = M.ok || null; for (const k in MAPS) MAPS[k].scene.visible = k === n; barGrp.visible = n === 'subway' && !M.ok; S.fog = M.hazard.fog || null; S.background = M.hazard.bg || BG; hemi.intensity = M.hazard.hemi ?? 2.9; key.intensity = M.hazard.key ?? 2.3; train = G.train = M.hazard; dimMats = M.dim; $('#view').style.setProperty('--vig', LIT[n] ? .8 : 0); rim.intensity = LIT[n] ? 2.1 : 1.3; G.wade = 1; snd.train(0); if (train.reset) train.reset();
}
const gloveOn = v => { gloves.forEach(g => g.visible = v); chars.Ruth?.obj.traverse(o => { if (o.isMesh && /Hands|Accessories/.test(o.name)) o.visible = !v; }); };

// ================================================================== the match
const sfx = n => { if (!G.quiet || Math.random() < .3) snd.sfx(n); };   // side fights in a brawl: only some of their sounds
const G = {
  on: false, stop: 0, ts: 1, slow: 1, shake: 0, zoom: 0, P: null, H: null, time: 0,
  sound: n => sfx(n), shout(f, t) { if (this.brawl && !f.pc && !f.boss) return; ui.msg(t, hex(f.i.color), 900); },
  other(f) { return this.brawl ? (f.lastBy || this.brawl.pc) : f === this.f[0] ? this.f[1] : this.f[0]; },
  gain(f, d) { if (f.grunt) return; const b = f.mom; f.mom = clamp(f.mom + d, 0, 100); if (b < 100 && f.mom >= 100) { sfx('charge'); ui.msg('SPECIAL!', '#ff9d2e', 1200); } },
  impact(p, k, o = {}) { if (this.quiet) return fx.hit(p, k * .8, o.c); fx.hit(p, k, o.c); this.stop = Math.max(this.stop, o.stop ?? .05 * k); this.shake = Math.max(this.shake, .05 * k * k); this.zoom = Math.max(this.zoom, .25 * k); },
  spot(f, react) { const b = f.obj.getObjectByName({ body: 'Spine', low: 'LowerLeg_L', heldHit: 'Spine' }[react] || 'Head'); b.getWorldPosition(V); const c = cam.position; return V.clone().add(V2.set(c.x - V.x, c.y - V.y, c.z - V.z).setLength(.16)); },
  contact(a, o, h) {
    if (h.react === 'pickup') return arms.attach(a); if (h.react === 'release') return arms.release(a); if (a.wpn) h = arms.mod(a, h);   // street weapons
    if (h.ember === 2 && a.cigTip) { const d = a.fwd; fx.ash(a.cigTip.clone(), .8, [d.x * 6, 1.2, d.z * 6]); sfx('flick'); }
    if (this.brawl) this.brawl.contact(a, h); else this.hit1(a, o, h);
  },
  hit1(a, o, h) {   // one attacker against one target; true when the blow reached (hit, block, parry, slip or grab)
    if (!o.hittable) return false; { const y = a.yaw + a.ry, ex = o.p.x - a.p.x, ez = o.p.z - a.p.z, fw = ex * Math.sin(y) + ez * Math.cos(y), sd = Math.abs(ex * Math.cos(y) - ez * Math.sin(y)), w = (h.fx === 'kick' || h.fx === 'heavy' ? .48 : .44) + (a.wpn ? .14 : 0) + (h.react === 'grab' ? .06 : 0); if (fw < .05 || fw > h.range + .1 || sd > w) return false; }   /* the swing has to actually line up */
    if (h.react === 'ulti') { if (['dodge', 'held', 'hold'].includes(o.st) || this.H || this.P) return false; const face = Math.abs(wrap(o.ang(a) - o.yaw)) < 1.5;   /* the finisher swing: lands = the cinematic, blocked = a hard blocked blow (or a reversal) */
      if (!(o.st === 'block' && face)) { this.pair(a, o, 'ulti'); return true; } h = { ...h, react: 'stagger', dmg: 9, fx: 'heavy', push: .35 }; }
    if (h.react === 'grab') { if (['dodge', 'held', 'hold'].includes(o.st) || this.H || this.P) return false; if (o.blockT < .28 && ['block', 'free'].includes(o.st)) { this.parry(o, a); return true; }   /* reversed: Space just before the grab lands */ a.go('hold', 'hold', { fade: .12 }); a.holdN = 0; o.go('held', 'held', { fade: .12 }); o.mash = 0; this.H = { a, o, t: 0 }; a.yaw = a.ang(o); o.ry = 0; sfx('grab'); this.gain(a, 3); return true; }
    if (o.cl?.iframes && o.st === 'atk' && o.a.t < o.cl.iframes[1]) { if (!o.slipped) { o.slipped = true; this.slowFor(.25, .35); } return true; } o.slipped = false;
    if (o.st === 'held' || o.st === 'hold') this.H = null; const p = this.spot(o, h.react), r = o.take(h, a, this), heavy = h.fx === 'heavy' || (h.fx === 'kick' && h.dmg > 10); if (h.w) arms.struck(a, o, p, r);
    if (r === 'parry') return true; if (h.ember) fx.ash(p, h.ember * .7); if (r === 'block') { fx.hit(p, .45, 0x9fc4ff); if (!this.quiet) this.stop = .03; sfx('block'); this.gain(a, h.dmg * .4); return true; }
    a.landed = true; a.combo++; a.comboT = 1.5; o.combo = 0; this.gain(a, h.dmg * 1.0); this.gain(o, h.dmg * .5); this.impact(p, heavy ? 1.25 : .7, { stop: heavy ? .10 : .045, c: a.hot ? 0xff7a20 : 0xffd080 }); o.shake = heavy ? 1.4 : .7; sfx(heavy ? 'heavy' : h.fx); if (heavy) { sfx('cheer'); this.hype(); } return true;
  },
  parry(o, a) { o.yaw = o.ang(a); o.go('counter', 'counter', { fade: .04 }); o.inv = .5; a.go('hit', 'stagger', { fade: .08, speed: .55 }); sfx('parry'); fx.hit(this.spot(a, 'head'), .9, 0x8fd0ff); this.slowFor(.45, .3); this.gain(o, 14); ui.msg('REVERSAL!', '#8fd0ff', 800); },
  holdHit(a, o, h) { if (!this.H) return; o.hurt(h.dmg * a.i.pow, this); o.a.play('heldHit', { fade: .05 }); o.flinch(a, -2, -5); this.impact(this.spot(o, 'body'), .75); sfx('punch'); this.gain(a, 8); this.gain(o, 3); a.combo++; a.comboT = 1.5; if (o.hp <= 0) { this.H = null; o.ko = true; this.ko(o, a); o.go('air', 'knockdown', { fade: .05 }); a.free(.2); } },
  shove(a, o) { if (o.st !== 'held') return; this.H = null; o.hurt(3, this); o.st = 'thrown'; o.t = 0; o.ry = 0; o.hitWall = false; o.runYaw = o.yaw = a.throwYaw; o.a.play('stumble', { fade: .10 }); sfx('whooshBig'); if (o.hp <= 0) o.hp = 1; },
  wall(f, nx, nz, kind) { if (this.map === 'church' && Math.abs(nx) > .5) kind = 'wood'; sfx(kind); V.copy(f.p); V.y = 1.1; this.impact(V.clone(), 1.2, { stop: .09 }); fx.dust(V, 1); f.hitWall = true; this.hype(); sfx('cheer'); if (f.ko) return; f.hurt(10, this, true); this.gain(this.other(f), 10); f.yaw = Math.atan2(nx, nz); if (f.hp <= 0) { f.ko = true; this.ko(f, this.other(f)); f.go('air', 'knockdown', { fade: .06 }); return; } f.go('hit', 'wall', { fade: .05 }); ui.msg('WALL SLAM!', '#ffcf70', 700); },
  edge(f) { if (this.map === 'camp') { f.p.z = B.z0; V.copy(f.p); V.y = .3; fx.dust(V, 1); return this.wall(f, 0, 1, 'wood'); } if (this.map === 'church') { f.p.z = B.z0; V.copy(f.p); V.y = .3; fx.dust(V, 1.2); return this.wall(f, 0, 1, 'slam'); } if (this.map === 'snow') { f.p.z = B.z0; V.copy(f.p); V.y = .5; fx.dust(V, 1.6, 0xeef3ff); return this.wall(f, 0, 1, 'slam'); } if (this.map === 'train') { f.p.z = B.z0; return this.wall(f, 0, 1, 'metal'); } if (this.map === 'sewer') { f.p.z = B.z0; return this.wall(f, 0, 1, 'slam'); } if (this.train.at(f.p.x)) { if (Math.abs(this.train.v) < 3) { f.p.z = B.z0; return this.wall(f, 0, 1, 'metal'); } return this.trainHit(f); } f.p.z = -.05; f.hitWall = true; f.st = 'track'; f.t = 0; f.vy = 1.6; f.ev = false; f.ry = 0; f.a.play('launch', { fade: .15, at: .25 }); sfx('whooshBig'); ui.msg('ON THE TRACKS!', '#ff7050', 1100); this.hype(); },
  trainHit(f) { sfx('horn'); sfx('metal'); sfx('ulti'); V.copy(f.p); V.y = 1; this.impact(V.clone(), 2, { stop: .16 }); ui.msg('HIT BY THE TRAIN!', '#ff4030', 1500, true); f.p.y = 0; f.p.z = B.z0 + .1; f.yaw = Math.PI; f.hitWall = false; f.hurt(45, this, true); if (f.hp <= 0 && !f.ko) { f.ko = true; this.ko(f, this.other(f)); } f.go('air', 'launch', { fade: .04 }); f.hitWall = true; sfx('cheer'); this.hype(); },
  land(f, track) { if (track) f.bn = .3; V.copy(f.p); fx.dust(V, track ? 1.5 : 1.35, this.map === 'snow' ? 0x8f9cb0 : undefined); if (this.map === 'snow') for (let k = 0; k < 14; k++) { const a = Math.random() * 6.28, v = 1 + Math.random() * 2.2; fx.one('dust', V, { v: [Math.cos(a) * v, 1.5 + Math.random() * 2.5, Math.sin(a) * v], s0: .06 + Math.random() * .05, s1: .02, life: .5 + Math.random() * .3, g: 8, a: .95, c: 0xa8bcd6 }); } sfx('slam'); const wet = G.map === 'sewer' && train.level > .15; if (wet) { V.y = train.level; fx.splash(V, 1.6); sfx('splash'); if (!f.ko) { f.hurt(4, this); if (f.hp <= 0) f.hp = 1; ui.msg('SPLASH!', '#9fe6ff', 600); } } if (!this.quiet) this.shake = Math.max(this.shake, .1); if (track && !f.ko) { f.hurt(12, this); if (f.hp <= 0) f.hp = 1; } },
  // ---------------- synchronised throws and ultimates
  pair(a, o, kind) {
    if (this.P) return; this.H = null; a.yaw = a.ang(o); a.ry = 0; const f = [Math.sin(a.yaw), Math.cos(a.yaw)]; let x = o.p.x - f[0] * .72, z = o.p.z - f[1] * .72; x = clamp(x, -B.x + .4, B.x - .4); z = clamp(z, B.z0 + .35, B.z1 - .3);
    this.P = { a, o, kind, yaw: a.yaw, x, z, a0: a.p.clone(), o0: o.p.clone(), i: 0, pre: kind === 'ulti' ? .95 : 0, t: 0 }; a.go('pair', kind, { fade: .14 }); o.go('pair', o.c['v_' + kind + '_' + a.name] ? 'v_' + kind + '_' + a.name : 'v_' + kind, { fade: .14 }); this.P.rev = kind === 'ulti' ? 0 : .32; if (this.cpu(o) && this.P.rev) { const l = o.ai?.l?.react ?? .4; this.P.cpuRev = Math.random() < l * .38 * (.35 + o.hp / o.maxhp) ? .06 + Math.random() * .2 : -1; }   /* the man in the hold gets one try at a reversal */ a.isAtk = true; o.isAtk = false; this.P.ca = a.cl; this.P.cv = o.cl;
    if (kind === 'ulti') { o.finT = 6; a.mom = 0; sfx('charge'); $('#ult b').textContent = a.i.ulti; $('#ult i').textContent = a.name; $('#ult').style.setProperty('--c', hex(a.i.color)); $('#ult').className = 'on'; document.body.classList.add('cine'); if (a.name === 'Ruth') gloveOn(true); } else sfx('grab');
  },
  cpu(f) { return this.brawl ? !f.pc : !!f.ai; },
  pairInput(f, inp) { const P = this.P, e = inp.block && !f.wasRev; f.wasRev = inp.block; if (P && P.o === f && e && !P.tried) { P.tried = true; if (P.t < P.rev && Math.random() < .45 + .45 * f.hp / f.maxhp) this.reverse(); } },
  reverse() { const { a, o } = this.P; this.P = null; this.slow = 1; a.yaw = wrap(a.yaw + a.ry); a.ry = 0; o.ry = 0; a.p.y = o.p.y = 0; o.yaw = o.ang(a); this.parry(o, a); this.gain(o, 10); },
  // ---------------- on the ground: stomp, drop, pick him up to finish him
  torso(o) { return [o.p.x - Math.sin(o.yaw) * .3, o.p.z - Math.cos(o.yaw) * .3]; },
  groundOK(a, o) { if (o.st !== 'down' || o.ko || this.P) return false; const [x, z] = this.torso(o); return Math.hypot(a.p.x - x, a.p.z - z) < 1.45; },
  ground(a, o, b) {
    const [tx, tz] = this.torso(o), y = o.yaw, sx = Math.cos(y), sz = -Math.sin(y), s = (a.p.x - tx) * sx + (a.p.z - tz) * sz >= 0 ? 1 : -1;
    if (b === 'grab') { const fx = o.p.x + Math.sin(y) * 1.0, fz = o.p.z + Math.cos(y) * 1.0; a.go('lift', 'liftUp', { fade: .12 }); a.to = { x: fx, z: fz, yaw: Math.atan2(o.p.x - fx, o.p.z - fz) }; o.go('getup', 'getup', { fade: .1, speed: 1.6 }); o.inv = .7; o.pickedBy = a; sfx('grab'); return; }   // pick him up: he stands, dazed
    const d = b === 'light' ? .56 : .60, x = tx + sx * s * d, z = tz + sz * s * d; a.to = { x, z, yaw: Math.atan2(tx - x, tz - z) };
    a.go('gnd', b === 'heavy' ? 'gDrop' : 'stomp', { fade: .08 }); sfx('whoosh');
  },
  groundHit(a, o, h) {
    if (o.st !== 'down' || o.ko) return; o.hurt(h.dmg * a.i.pow, this); o.a.play('lieHit', { fade: .03 }); o.t = Math.max(0, o.t - .3); this.impact(this.spot(o, 'body'), .9, { stop: .06 }); o.shake = 1; sfx('heavy'); this.gain(a, 6); a.combo++; a.comboT = 1.5;
    if (o.hp <= 0) { o.ko = true; this.ko(o, a); }
  },
  pairStep(dt) {
    const P = this.P; if (!P) return; if (P.cpuRev > 0 && P.t >= P.cpuRev) { P.cpuRev = -1; if (P.t < P.rev) return this.reverse(); } const { a, o, ca, cv } = P, t = a.a.t, k0 = Math.min(1, P.t / .22), k = k0 * k0 * (3 - 2 * k0); P.t += dt; const r = rootAt(ca, t), s = Math.sin(P.yaw), c = Math.cos(P.yaw), ax = P.x + r[0] * c + r[1] * s, az = P.z - r[0] * s + r[1] * c; a.yaw = P.yaw; a.ry = r[2] * Math.PI / 180; a.p.set(T.MathUtils.lerp(P.a0.x, ax, k), 0, T.MathUtils.lerp(P.a0.z, az, k));
    if (o.st === 'pair') { const lk = ca.lock ? rootAt(ca, Math.min(t, ca.lock[1])) : [0, 0, 0], y = P.yaw + lk[2] * Math.PI / 180, bx = P.x + Math.sin(y) * .72, bz = P.z + Math.cos(y) * .72, vy = y + Math.PI, q = rootAt(cv, o.a.t), vs = Math.sin(vy), vc = Math.cos(vy); o.yaw = vy; o.ry = q[2] * Math.PI / 180; o.p.set(T.MathUtils.lerp(P.o0.x, bx + q[0] * vc + q[1] * vs, k), 0, T.MathUtils.lerp(P.o0.z, bz - q[0] * vs + q[1] * vc, k)); }
    this.slow = ca.slow && t > ca.slow[0] && t < ca.slow[1] ? .38 : 1;
    while (P.i < ca.hits.length && t >= ca.hits[P.i].t) {
      const h = ca.hits[P.i++], end = h.end, uk = h.fx === 'ulti'; o.hurt(h.dmg * a.i.pow, this, end); a.combo++; a.comboT = 1.6; this.gain(o, h.dmg * .5); if (P.kind !== 'ulti') this.gain(a, h.dmg * .9); const p = this.spot(o, h.dmg > 4 && !end && a.name === 'Ruth' ? 'body' : 'head'); this.impact(p, uk ? 2.1 : end ? 1.4 : .8, { stop: uk ? .20 : end ? .11 : .05, c: P.kind === 'ulti' ? a.i.color : 0xffd080 }); o.shake = uk ? 2 : 1; sfx(h.fx === 'kick' && end ? 'heavy' : h.fx); if (h.fx === 'smoke') fx.smoke(p.clone(), 1.6); if (h.ember) fx.ash(p, h.ember); if (end) { sfx('cheer'); this.hype(); if (!uk) { this.slowFor(.22, .5); this.zoom = Math.max(this.zoom, .7); } if (uk) { $('#flash').classList.remove('go'); void $('#flash').offsetWidth; $('#flash').classList.add('go'); } }
      if (end) { const slam = h.fx === 'slam' || (uk && a.name === 'Sherlyn'); if (slam) { V.copy(o.p); fx.dust(V, uk ? 3.6 : 2.2); sfx('slam'); if (uk) { sfx('heavy'); fx.dust(V, 2.4); this.shake = Math.max(this.shake, .5); for (let k = 0; k < 18; k++) { const an = k / 18 * 6.28; fx.one('dust', V, { v: [Math.cos(an) * 4.5, .4 + Math.random() * .6, Math.sin(an) * 4.5], s0: .14, s1: .32, life: .55, g: 1, a: .7, c: 0x9a9184 }); } } } o.st = 'air'; o.t = 0; o.ev = slam; o.lastR = rootAt(cv, o.a.t); o.hitWall = slam; o.inv = 0; if (o.hp <= 0) { o.ko = true; this.ko(o, a); } }
    }
    if (t >= ca.dur - .05) { a.yaw = wrap(a.yaw + a.ry); a.free(.2); if (o.st === 'pair') { o.st = 'down'; o.t = 0; } this.slow = 1; this.P = null; document.body.classList.remove('cine'); $('#ult').className = ''; gloveOn(false); }
  },
  holdStep(dt) { const H = this.H; if (!H) return; H.t += dt; const { a, o } = H; if (o.st !== 'held' || !['hold', 'shove'].includes(a.st)) { if (o.st === 'held') o.free(); this.H = null; return; } const x = a.p.x + Math.sin(a.yaw) * .78, z = a.p.z + Math.cos(a.yaw) * .78, k = 1 - Math.exp(-dt * 12); o.p.x += (x - o.p.x) * k; o.p.z += (clamp(z, B.z0, B.z1) - o.p.z) * k; o.yaw = wrap(o.yaw + wrap(a.yaw + Math.PI - o.yaw) * k); if (a.st === 'hold' && (H.t > 3.2 || o.mash >= 7)) { this.H = null; a.go('hit', 'hitBody', { fade: .06 }); o.free(.15); a.push(o, .5); sfx('grab'); ui.msg('BREAK FREE!', '#ddd', 600); } },
  hype() { this.hypeT = 1.6; },
  slowFor(sec, v) { if (!this.quiet) this.sl = { t: sec, v }; },
  ko(f, by) { if (this.brawl) return this.brawl.ko(f, by); if (this.over) return; this.over = true; this.winner = by; this.overT = 0; this.slowFor(.3, .5);   /* a short beat on the K.O. blow, then the body falls at real speed */ sfx('ulti'); sfx('cheer'); ui.msg('K.O.', '#ff3b2e', 2000, true); },
};
window.G = G;

// ================================================================== input
const down = new Set(), hit = new Set(); addEventListener('keydown', e => { if (!down.has(e.code)) hit.add(e.code); down.add(e.code); if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Tab'].includes(e.code)) e.preventDefault(); if (e.code === 'KeyM') ui.msg(snd.toggle() ? 'Sound on' : 'Sound off', '#fff', 700); if (e.code === 'Escape' && G.on) pause(); }); addEventListener('keyup', e => down.delete(e.code)); addEventListener('blur', () => down.clear());
const K = [{ u: 'KeyW', d: 'KeyS', l: 'KeyA', r: 'KeyD', run: 'ShiftLeft', light: 'KeyJ', heavy: 'KeyK', grab: 'KeyL', block: 'Space', skill: 'KeyI', ulti: 'KeyU', dodge: 'KeyO', taunt: 'KeyP' }, { u: 'ArrowUp', d: 'ArrowDown', l: 'ArrowLeft', r: 'ArrowRight', run: 'ShiftRight', light: 'Numpad1', heavy: 'Numpad2', grab: 'Numpad3', block: 'Numpad0', skill: 'Numpad4', ulti: 'Numpad5', dodge: 'Numpad6', taunt: 'Numpad7' }], padB = [{}, {}];
function human(n) {
  const k = K[n], i = {}; let x = (down.has(k.r) ? 1 : 0) - (down.has(k.l) ? 1 : 0), y = (down.has(k.u) ? 1 : 0) - (down.has(k.d) ? 1 : 0); for (const a of ['light', 'heavy', 'grab', 'skill', 'ulti', 'dodge', 'taunt']) i[a] = hit.has(k[a]); i.block = down.has(k.block); i.run = down.has(k.run);
  const g = navigator.getGamepads?.()[n]; if (g) { if (Math.hypot(g.axes[0], g.axes[1]) > .25) { x = g.axes[0]; y = -g.axes[1]; } const b = j => g.buttons[j]?.pressed, e = (a, j) => { if (b(j) && !padB[n][j]) i[a] = true; padB[n][j] = b(j); }; e('light', 2); e('heavy', 3); e('grab', 1); e('dodge', 0); e('skill', 5); e('ulti', 4); e('taunt', 12); e('taunt', 11); i.block ||= b(6); i.run ||= b(7); }
  const a = Math.atan2(cam.position.x - look.x, cam.position.z - look.z), s = Math.sin(a), c = Math.cos(a); i.mx = x * c - y * s; i.mz = -x * s - y * c; return i;
}

// ================================================================== camera
const look = new T.Vector3(0, 1.1, 3.6), cp = new T.Vector3(0, 1.8, 7.4); let caz = 0, cut = 0, camSeen = -1e9;
function camera(dt, rt) {
  const k = r => 1 - Math.exp(-rt * r); G.shake = Math.max(0, G.shake - rt * .35 - G.shake * rt * 5); G.zoom = Math.max(0, G.zoom - rt * 2.2); let fov = 42;
  if (G.mode === 'title' || G.mode === 'menu') { const [c0, c1, l0, l1] = TOUR.shot, e = TOUR.e; cp.set(...c0).lerp(V.set(...c1), e); look.set(...l0).lerp(V.set(...l1), e); fov = 40; }
  else if (G.mode === 'select') { const sp = mode !== 'gang'; look.lerp(V.set(0, sp ? 1.24 : 1.26, 3.0), k(5)); cp.lerp(V.set(0, sp ? 1.32 : 1.32, sp ? 5.55 : 4.95), k(4)); fov = sp ? 40 : 38; }
  else if (G.mode === 'setup' || G.mode === 'gangs') { const t = performance.now() * .00022, a = Math.sin(t) * .5; look.lerp(V.set(-.8, 1.1, 3.6), k(3)); cp.lerp(V2.set(-.8 + Math.sin(a) * 4.4, 1.55, Math.min(3.6 + Math.cos(a) * 4.4, 7.4)), k(2.5)); fov = 42; }
  else if (G.mode === 'matchcard') { fov = 40; }
  else if (G.mode === 'intro' && CINE) {
    const a = CINE.a, b = CINE.b, mx = (a.p.x + b.p.x) / 2, mz = (a.p.z + b.p.z) / 2;
    const snap = CINE.snap; CINE.snap = false;
    const setCam = (px, py, pz, lx, ly, lz, f) => {
      V2.set(clamp(px, -B.camX, B.camX), py, clamp(pz, .35, B.camZ ?? 7.55));
      V.set(lx, ly, lz);
      if (snap) { cp.copy(V2); look.copy(V); } else { cp.lerp(V2, k(4.2)); look.lerp(V, k(5.5)); }
      fov = f;
    };
    const sub = clamp((CINE.t % 1.5) / 1.5, 0, 1), e = sub * sub * (3 - 2 * sub);
    if (CINE.cut === 0) {
      const sh = TOUR.shots[G.map]?.[0] || [[-5, 2.2, 7], [-1.5, 1.8, 6.8], [0, 1.2, 3.6], [0, 1.1, 3.6]];
      cp.set(...sh[0]).lerp(V.set(...sh[1]), e); look.set(...sh[2]).lerp(V2.set(...sh[3]), e); fov = 40;
    } else if (CINE.cut === 1) {
      const r = 1.9 - e * .25, az = a.yaw + .55 - e * .35;
      setCam(a.p.x + Math.sin(az) * r, 1.38 - e * .08, a.p.z + Math.cos(az) * r, a.p.x, 1.28, a.p.z, 36);
    } else if (CINE.cut === 2) {
      const r = 1.9 - e * .25, az = b.yaw - .55 + e * .35;
      setCam(b.p.x + Math.sin(az) * r, 1.38 - e * .08, b.p.z + Math.cos(az) * r, b.p.x, 1.28, b.p.z, 36);
    } else {
      const d = Math.max(2.6, a.dist(b)), r = clamp(3.6 + d * .65 + e * .8, 4.2, 7.6);
      setCam(mx + Math.sin(e * .35 - .15) * .9, 1.55 + (CINE.kind === 'gang' ? .55 : 0), mz + r, mx, 1.12, mz, 42);
    }
  }
  else if (G.f) {
    const [p, q] = G.f, mx = (p.p.x + q.p.x) / 2, mz = (p.p.z + q.p.z) / 2, d = p.dist(q), U = G.P?.kind === 'ulti' ? G.P : null;
    if (U) {
      const a = U.a, o = U.o, t = a.a.t, y0 = U.yaw, side = Math.cos(y0 + Math.PI / 2) >= 0 ? 1 : -1, fin = U.ca.hits.at(-1).t; let az, r, h, ly = 1.15;
      if (U.pre > 0) { az = y0 + side * .95; r = 1.45; h = 1.45; ly = 1.38; V.set(a.p.x, ly, a.p.z); } else { const up = a.name === 'Sherlyn' && t > .6 && t < fin ? 1 : 0, cutN = t < fin * .34 ? 0 : t < fin * .74 ? 1 : 2; if (cut !== cutN) { cut = cutN; U.snap = true; } az = y0 + side * ([1.15, 1.95, 1.45][cutN] + t * .10 * (cutN === 1 ? -1 : 1)); r = [2.5, 2.2, t > fin ? 3.6 : 2.7][cutN]; h = [1.5, .75, t > fin ? 1.1 : 1.7][cutN]; r += up * 1.35; V.set((a.p.x + o.p.x) / 2, t > fin ? .95 : 1.15 + up * .22, (a.p.z + o.p.z) / 2); }
      V2.set(V.x + Math.sin(az) * r, h, V.z + Math.cos(az) * r); V2.z = clamp(V2.z, .35, B.camZ ?? 7.5); V2.x = clamp(V2.x, -B.camX, B.camX); if (U.snap || U.pre > .93) { look.copy(V); cp.copy(V2); U.snap = false; } else { look.lerp(V, k(9)); cp.lerp(V2, k(7)); } fov = U.pre > 0 ? 34 : 44;
    } else if (G.P?.kind === 'throw') { const P = G.P, s = Math.sin(P.yaw), c = Math.cos(P.yaw), sd = s <= 0 ? 1 : -1, mx2 = (P.a.p.x + P.o.p.x) / 2, mz2 = (P.a.p.z + P.o.p.z) / 2;   // throw cam: square to the grapple, from the camera side
      V.set(mx2, 1.0, mz2); V2.set(mx2 + c * 3.3 * sd + s * .8, 1.35, mz2 - s * 3.3 * sd + c * .8); V2.z = clamp(V2.z, .35, B.camZ ?? 7.5); V2.x = clamp(V2.x, -B.camX, B.camX); look.lerp(V, k(6)); cp.lerp(V2, k(3.2)); fov = 40;
    } else if (G.mode === 'win') { const w = G.winner; look.lerp(V.set(w.p.x, 1.2, w.p.z), k(4)); V2.set(w.p.x + Math.sin(w.yaw + .45) * 2.3, 1.25, w.p.z + Math.cos(w.yaw + .45) * 2.3); V2.z = clamp(V2.z, .4, B.camZ ?? 7.5); cp.lerp(V2, k(3)); fov = 40; }
    else { // Def Jam style: orbits the pair, square to the line between them and a little behind the player (3/4), pulls back as they part, swings to the roomier side near a wall
      const wr = a => Math.atan2(Math.sin(a), Math.cos(a)), ax = Math.atan2(q.p.x - p.p.x, q.p.z - p.p.z), z0 = B.camZ0 ?? .35, z1 = B.camZ ?? 7.55, now = performance.now();
      if (now - camSeen > 400) caz = Math.atan2(cp.x - mx, cp.z - mz); camSeen = now;                       // first frame of a fight: start from where the intro left the camera
      const grab = G.H || G.P ? .8 : 1, r = clamp(2.7 + d * .72, G.brawl ? 4.6 : 3.3, G.brawl ? 7 : B.ok ? 9 : 6.6) * grab - G.zoom * .25;
      const fit = a => { const sx = Math.sin(a) * r, sz = Math.cos(a) * r; let t = 1; if (sx > 1e-3) t = Math.min(t, (B.camX - mx) / sx); if (sx < -1e-3) t = Math.min(t, (-B.camX - mx) / sx); if (sz > 1e-3) t = Math.min(t, (z1 - mz) / sz); if (sz < -1e-3) t = Math.min(t, (z0 - mz) / sz); return clamp(t, 0, 1); };
      const tilt = a => a + .3 * (wr(ax + Math.PI - a) >= 0 ? 1 : -1);                                    // lean toward the player's back: she stays nearer the lens
      let c1 = ax + Math.PI / 2, c2 = ax - Math.PI / 2; if (Math.abs(wr(c2 - caz)) < Math.abs(wr(c1 - caz))) [c1, c2] = [c2, c1];   // the side we're on: no flip when they swap places
      let want = tilt(c1); const alt = tilt(c2); if (fit(want) < .7 && fit(alt) > fit(want) + .2) want = alt;   // pinned to a wall: go round to the open side
      caz += wr(want - caz) * k(d < 1.6 ? 1.6 : 2.4);                                                          // slower in a clinch: no spinning while they tangle
      const f = fit(caz); look.lerp(V.set(mx, G.f.some(f => f.p.y < -.3) ? .55 : (B.ly || .98), mz), k(7));
      V2.set(mx + Math.sin(caz) * r * f, 1.4 + d * .06 + (1 - f) * r * .5 + (G.brawl ? .5 : 0), mz + Math.cos(caz) * r * f); fov = 42 + (1 - f) * 10;   // no room: rise and widen instead of going through the wall
      V2.x = clamp(V2.x, -B.camX, B.camX); V2.z = clamp(V2.z, z0, z1); cp.lerp(V2, k(5.5));
    }
  }
  cam.fov += (fov - G.zoom * 1.5 - cam.fov) * k(8); cam.updateProjectionMatrix(); const n = performance.now() * .05, s = G.shake; cam.position.set(cp.x + Math.sin(n * 1.7) * s, cp.y + Math.sin(n * 2.3) * s, cp.z + Math.cos(n * 1.3) * s * .5); cam.lookAt(look);
}

// ================================================================== flow: select -> rounds -> result
let brawl = null, arms = null, chars = {}, gloves = [], stage, barGrp, dimMats = [], mode = '1p', level = 1, pick = [], rounds = [0, 0], ais = [], paused = false, sizeF = 1, PRE = null, CINE = null;
// title / main menu: no fighters, just a slow cinematic tour of the arenas (two camera moves each, black fade between maps)
const TOUR = { order: ['subway', 'train', 'sewer', 'snow', 'church', 'camp'], i: -1, t: 0, dur: 6.5, shot: null, e: 0, saved: null,
  shots: { subway: [[[-8, 1.6, 6.2], [-3, 1.6, 6.2], [-4, 1.3, 1], [1, 1.3, 1]], [[5, .5, 5], [2, .8, 5.5], [0, 2.2, 1], [-4, 2.4, 1]]],
    train: [[[-8, 1.5, 4.3], [-4, 1.5, 4.3], [4, 1.4, 3.5], [8, 1.4, 3.5]], [[6, 1.9, 2.6], [3, 1.7, 3], [-4, 1.2, 4], [-6, 1.2, 4]]],
    sewer: [[[-6, 3.5, 7.5], [-2, 3, 7], [0, .5, 2], [2, .5, 2]], [[4, .7, 6], [1, 1, 6], [-3, 1.5, 0], [-5, 1.8, 0]]],
    snow: [[[-6, 2.2, 8], [0, 2.4, 8.5], [-2, 2, 0], [2, 2.5, 0]], [[3, 1, 5], [-1, 1.2, 5.5], [0, 4, -3], [-3, 4, -3]]],
    church: [[[0, 1.4, 8], [0, 2.2, 6], [0, 2, 0], [0, 3.5, 0]], [[-7, 1, 5], [-3, 1.4, 4], [0, 1, 1], [3, 2, 0]]],
    camp: [[[-7, 1.5, 7.2], [-1.5, 1.7, 7.4], [-4, 1.8, -2], [2, 2.2, -2]], [[6, .9, 4.5], [3, 1.3, 5.5], [1, 4.6, -4], [-4, 4.2, -4]]] } };
function tourStart() { if (TOUR.saved == null) TOUR.saved = G.map; NAMES.forEach(n => { chars[n].obj.visible = false; chars[n].tr.o.visible = false; }); if (TOUR.i < 0) tourGo(0); }
function tourGo(i) { TOUR.i = i; TOUR.t = 0; const m = TOUR.order[Math.floor(i / 2) % TOUR.order.length]; if (G.map !== m) setMap(m); TOUR.shot = TOUR.shots[m][i % 2]; }
function tourTick(dt) { TOUR.t += dt; const u = TOUR.t / TOUR.dur; TOUR.e = u * u * (3 - 2 * u); const c = $('#cine'); const mapEnd = TOUR.i % 2 === 1; c.style.opacity = mapEnd ? Math.max(0, Math.min(1, (TOUR.t - TOUR.dur + .6) / .6)) : Math.max(0, 1 - TOUR.t / .7); if (TOUR.t >= TOUR.dur) tourGo(TOUR.i + 1); }
window.TOUR = TOUR; window.tourGo = i => tourGo(i);
function tourEnd() { $('#cine').style.opacity = 0; TOUR.i = -1; if (TOUR.saved != null) { G.map = TOUR.saved; TOUR.saved = null; } }
// shader warm-up: every arena + the select room has its own set of lights / fog, and three.js recompiles every material the first
// time it sees a new combination -> that was the freeze on Start / Play / Fight. Render each combination once behind the loading screen.
async function warmup() {
  const m0 = G.map, vis = NAMES.map(n => chars[n].obj.visible), culled = [];
  NAMES.forEach(n => { chars[n].obj.visible = true; }); S.traverse(o => { if (o.isMesh && o.frustumCulled) { o.frustumCulled = false; culled.push(o); } });
  const once = async snow => { try { R.compile(S, cam); snow ? comp.render() : R.render(S, cam); } catch (e) { console.warn('warmup', e); } await new Promise(r => setTimeout(r, 0)); };
  for (const m in MAPS) { inRoom(false); setMap(m); await once(m === 'snow'); }
  inRoom(true); await once(false);
  inRoom(false); culled.forEach(o => { o.frustumCulled = true; }); NAMES.forEach((n, i) => { chars[n].obj.visible = vis[i]; }); if (m0) setMap(m0); else G.map = m0;
}
function toTitle() { brawlStop(); inRoom(false); $('#msgs').textContent = ''; G.on = false; G.mode = 'title'; G.f = null; G.P = G.H = null; G.slow = 1; pick = []; paused = false; $('#pause').className = ''; document.body.className = 'title'; tourStart(); }
function toMenu() { brawlStop(); inRoom(false); $('#msgs').textContent = ''; G.on = false; G.mode = 'menu'; G.f = null; G.P = G.H = null; G.slow = 1; pick = []; paused = false; $('#pause').className = ''; document.body.className = 'menu'; tourStart(); }
// the character select happens in the interrogation room: the suspect under the lamp, the first pick waiting by the mirror
function inRoom(on) { ROOM.group.visible = on; if (!on) for (const n in BOARDS) BOARDS[n].visible = false; floor.visible = !on; if (on) { for (const k in MAPS) MAPS[k].scene.visible = false; barGrp.visible = false; S.fog = null; S.background = BG; hemi.intensity = .2; key.intensity = 0; rim.intensity = .45; $('#view').style.setProperty('--vig', 0); } else { rim.intensity = 1.3; if (G.map) setMap(G.map); } }
const isSplit = () => mode !== 'gang';
const slotLbl = k => mode === '1p' ? (k ? 'CPU' : 'YOU') : mode === 'cpu' ? 'CPU ' + (k + 1) : 'P' + (k + 1);
const pickTitle = () => $('#pickT').textContent = mode === 'gang' ? 'WAR GANG: CHOOSE YOUR LEADER' : `EDITING: ${slotLbl(G.slot || 0)}`;
const taken = n => isSplit() ? pick[1 - (G.slot || 0)] === n : pick.includes(n);
const placeSplit = () => {
  NAMES.forEach(n => { const f = chars[n]; f.obj.visible = false; f.tr.o.visible = false; });
  pick.forEach((n, k) => {
    if (!n || !chars[n]) return;
    const f = chars[n];
    f.reset(k ? .55 : -.55, 3.0, k ? -.20 : .20);
    f.obj.visible = true; f.st = 'intro';
    if (!f.a.clip || f.a.clip.name !== 'mugshot') f.a.play('mugshot', { fade: .12 });
  });
};
function slotUI() {
  const P = PORT();
  $('#sel').classList.toggle('split', isSplit());
  if (!isSplit()) { $('#go').textContent = 'SELECT'; return; }
  [0, 1].forEach(k => {
    const n = pick[k], b = $('#sl' + k), f = n ? INFO[n] : null;
    b.classList.toggle('on', !!SIDE.rdy[k]);
    b.style.setProperty('--c', k ? '#e83b3b' : '#ffcf3c');
    b.querySelector('small').textContent = slotLbl(k) + (SIDE.rdy[k] ? ' · READY' : '');
    b.querySelector('b').textContent = n || '-';
    const im = b.querySelector('img'); if (im && n && P[n]) im.src = P[n];
  });
  $('#go').textContent = 'CONTINUE';
}
function setSlot(k) {
  if (!isSplit()) return;
  G.slot = k ? 1 : 0;
  const n = pick[G.slot];
  snd.sfx('ui');
  if (n) { G.selI = NAMES.indexOf(n); G.cat = INFO[n].sex; G.sel = n; }
  catUI(); slotUI(); pickTitle(); updateCardAndGrid();
}
function updateCardAndGrid() {
  const i = G.selI ?? 0, n = NAMES[i], f = INFO[n], gg = gangOf(n);
  $('#card').style.setProperty('--c', hex(f.color));
  $('#card').innerHTML = `${mode === 'gang' ? `<em>GANG: ${gg.name}${gg.boss === n ? ' · BOSS' : ''}</em>` : ''}<small>${f.style}</small><h2>${n}</h2><p>${f.desc}</p><dl>${['Power', 'Toughness', 'Speed'].map((l, j) => `<dt>${l}</dt><dd><i style="width:${f.bars[j] * 20}%"></i></dd>`).join('')}</dl><div class=mv><span>SIGNATURE</span>${f.skill}</div><div class=mv><span>FINISHER</span>${f.ulti}</div>`;
  document.querySelectorAll('#grid button').forEach((b, j) => {
    const nm = NAMES[j], k = pick.indexOf(nm);
    b.classList.toggle('on', j === i);
    b.disabled = isSplit() ? (k >= 0 && k !== (G.slot || 0)) : (k >= 0);
    b.dataset.p = k >= 0 ? (mode === 'gang' ? 'YOU' : slotLbl(k)) : '';
  });
}
function toSelect(keep) {
  brawlStop(); tourEnd(); $('#msgs').textContent = ''; G.on = false; G.mode = 'select'; G.f = null; G.P = G.H = null; G.slow = 1;
  document.body.className = 'select'; inRoom(true);
  NAMES.forEach(n => { const f = chars[n]; f.reset(0, 3.0, 0); f.obj.visible = false; f.st = 'intro'; f.tr.o.visible = false; });
  if (isSplit()) {
    const a = keep && chars[keep] ? keep : (NAMES[G.selI ?? 0] || NAMES[0]);
    const b = (pick[1] && pick[1] !== a && chars[pick[1]]) ? pick[1] : (NAMES.find(n => n !== a) || NAMES[0]);
    pick = [a, b]; G.slot = 0; G.selI = NAMES.indexOf(a); G.sel = a; G.cat = INFO[a].sex;
    clearTimeout(SIDE.go); SIDE.cur = [NAMES.indexOf(a), NAMES.indexOf(b)]; SIDE.cat = [INFO[a].sex, INFO[b].sex]; SIDE.rdy = [false, false];
    placeSplit(); catUI(); sideUI(); pickTitle(); $('#hint').innerHTML = `<b>WASD</b> ${slotLbl(0)} <b>Q</b> female/male <b>J/Space</b> ready &nbsp; <b>&#8592;&#8594;&#8593;&#8595;</b> ${slotLbl(1)} <b>R-Shift</b> female/male <b>Enter</b> ready &nbsp; <b>Esc</b> back`;
  } else {
    pick = keep ? [keep] : []; G.slot = 0; G.sel = null;
    let i = G.selI ?? 0; while (taken(NAMES[(i + NAMES.length) % NAMES.length])) i++;
    $('#hint').innerHTML = HINT0; slotUI(); select(i); pickTitle();
  }
}
function select(i) {
  const N = NAMES.length; i = (i + N) % N; const n = NAMES[i];
  if (isSplit()) {
    if (pick[1 - (G.slot || 0)] === n) return;
    G.selI = i; G.cat = INFO[n].sex; G.sel = n;
    pick[G.slot || 0] = n;
    placeSplit(); catUI(); slotUI(); updateCardAndGrid();
    return;
  }
  G.selI = i; G.cat = INFO[n].sex; catUI();
  if (G.sel !== n) { const o = chars[G.sel]; if (o && !pick.includes(G.sel)) o.obj.visible = false; G.sel = n; const f = chars[n]; if (!pick.includes(n)) { f.reset(0, 3.0, 0); f.obj.visible = true; f.st = 'intro'; f.a.play('mugshot', { fade: .05 }); } }
  updateCardAndGrid();
}
// fighters are split into tabs (FEMALE / MALE): the arrows move inside the open tab, Q / E (or a click on the tab) switch it
const inCat = c => NAMES.map((_, i) => i).filter(i => INFO[NAMES[i]].sex === c);
function catUI() { document.querySelectorAll('#grid button').forEach(b => b.hidden = b.dataset.cat !== G.cat); document.querySelectorAll('#cats button').forEach(b => b.classList.toggle('on', b.dataset.c === G.cat)); }
function setCat(c) { if (c === G.cat) return; const L = inCat(c); if (!L.length) return; G.cat = c; snd.sfx('ui'); select(L.find(i => !taken(NAMES[i])) ?? L[0]); }
function step(d) { const L = inCat(G.cat); let j = Math.max(0, L.indexOf(G.selI)); for (let k = 0; k < L.length; k++) { j = ((j + d) % L.length + L.length) % L.length; if (!taken(NAMES[L[j]])) break; } snd.sfx('ui'); select(L[j]); }
function confirm() {
  if (G.mode !== 'select') return;
  if (isSplit()) {
    if (pick.length < 2 || !pick[0] || !pick[1] || pick[0] === pick[1]) return;
    snd.sfx('grab'); chars[pick[0]].a.play('win', { fade: .2 }); chars[pick[1]].a.play('win', { fade: .2 });
    setTimeout(() => { if (G.mode === 'select') toSetup(); }, 450);
    return;
  }
  const n = G.sel; if (taken(n)) return; pick.push(n); snd.sfx('grab'); chars[n].a.play('win', { fade: .2 }); select(G.selI);
  if (mode === 'gang') { setTimeout(() => { if (G.mode === 'select' && pick.length === 1) toGangs(); }, 900); }
}
// ---------------- 1v1 split select: both sides pick at the same time; when both are READY the match setup opens
const SIDE = { cur: [0, 1], cat: ['F', 'F'], rdy: [false, false], go: 0 }; let HINT0 = '';
const KEYL = ['J', 'Enter'];
function sideBuild() {
  const P = PORT(); HINT0 = $('#hint').innerHTML;
  [0, 1].forEach(k => {
    const s = document.createElement('div'); s.className = 'side'; s.id = 'side' + k;
    s.innerHTML = '<div class="scard"></div><div class="scats"></div><div class="sgrid"></div><button class="srdy"></button>'; $('#sel').appendChild(s);
    Object.entries(CATS).forEach(([c, l]) => { const b = document.createElement('button'); b.dataset.c = c; b.textContent = l; b.onclick = () => { snd.start(); sideCat(k, c); }; s.querySelector('.scats').appendChild(b); });
    NAMES.forEach((n, i) => { const b = document.createElement('button'); b.innerHTML = `<img src="${P[n] || ''}" alt=""><span>${n}</span>`; b.dataset.cat = INFO[n].sex; b.onclick = () => { snd.start(); if (SIDE.cur[k] === i && !SIDE.rdy[k]) sideReady(k); else sideSel(k, i, true); }; s.querySelector('.sgrid').appendChild(b); });
    s.querySelector('.srdy').onclick = () => { snd.start(); sideReady(k); };
  });
}
function sideUI() {
  [0, 1].forEach(k => {
    const s = $('#side' + k), i = SIDE.cur[k], n = NAMES[i], f = INFO[n], other = pick[1 - k], r = SIDE.rdy[k];
    s.classList.toggle('rdy', r);
    s.querySelector('.scard').innerHTML = `<small>${f.style}</small><h2>${n}</h2><p>${f.desc}</p><dl>${['Power', 'Toughness', 'Speed'].map((l, j) => `<dt>${l}</dt><dd><i style="width:${f.bars[j] * 20}%"></i></dd>`).join('')}</dl><div class=mv><span>SIGNATURE</span>${f.skill}</div><div class=mv><span>FINISHER</span>${f.ulti}</div>`;
    s.querySelectorAll('.scats button').forEach(b => b.classList.toggle('on', b.dataset.c === SIDE.cat[k]));
    s.querySelectorAll('.sgrid button').forEach((b, j) => { const nm = NAMES[j]; b.hidden = b.dataset.cat !== SIDE.cat[k]; b.classList.toggle('on', j === i); b.disabled = nm === other; b.dataset.p = j === i ? slotLbl(k) : nm === other ? slotLbl(1 - k) : ''; });
    s.querySelector('.srdy').innerHTML = r ? `READY &#10003;<i>${KEYL[k]}: CHANGE</i>` : `READY<i>${KEYL[k]}</i>`;
  });
  slotUI();
}
function sideSel(k, i, click) {
  const n = NAMES[i]; if (n === pick[1 - k]) return;
  if (SIDE.rdy[k]) { if (!click) return; SIDE.rdy[k] = false; clearTimeout(SIDE.go); }
  const old = pick[k]; SIDE.cur[k] = i; SIDE.cat[k] = INFO[n].sex; pick[k] = n; snd.sfx('ui');
  if (old !== n) { if (old && chars[old] && old !== pick[1 - k]) chars[old].obj.visible = false; const f = chars[n]; f.reset(k ? .55 : -.55, 3.0, k ? -.20 : .20); f.obj.visible = true; f.st = 'intro'; f.tr.o.visible = false; f.a.play('mugshot', { fade: .12 }); }
  sideUI();
}
function sideStep(k, d) { if (SIDE.rdy[k]) return; const L = inCat(SIDE.cat[k]); let j = Math.max(0, L.indexOf(SIDE.cur[k])); for (let q = 0; q < L.length; q++) { j = ((j + d) % L.length + L.length) % L.length; if (NAMES[L[j]] !== pick[1 - k]) break; } sideSel(k, L[j]); }
function sideCat(k, c) { if (SIDE.rdy[k] || c === SIDE.cat[k]) return; const L = inCat(c); if (!L.length) return; SIDE.cat[k] = c; snd.sfx('ui'); const i = L.find(i => NAMES[i] !== pick[1 - k]); if (i !== undefined) sideSel(k, i); else sideUI(); }
function sideReady(k) {
  if (G.mode !== 'select') return; SIDE.rdy[k] = !SIDE.rdy[k]; clearTimeout(SIDE.go);
  const f = chars[pick[k]]; snd.sfx(SIDE.rdy[k] ? 'grab' : 'ui'); f.a.play(SIDE.rdy[k] ? 'win' : 'mugshot', { fade: .2 }); sideUI();
  if (SIDE.rdy[0] && SIDE.rdy[1]) { snd.sfx('cheer'); SIDE.go = setTimeout(() => { if (G.mode === 'select' && SIDE.rdy[0] && SIDE.rdy[1]) toSetup(); }, 800); }
}
function sideCancel() { if (!SIDE.rdy[0] && !SIDE.rdy[1]) return false; clearTimeout(SIDE.go); [0, 1].forEach(k => { if (SIDE.rdy[k]) { SIDE.rdy[k] = false; chars[pick[k]].a.play('mugshot', { fade: .2 }); } }); snd.sfx('ui'); sideUI(); return true; }
function back() { snd.sfx('ui'); if (G.mode === 'gangs') return toSelect(); if (G.mode === 'setup') return toSelect(pick[0]); return toMenu(); }
// match setup: both fighters already standing in the chosen arena, the camera drifts round them
const ARENA = { subway: ['Station', 'Subway platform. The trains do not stop for you.'], sewer: ['Sewer', 'Storm drain pit. Knee-high flood every 24 s.'], train: ['Train', 'Inside a moving car. Hold on when it brakes.'], snow: ['Rain', 'Night square, giant screens, a storm every 30 s.'], church: ['Church', 'Gothic skatepark. Lightning and loose boards.'], camp: ['Camp', 'Gang hideout in an old loft. The power cuts out every 28 s.'] };
let STAGE_SEL = 'subway', STGS = null;
const STG = () => STGS || (STGS = (() => { try { return JSON.parse($('#stages')?.textContent || '{}'); } catch { return {}; } })());
const STAGE_KEYS = ['subway', 'sewer', 'train', 'snow', 'church', 'camp'];
function stagePreview(v) {
  STAGE_SEL = v;
  const S = STG(), col = $('#stCollage'), hero = $('#stHero'), q = $('#stQ');
  if (!col.childElementCount) {
    STAGE_KEYS.forEach(k => { const d = document.createElement('div'); d.className = 'sl'; d.innerHTML = `<img src="${S[k] || ''}" alt="">`; col.appendChild(d); });
    document.querySelectorAll('#arena button').forEach(b => { const k = b.dataset.v, im = b.querySelector('img'); if (im && S[k]) im.src = S[k]; });
  }
  const isRand = v === 'random';
  col.style.display = isRand ? 'flex' : 'none';
  q.style.display = isRand ? 'grid' : 'none';
  hero.style.display = isRand ? 'none' : 'block';
  if (!isRand && S[v]) hero.src = S[v];
  $('#stTitle').textContent = isRand ? 'RANDOM' : (ARENA[v]?.[0] || v).toUpperCase();
  $('#stDesc').textContent = isRand ? 'Picks one of the 6 New York battlegrounds at random.' : (ARENA[v]?.[1] || '');
  document.querySelectorAll('#arena button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  if (!isRand && MAPS[v]) setMap(v);
}
function setupUI() {
  const P = PORT();
  pick.forEach((n, i) => { const e = $('#vs' + (i + 1)); e.style.setProperty('--c', i ? '#e83b3b' : '#ffcf3c'); e.querySelector('img').src = P[n] || ''; e.querySelector('b').textContent = n; e.querySelector('small').textContent = mode === '1p' ? (i ? 'CPU' : 'YOU') : mode === 'cpu' ? 'CPU ' + (i + 1) : 'PLAYER ' + (i + 1); });
  $('#lvlBox').style.display = mode === '2p' ? 'none' : '';
  const on = (id, v) => document.querySelectorAll(id + ' button').forEach(b => b.classList.toggle('on', b.dataset.v === String(v)));
  on('#mode', mode); on('#lvl', level);
  stagePreview(STAGE_SEL || G.map || 'subway');
}
function toSetup() { G.mode = 'setup'; document.body.className = 'setup'; inRoom(false); const [a, b] = pick.map(n => chars[n]); NAMES.forEach(n => { chars[n].obj.visible = pick.includes(n); }); a.reset(-1.35, 3.6, Math.PI / 2); b.reset(1.35, 3.6, -Math.PI / 2); for (const f of [a, b]) { f.st = 'intro'; f.a.play('intro', { fade: .05 }); } STAGE_SEL = G.map || 'subway'; setupUI(); snd.sfx('cheer'); }
let PORTS = null; const PORT = () => PORTS || (PORTS = (() => { try { return JSON.parse($('#portraits')?.textContent || '{}'); } catch { return {}; } })());
function openMatchCard(kind) {
  const P = PORT(), lvlName = ['EASY', 'NORMAL', 'HARD'][level];
  if (kind !== 'gang' && STAGE_SEL === 'random') { const rk = STAGE_KEYS[Math.floor(Math.random() * STAGE_KEYS.length)]; setMap(rk); }
  const mapKey = kind === 'gang' ? 'sewer' : G.map, [aName, aDesc] = ARENA[mapKey] || [mapKey, ''];
  if (kind === 'gang') {
    const mine = gangOf(pick[0]), r = G.rival;
    $('#mcMode').textContent = `WAR GANG · ${lvlName}`;
    $('#mcArena').textContent = aName.toUpperCase();
    $('#mcDesc').textContent = aDesc;
    [[pick[0], mine.name, `${INFO[pick[0]].style} · ${mine.crew + 1} FIGHTERS`, mine.color, '#mcA'],
     [r.boss, r.name, `BOSS · ${r.crew + 1} FIGHTERS`, r.color, '#mcB']].forEach(([n, top, sub, col, id]) => {
      const e = $(id); e.style.setProperty('--c', hex(col)); e.querySelector('img').src = P[n] || '';
      e.querySelector('small').textContent = top; e.querySelector('b').textContent = n; e.querySelector('span').textContent = sub;
    });
  } else {
    $('#mcMode').textContent = mode === '2p' ? '2 PLAYERS' : mode === 'cpu' ? `WATCH CPU · ${lvlName}` : `1P VS CPU · ${lvlName}`;
    $('#mcArena').textContent = aName.toUpperCase();
    $('#mcDesc').textContent = aDesc;
    pick.forEach((n, i) => {
      const f = INFO[n], e = $(i ? '#mcB' : '#mcA');
      e.style.setProperty('--c', hex(f.color)); e.querySelector('img').src = P[n] || '';
      e.querySelector('small').textContent = mode === '1p' ? (i ? 'CPU' : 'YOU') : mode === 'cpu' ? 'CPU ' + (i + 1) : 'PLAYER ' + (i + 1);
      e.querySelector('b').textContent = n; e.querySelector('span').textContent = f.style;
    });
  }
  $('#mcBar').style.width = '0%';
  PRE = { kind, t: 0, dur: 3.0, mapKey };
  G.mode = 'matchcard'; document.body.className = 'matchcard'; snd.sfx('whooshBig');
}
function finishMatchCard() {
  if (!PRE) return;
  const k = PRE.kind; PRE = null;
  if (k === 'gang') brawlStart(true); else startMatch(true);
}
function introTag(top, big, col) {
  const e = $('#introTag');
  if (!big) { e.className = ''; return; }
  e.style.setProperty('--c', hex(col ?? 0xffcf3c));
  e.querySelector('i').textContent = top;
  e.querySelector('b').textContent = big;
  e.className = 'on';
}
function startIntro(kind, a, b) {
  CINE = { kind, a, b, t: 0, dur: 6.0, cut: -1, snap: true };
  G.mode = 'intro'; G.on = true;
  document.body.className = kind === 'gang' ? 'intro gang' : 'intro';
  $('#introTag').className = '';
  $('#cine').style.opacity = 1;
  snd.sfx('cheer');
}
function finishIntro() {
  if (!CINE) return;
  const kind = CINE.kind; CINE = null;
  introTag('', ''); $('#cine').style.opacity = 0;
  G.mode = 'fight';
  document.body.className = kind === 'gang' ? 'fight gang' : 'fight';
  if (kind === 'gang') {
    const W = G.brawl; G.introT = 1.6;
    ui.msg(W.mine.name, hex(W.mine.color), 1500);
    ui.msg('VS ' + W.rival.name, hex(W.rival.color), 1500);
  } else {
    G.introT = 1.6;
    cp.set(0, 1.6, 7.2); look.set(0, 1.1, 3.6); caz = 0;
    ui.msg('ROUND ' + (rounds[0] + rounds[1] + 1), '#fff', 1200, true);
  }
  snd.sfx('cheer');
}
function startMatch(withCine = false) { brawlStop(); $('#again').textContent = 'Rematch'; $('#back').textContent = 'Change fighters'; tourEnd(); inRoom(false); NAMES.forEach(n => { chars[n].obj.visible = true; }); rounds = [0, 0]; const f = pick.map(n => chars[n]); G.f = f; f.forEach(q => { q.mom = 0; }); ais = [mode === 'cpu' ? new AI(level) : null, mode === '2p' ? null : new AI(level)]; f.forEach((q, i) => { q.ai = ais[i]; }); const rest = NAMES.filter(n => !pick.includes(n)).map(n => chars[n]); G.crowd = rest; rest.forEach((q, i) => { const s = i % 2 ? 1 : -1, c = MAPS[G.map].crowd(i); q.reset(c[0], c[2], -s * Math.PI / 2); q.p.y = c[1]; q.st = 'intro'; q.a.play('watch', { fade: .01 }); q.tr.o.visible = false; }); const portraits = PORT(); ['#p1', '#p2'].forEach((s, i) => { $(s).style.setProperty('--c', hex(f[i].i.color)); $(s + ' h3').textContent = f[i].name; $(s + ' .sk').textContent = f[i].i.skill; const im = $(s + ' .face'); if (im && portraits[f[i].name]) im.src = portraits[f[i].name]; }); $('#help').style.display = mode === 'cpu' ? 'none' : ''; round(withCine); }
function round(withCine = false) { $('#msgs').textContent = ''; G.mode = 'fight'; G.over = false; G.P = G.H = null; G.sl = null; G.slow = 1; G.time = 60; G.introT = 1.9; G.on = true; G.side = 0; document.body.className = 'fight'; $('#ult').className = ''; const [a, b] = G.f; a.reset(-1.35, 3.6, Math.PI / 2); b.reset(1.35, 3.6, -Math.PI / 2); for (const f of G.f) { f.hitWall = false; f.st = 'intro'; f.a.play('intro', { fade: .01 }); f.inp = {}; } cp.set(0, 1.6, 7.2); look.set(0, 1.1, 3.6); caz = 0; gloveOn(false); arms.reset(G.f, 3); if (withCine) startIntro('1v1', a, b); else { ui.msg('ROUND ' + (rounds[0] + rounds[1] + 1), '#fff', 1300, true); snd.sfx('cheer'); } }
function endRound() { const i = G.f.indexOf(G.winner); rounds[i]++; if (rounds[i] >= 2) { G.on = false; document.body.className = 'result'; $('#rName').textContent = G.winner.name; $('#rSub').textContent = mode === '1p' ? (i === 0 ? 'You win!' : 'You lose. Try again?') : 'Won ' + rounds[0] + ' - ' + rounds[1]; $('#result').style.setProperty('--c', hex(G.winner.i.color)); } else round(); }
// ================================================================== TAWURAN: stage flow (the fighting itself is brawlTick + gang.js)
function brawlStop() { if (!G.brawl) return; G.brawl.stop(); G.brawl = null; G.all = null; }
// rival gang pick: your fighter and the rival boss face off in the sewer while you choose
function toGangs() {
  G.mode = 'gangs'; G.f = null; document.body.className = 'gangs'; inRoom(false); setMap('sewer'); const mine = gangOf(pick[0]); if (!G.rival || G.rival === mine) G.rival = GANGS.find(g => g !== mine);
  NAMES.forEach(n => { chars[n].obj.visible = false; chars[n].gangShown = null; }); const a = chars[pick[0]]; a.reset(-1.35, 3.6, Math.PI / 2); a.obj.visible = true; a.st = 'intro'; a.a.play('intro', { fade: .05 }); gangsUI(); snd.sfx('cheer');
}
function gangsUI() {
  const mine = gangOf(pick[0]), r = G.rival, P = PORT(), who = g => [g.boss, ...g.members].join(', ');
  for (const n of NAMES) if (n !== pick[0]) chars[n].obj.visible = n === r.boss; const b = chars[r.boss]; if (b.gangShown !== r) { b.gangShown = r; b.reset(1.35, 3.6, -Math.PI / 2); b.st = 'intro'; b.a.play('intro', { fade: .05 }); }
  $('#gMine').innerHTML = `<b style="color:${hex(mine.color)}">${mine.name}</b><small>${who(mine)}</small>`;
  $('#gList').innerHTML = GANGS.filter(g => g !== mine).map(g => `<button data-v="${g.id}" class="${g === r ? 'on' : ''}"><b>${g.name}</b><small>Boss ${g.boss} · ${g.members.length ? g.members.join(', ') + ' · ' : ''}${g.crew + 1} strong<br>${g.desc}</small></button>`).join('');
  $('#gList').querySelectorAll('button').forEach(e => e.onclick = () => { snd.start(); snd.sfx('ui'); G.rival = GANGS.find(g => g.id === e.dataset.v); gangsUI(); });
  [[pick[0], mine, '#gv1'], [r.boss, r, '#gv2']].forEach(([n, g, id]) => { const e = $(id); e.style.setProperty('--c', hex(g.color)); e.querySelector('img').src = P[n] || ''; e.querySelector('b').textContent = n; e.querySelector('small').textContent = g.name; });
  document.querySelectorAll('#glvl button').forEach(e => e.classList.toggle('on', e.dataset.v === String(level)));
}
function brawlStart(withCine = false) {
  tourEnd(); inRoom(false); $('#msgs').textContent = ''; setMap('sewer'); NAMES.forEach(n => { chars[n].obj.visible = false; chars[n].tr.o.visible = false; chars[n].gangShown = null; }); G.crowd = [];
  G.brawl = brawl; brawl.start(G.rival, pick[0], level); G.all = brawl.all; arms.reset(brawl.all.filter(f => f.obj.visible), 7, 9); const pc = brawl.pc, boss = brawl.boss, mine = brawl.mine, r = brawl.rival; G.f = [pc, pc];
  G.mode = 'fight'; G.over = false; G.P = G.H = null; G.sl = null; G.slow = 1; G.time = 0; G.introT = 2.6; G.on = true; G.side = 0; G.winner = null; paused = false; $('#pause').className = '';
  document.body.className = 'fight gang'; $('#ult').className = ''; gloveOn(false); $('#help').style.display = ''; $('#gang .ta i').textContent = mine.name; $('#gang .te i').textContent = r.name;
  const P = PORT(); [pc, boss].forEach((f, i) => { const s = i ? '#p2' : '#p1'; $(s).style.setProperty('--c', hex(f.i.color)); $(s + ' h3').textContent = i ? f.name + ' · BOSS' : f.name; $(s + ' .sk').textContent = f.i.skill; const im = $(s + ' .face'); if (im && P[f.name]) im.src = P[f.name]; });
  cp.set(pc.p.x + 1.5, 2.4, 8); look.set(pc.p.x + 1.5, 1, 3.6); caz = 0;
  if (withCine) startIntro('gang', pc, boss);
  else { ui.msg(mine.name, hex(mine.color), 2400); ui.msg('VS ' + r.name, hex(r.color), 2400); snd.sfx('cheer'); }
}
function brawlOver() {
  const W = G.brawl, win = W.result === 'win';
  G.on = false; document.body.className = 'result'; $('#rName').textContent = win ? W.pc.name : 'JUMPED'; $('#rSub').textContent = win ? `${W.rival.name} is down. The sewer belongs to ${W.mine.name}.` : `${W.rival.name} got you.`;
  $('#result').style.setProperty('--c', hex(win ? W.mine.color : W.rival.color)); $('#again').textContent = 'Rematch'; $('#back').textContent = 'Choose another gang';
}
function pause() { paused = !paused; $('#pause').className = paused ? 'on' : ''; }

// ================================================================== main tick
function hud() { const W = G.brawl, f = W ? [W.pc, W.boss] : G.f; if (W) { const [a, e] = W.counts(); $('#gang .ga').textContent = a; $('#gang .ge').textContent = e; } ['#p1', '#p2'].forEach((s, i) => { const q = f[i], e = $(s); e.querySelector('.hp').style.width = q.hp / q.maxhp * 100 + '%'; e.querySelector('.gh').style.width = q.ghost / q.maxhp * 100 + '%'; e.querySelector('.rc').style.width = (q.hp + (q.hpr || 0)) / q.maxhp * 100 + '%'; e.querySelector('.mo').style.width = q.mom + '%'; e.classList.toggle('hot', q.mom >= 100); e.querySelector('.sk').style.setProperty('--k', clamp(q.cd / 7, 0, 1)); e.querySelector('.rd').textContent = '●'.repeat(rounds[i]) + '○'.repeat(2 - rounds[i]); const c = e.querySelector('.cb'); c.textContent = q.combo > 1 ? q.combo + ' HIT' : ''; e.classList.toggle('danger', !!q.danger); const m = e.querySelector('.dm'); m.textContent = ''; m.classList.remove('big'); }); $('#time').textContent = W ? 'WAR GANG' : Math.ceil(G.time); }
function brawlTick(dt, rt) {   // TAWURAN: the 1v1 tick below, for everyone on the field
  const W = G.brawl, pc = W.pc, all = W.all.filter(f => f.obj.visible);
  if (G.introT > 0) { G.introT -= dt; if (G.introT <= 0) { for (const f of all) if (f.st === 'intro') f.free(.2); ui.msg('WAR GANG!', '#ffcf3c', 900, true); snd.sfx('bell'); } }
  const P = G.P; if (P?.pre > 0) { P.pre -= rt; dt *= .05; if (P.pre <= 0) { snd.sfx('whooshBig'); P.snap = true; $('#ult').className = 'on out'; } }
  const live = G.introT <= 0 && !G.over, inp = live ? human(0) : {}; if (live && hit.has('Tab')) W.cycle();
  W.think(dt, inp, live);
  for (const f of all) { const i = f.pc ? inp : f.nin; if (f.st === 'pair' && dt > 0 && f.pc) G.pairInput(f, i); if (f.st !== 'pair' && !f.ko && dt > 0) { G.quiet = !W.loud(f); f.control(i, W.look(f), G, dt); } else if (dt === 0 && f.pc && live) { const k = BTN.find(k => inp[k]); if (k) f.buf = { k, t: .26 }; } } G.quiet = false; hit.clear();
  const n = Math.max(1, Math.ceil(dt / .017)); for (let s = 0; s < n; s++) { for (const f of all) { if (!f.obj.visible) continue; G.quiet = !W.loud(f); f.update(dt / n, W.look(f), G); } G.quiet = false; G.holdStep(dt / n); G.pairStep(dt / n); }
  const push = train.push ? train.push() : 0; if (push && live && !G.P) for (const f of all) if (f.p.y < .05 && !['air', 'track', 'held', 'pair', 'down', 'hit'].includes(f.st)) f.slide(push * dt, 0);
  arms.tick(dt, rt, all); W.separate(); G.f[1] = pc.tg && pc.tg.obj.visible && pc.dist(pc.tg) < 6.5 ? pc.tg : pc;   // the camera frames you and whoever you are locked on
  for (const f of all) { if (!f.obj.visible) continue; f.hot = f.mom >= 100 || (G.P?.kind === 'ulti' && G.P.a === f); if (f.hot && Math.random() < rt * 46) { const b = f.obj.getObjectByName(['Hand_L', 'Hand_R', 'Foot_L', 'Foot_R', 'Chest'][Math.floor(Math.random() * 5)]); b.getWorldPosition(V); fx.ember(V, f.i.color === 0x5d8dff ? 0x70a0ff : f.i.color); } f.present(fx, Math.max(dt, .0001)); }
  W.rings(rt);
  if (G.over && !G.P) { G.overT += rt; if (G.overT > 2.1 && G.mode !== 'win') { G.mode = 'win'; const w = G.winner; if (!w.ko && !['track', 'air', 'down', 'held', 'hold'].includes(w.st)) { w.yaw = clamp(wrap(Math.atan2(cp.x - w.p.x, cp.z - w.p.z)), -2, 2); w.st = 'win'; w.ry = 0; w.a.play('win', { fade: .3 }); } W.celebrate(); } if (G.overT > 5.2 && G.on) brawlOver(); }
  hud(); key.target.position.set(pc.p.x, 0, pc.p.z); snd.music(pc.mom >= 100);
}
function tick(rt) {
  if (paused) return; let dt = rt; if (G.stop > 0) { G.stop -= rt; dt = 0; } let want = G.slow; if (G.sl) { want = Math.min(want, G.sl.v); if ((G.sl.t -= rt) <= 0) G.sl = null; } G.ts += (want - G.ts) * Math.min(1, rt * 16); dt *= G.ts; G.hypeT = (G.hypeT || 0) - rt;
  snd.title(G.mode === 'title' || G.mode === 'menu', rt);
  train.update(['select', 'setup', 'gangs', 'matchcard', 'intro', 'menu', 'title'].includes(G.mode) ? rt : dt || rt * .0001);
  if (arms?.items.length && (!G.f || ['select', 'setup', 'menu', 'title', 'gangs'].includes(G.mode))) arms.clear();
  if (G.mode === 'matchcard' && PRE) {
    PRE.t += rt; $('#mcBar').style.width = clamp(PRE.t / PRE.dur, 0, 1) * 100 + '%';
    if (PRE.t >= PRE.dur || hit.has('Enter') || hit.has('Space')) { snd.sfx('ui'); finishMatchCard(); }
    hit.clear(); snd.music(false);
  } else if (G.mode === 'intro' && CINE) {
    CINE.t += rt;
    const cutN = Math.min(3, Math.floor(CINE.t / 1.5));
    if (cutN !== CINE.cut) {
      CINE.cut = cutN; CINE.snap = true;
      const a = CINE.a, b = CINE.b;
      if (cutN === 0) introTag('ARENA', (ARENA[G.map]?.[0] || G.map).toUpperCase(), 0xffcf3c);
      else if (cutN === 1) introTag(CINE.kind === 'gang' ? G.brawl.mine.name : 'FIGHTER 1', a.name, CINE.kind === 'gang' ? G.brawl.mine.color : a.i.color);
      else if (cutN === 2) introTag(CINE.kind === 'gang' ? `${G.brawl.rival.name} · BOSS` : 'FIGHTER 2', b.name, CINE.kind === 'gang' ? G.brawl.rival.color : b.i.color);
      else introTag(CINE.kind === 'gang' ? 'WAR GANG' : 'FACE-OFF', `${a.name} VS ${b.name}`, 0xffcf3c);
      if (cutN > 0) snd.sfx('whoosh');
    }
    $('#cine').style.opacity = CINE.t < .45 ? 1 - CINE.t / .45 : 0;
    const animList = CINE.kind === 'gang' ? (G.all?.filter(f => f.obj.visible) || []) : [...(G.f || []), ...(G.crowd || [])];
    for (const f of animList) { f.a.update(rt); if (f.a.done && f.a.clip.name === 'intro') f.a.locomotion(.3); f.a.apply(); f.obj.position.copy(f.p); f.obj.rotation.y = f.yaw; if (f.cigB) { f.obj.updateMatrixWorld(true); f.smokeFx(fx, rt); } }
    key.target.position.set((CINE.a.p.x + CINE.b.p.x) / 2, 0, (CINE.a.p.z + CINE.b.p.z) / 2);
    if (CINE.t >= CINE.dur || hit.has('Enter') || hit.has('Space') || hit.has('Escape')) finishIntro();
    hit.clear(); snd.music(false);
  } else if (G.f && G.brawl && !['select', 'setup', 'menu', 'title'].includes(G.mode)) brawlTick(dt, rt);
  else if (G.f && !['select', 'setup', 'menu', 'title'].includes(G.mode)) {
    const [a, b] = G.f; if (G.introT > 0) { G.introT -= dt; if (G.introT <= 0) { for (const f of G.f) { f.free(.2); } ui.msg('FIGHT!', '#ffcf3c', 800, true); snd.sfx('bell'); } }
    const P = G.P; if (P?.pre > 0) { P.pre -= rt; dt *= .05; if (P.pre <= 0) { snd.sfx('whooshBig'); P.snap = true; $('#ult').className = 'on out'; } }
    const live = G.introT <= 0 && !G.over; G.f.forEach((f, i) => { const o = G.f[1 - i], inp = !live ? {} : ais[i] ? ais[i].think(f, o, G, dt) : human(ais[0] ? 1 : i); if (f.st === 'pair' && dt > 0 && !ais[i]) G.pairInput(f, inp); if (f.st !== 'pair' && !f.ko && dt > 0) f.control(inp, o, G, dt); else if (dt === 0 && !ais[i] && live) { const k = BTN.find(k => inp[k]); if (k) f.buf = { k, t: .26 }; } }); hit.clear();
    if (live && !G.P) { G.time -= dt; if (G.time <= 0) { G.over = true; G.overT = 0; G.winner = a.hp / a.maxhp >= b.hp / b.maxhp ? a : b; ui.msg('TIME UP', '#fff', 1600, true); } }
    const n = Math.max(1, Math.ceil(dt / .017)); for (let i = 0; i < n; i++) { a.update(dt / n, b, G); b.update(dt / n, a, G); G.holdStep(dt / n); G.pairStep(dt / n); }
    arms.tick(dt, rt, G.f); (crowd ||= new Crowd({ npcs, G, sfx })).tick(dt, G.f); const push = train.push ? train.push() : 0; if (push && live && !G.P) for (const f of G.f) if (f.p.y < .05 && !['air', 'track', 'held', 'pair', 'down', 'hit'].includes(f.st)) f.slide(push * dt, 0);   // train inertia / blizzard wind
    if (!G.P && !G.H) { const d = a.dist(b), s = f => !['down', 'air', 'track', 'climb', 'getup'].includes(f.st); if (d < .58 && s(a) && s(b)) { const u = (.58 - d) / 2, g = a.ang(b); a.slide(-Math.sin(g) * u, -Math.cos(g) * u); b.slide(Math.sin(g) * u, Math.cos(g) * u); } }
    for (const f of G.f) { f.hot = f.mom >= 100 || (G.P?.kind === 'ulti' && G.P.a === f); if (f.hot && Math.random() < rt * 46) { const b = f.obj.getObjectByName(['Hand_L', 'Hand_R', 'Foot_L', 'Foot_R', 'Chest'][Math.floor(Math.random() * 5)]); b.getWorldPosition(V); fx.ember(V, f.i.color === 0x5d8dff ? 0x70a0ff : f.i.color); } f.present(fx, Math.max(dt, .0001)); }
    for (const c of G.crowd) { const w = G.hypeT > 0 ? 'cheer' : 'watch'; if (c.cwBusy > 0) c.cwBusy -= rt; else { if (c.a.clip.name !== w) c.a.play(w, { fade: .25 }); c.yaw = c.ang(G.f[0]) * .5 + c.ang(G.f[1]) * .5; if (c.p.x > 0 && G.map === 'subway') c.yaw = -Math.abs(c.yaw); } c.a.update(rt); c.a.apply(); c.obj.position.copy(c.p); c.obj.rotation.y = c.yaw; if (c.cigB) { c.obj.updateMatrixWorld(true); c.smokeFx(fx, rt); } }
    if (G.over && !G.P) { G.overT += rt; if (G.overT > 2.1 && G.mode !== 'win') { G.mode = 'win'; const w = G.winner; if (w.st !== 'track') { w.yaw = clamp(wrap(Math.atan2(cp.x - w.p.x, cp.z - w.p.z)), -2, 2); w.st = 'win'; w.ry = 0; w.a.play('win', { fade: .3 }); } } if (G.overT > 5.2 && G.on) endRound(); }
    hud(); key.target.position.set((a.p.x + b.p.x) / 2, 0, (a.p.z + b.p.z) / 2); snd.music(a.mom >= 100 || b.mom >= 100);
  } else if (G.mode === 'title') { tourTick(rt); key.target.position.set(0, 0, 3); if (hit.has('Enter') || hit.has('Space')) { snd.start(); snd.sfx('ui'); toMenu(); } hit.clear(); snd.music(false);
  } else if (G.mode === 'menu') { tourTick(rt); key.target.position.set(0, 0, 3); if (hit.has('Enter') || hit.has('Space')) { snd.start(); snd.sfx('ui'); toSelect(); } hit.clear(); snd.music(false);
  } else if (G.mode === 'select' || G.mode === 'setup' || G.mode === 'gangs') { for (const n of NAMES) { const f = chars[n]; if (!f.obj.visible) continue; f.a.update(rt); if (f.a.done && f.a.clip.name === 'intro') f.a.locomotion(.3); if (G.mode === 'select' && f.a.done && f.a.clip.name === 'win') f.a.play('mugshot', { fade: .3 }); f.a.apply(); f.obj.position.copy(f.p); f.obj.rotation.y = f.yaw; if (f.cigB) { f.obj.updateMatrixWorld(true); f.smokeFx(fx, rt); } }
    for (const n in BOARDS) BOARDS[n].visible = false; if (G.mode === 'select') for (const n of NAMES) if (chars[n].obj.visible) holdBoard(n);
    if (G.mode === 'select' && isSplit()) { ROOM.update(rt); key.target.position.set(0, 0, 3); const H = c => hit.has(c);   // left side: WASD / Q / J Space F, right side: arrows / R-Shift Num3 / Enter Num1
      if (H('KeyD')) sideStep(0, 1); if (H('KeyA')) sideStep(0, -1); if (H('KeyS')) sideStep(0, 5); if (H('KeyW')) sideStep(0, -5); if (H('KeyQ')) sideCat(0, SIDE.cat[0] === 'F' ? 'M' : 'F'); if (H('KeyJ') || H('Space') || H('KeyF')) sideReady(0);
      if (H('ArrowRight')) sideStep(1, 1); if (H('ArrowLeft')) sideStep(1, -1); if (H('ArrowDown')) sideStep(1, 5); if (H('ArrowUp')) sideStep(1, -5); if (H('ShiftRight') || H('Numpad3')) sideCat(1, SIDE.cat[1] === 'F' ? 'M' : 'F'); if (H('Enter') || H('NumpadEnter') || H('Numpad1')) sideReady(1);
      if ((H('Escape') || H('Backspace')) && !sideCancel()) back(); }
    else if (G.mode === 'select') { ROOM.update(rt); key.target.position.set(0, 0, 3); const H = c => hit.has(c); if (H('ArrowRight') || H('KeyD')) step(1); if (H('ArrowLeft') || H('KeyA')) step(-1); if (H('ArrowDown') || H('KeyS')) step(5); if (H('ArrowUp') || H('KeyW')) step(-5); if (H('Tab')) { if (isSplit()) setSlot(1 - (G.slot || 0)); else setCat(G.cat === 'F' ? 'M' : 'F'); } if (H('KeyQ') || H('KeyE')) setCat(G.cat === 'F' ? 'M' : 'F'); if (H('Enter') || H('KeyJ') || H('Space')) confirm(); if (H('Escape') || H('Backspace')) back(); }
    else if (G.mode === 'gangs') { key.target.position.set(0, 0, 3.6); const H = c => hit.has(c), L = GANGS.filter(g => g !== gangOf(pick[0])), i = L.indexOf(G.rival); if (H('ArrowDown') || H('KeyS') || H('ArrowUp') || H('KeyW')) { snd.sfx('ui'); G.rival = L[(i + (H('ArrowUp') || H('KeyW') ? L.length - 1 : 1)) % L.length]; gangsUI(); } if (H('ArrowRight') || H('KeyD')) { level = Math.min(2, level + 1); gangsUI(); } if (H('ArrowLeft') || H('KeyA')) { level = Math.max(0, level - 1); gangsUI(); } if (H('Enter') || H('Space')) { snd.sfx('ui'); openMatchCard('gang'); } if (H('Escape') || H('Backspace')) back(); }
    else { key.target.position.set(0, 0, 3.6); const H = c => hit.has(c), cyc = (id, d) => { const b = [...document.querySelectorAll(id + ' button')], i = b.findIndex(q => q.classList.contains('on')); b[(i + d + b.length) % b.length].click(); }; if (H('ArrowRight') || H('KeyD')) cyc('#arena', 1); if (H('ArrowLeft') || H('KeyA')) cyc('#arena', -1); if (mode !== '2p') { if (H('ArrowUp') || H('KeyW')) cyc('#lvl', 1); if (H('ArrowDown') || H('KeyS')) cyc('#lvl', -1); } if (H('Enter') || H('Space')) { snd.sfx('ui'); openMatchCard('1v1'); } if (H('Escape') || H('Backspace')) back(); }
    hit.clear(); snd.music(false); }
  key.position.copy(key.target.position).add(V.set(1.6, 7, 2.6)); const dim = G.P?.kind === 'ulti' ? .34 : 1; sizeF += (dim - sizeF) * Math.min(1, rt * 7); for (const m of dimMats) m.m.color.copy(m.c).multiplyScalar(sizeF * (train.dim ?? 1) * (MAPS[G.map]?.lit ?? 1)); fx.update(Math.max(dt, rt * .12)); camera(dt, rt); const lp = lamps[G.map]; if (lp) lp.tick(rt, sizeF * Math.min(1, train.dim ?? 1)); if (hl) { const [p, q] = G.f || []; hl.tick(rt, G.on && !!LIT[G.map] && G.mode !== 'select', look, p && q && !G.brawl ? p.p.distanceTo(q.p) : 3, G.map === 'church' ? .05 : .02); } if (ps) ps.tick(rt, spotList(), G.on && G.mode !== 'select', sizeF, G.map === 'church' ? .055 : .025);
}
// who gets a fighter spotlight: player 1, player 2 (or your lock-on target in a brawl), then every brawler still in it, closest to you first
function spotList() { const f = G.f; if (!f) return []; const L = [...new Set(f)], p = f[0]; if (G.all) L.push(...G.all.filter(o => o.obj.visible && !o.fled && !L.includes(o)).sort((x, y) => x.p.distanceTo(p.p) - y.p.distanceTo(p.p))); return L; }
let last = 0, train; function loop(t) { const rt = Math.min(.04, (t - last) / 1000 || .016); last = t; if (!window.HOLD) { tick(rt); if (!paused) npcTick(rt); draw(); } requestAnimationFrame(loop); }
window.SIMQ = (sec, step = 1 / 60) => { for (let i = 0; i < sec / step - .01; i++) tick(step); }; window.SIM = (sec, step = 1 / 60) => { for (let i = 0; i < sec / step; i++) tick(step); draw(); };
window.VIEW = (p, t) => { cam.position.set(...p); cam.lookAt(...t); cam.updateMatrixWorld(); draw(); };   /* test hook: render from any camera */ window.DBG = () => ({ T, S, R, G, cam, chars, ROOM, hemi, key, rim, arms, npcs }); window.SEL = i => { toSelect(); select(i); }; window.GANG = (n, id, l = 1) => { mode = 'gang'; level = l; toSelect(); pick = [n]; G.rival = GANGS.find(g => g.id === id) || GANGS.find(g => g !== gangOf(n)); brawlStart(); }; window.START = (a, b, m, l, map) => { mode = m; level = l; toSelect(); if (map) setMap(map); pick = [a, b]; startMatch(); };

(async () => {
  const L = new GLTFLoader(), parse = id => new Promise((ok, no) => L.parse(bytes(id), '', ok, no)), bar = p => $('#load i').style.width = clamp(p, 0, 1) * 100 + '%', M = JSON.parse(document.getElementById('moves').textContent); await new Promise(r => setTimeout(r, 30));
  stage = await parse('map'); S.add(stage.scene); bar(.3); const seen = new Set(barricades()); stage.scene.traverse(o => { if (o.isMesh) { o.material.side = o.material.name === 'subway_car' ? T.DoubleSide : T.FrontSide; if (o.material.map) o.material.map.anisotropy = 8; seen.add(o.material); } }); MAPS.subway.dim = [...seen].map(m => ({ m, c: m.color.clone() })); MAPS.subway.scene = stage.scene; MAPS.subway.hazard = new Trains(stage);
  const sw = await parse('sewer'); S.add(sw.scene); const ms = new Set(); sw.scene.traverse(o => { if (o.isMesh) { o.frustumCulled = false; if (o.material.map) o.material.map.anisotropy = 8; ms.add(o.material); } }); MAPS.sewer.dim = [...ms].map(m => ({ m, c: m.color.clone() })); MAPS.sewer.scene = sw.scene; MAPS.sewer.hazard = new Flood(sw);
  const tr = await parse('train'); S.add(tr.scene); const mt = new Set(); tr.scene.traverse(o => { if (o.isMesh) { o.frustumCulled = false; if (o.material.map) o.material.map.anisotropy = 8; mt.add(o.material); } }); MAPS.train.dim = [...mt].filter(m => !/glow/.test(m.name)).map(m => ({ m, c: m.color.clone() })); MAPS.train.scene = tr.scene; MAPS.train.hazard = new Ride(tr);
  const sn = await parse('snow'); S.add(sn.scene); const ms2 = new Set(); sn.scene.traverse(o => { if (o.isMesh) { o.frustumCulled = false; if (o.material.map) o.material.map.anisotropy = 8; ms2.add(o.material); } }); MAPS.snow.dim = [...ms2].map(m => ({ m, c: m.color.clone() })); MAPS.snow.scene = sn.scene; MAPS.snow.hazard = new Blizzard(sn);
  const ch = await parse('church'); S.add(ch.scene); const ms3 = new Set(); ch.scene.traverse(o => { if (o.isMesh) { if (/^(Bulbs|Fairy|Neon|Flames)/.test(o.name)) { o.material = o.material.clone(); o.material.name = 'church_lamp'; } o.frustumCulled = false; if (o.material.map) o.material.map.anisotropy = 8; ms3.add(o.material); } }); MAPS.church.dim = [...ms3].filter(m => !/shaft|halo|pool|glass|lamp/.test(m.name)).map(m => ({ m, c: m.color.clone() })); MAPS.church.scene = ch.scene; MAPS.church.hazard = new Chapel(ch);
  const ca = await parse('camp'); S.add(ca.scene); const ms4 = new Set(); ca.scene.traverse(o => { if (o.isMesh) { o.frustumCulled = false; if (o.material.map) o.material.map.anisotropy = 8; ms4.add(o.material); } }); MAPS.camp.dim = [...ms4].filter(m => !/neon/.test(m.name)).map(m => ({ m, c: m.color.clone() })); MAPS.camp.scene = ca.scene; MAPS.camp.hazard = new Camp(ca); for (const k in LIT) { const h = MAPS[k].hazard; h.hemi = (h.hemi ?? 2.9) * LIT[k]; h.key = (h.key ?? 2.3) * Math.min(1, LIT[k] + .35); MAPS[k].lit = LIT[k]; } lamps = makeLamps(MAPS); hl = makeHighlight(S); ps = makePlayerSpot(S); setMap('subway'); await loadWalk(); setMap('subway');
  for (const [i, n] of NAMES.entries()) { const g = await parse('c_' + n); g.scene.traverse(o => { if (o.isMesh) { o.castShadow = true; o.frustumCulled = false; o.material.roughness = .85; o.material.metalness = 0; o.material.envMapIntensity = 0; } }); S.add(g.scene); chars[n] = new Fighter(n, g, readClips(g, M[n]), fx); g.scene.traverse(o => { if (o.isMesh && o.material.alphaTest > 0) o.material.alphaToCoverage = true; }); /* hair cards: soft MSAA edges instead of a hard cut-out */ if (n === 'Jini') g.scene.traverse(o => { if (o.isMesh && /Hair/.test(o.name)) o.castShadow = false; }); /* her long hair shell would throw the low-res shadow map's blocky shadow onto her own neck and face */ chars[n].mom = 0; bar(.3 + .65 * (i + 1) / NAMES.length); await new Promise(r => setTimeout(r, 10)); }
  // red gloves for Ruth's ultimate: the glove's +Y runs along the hand, its thumb side faces forward
  const gl = await parse('gloves'), r = chars.Ruth; if (r) for (const s of ['_R', '_L']) { const m = gl.scene.getObjectByName(s === '_R' ? 'Glove_Right' : 'Glove_Left'), h = r.obj.getObjectByName('Hand' + s), d = r.obj.getObjectByName('Fingers1' + s).position.clone().normalize(), th = new T.Vector3(0, 0, 1).addScaledVector(d, -d.z).normalize(), x = th.clone().multiplyScalar(s === '_R' ? 1 : -1), z = new T.Vector3().crossVectors(x, d); m.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(x, d, z)); m.position.set(0, 0, 0).addScaledVector(d, .035); m.visible = false; m.traverse(o => { o.frustumCulled = false; if (o.isMesh) { o.material.roughness = .5; o.material.metalness = 0; } }); h.add(m); gloves.push(m); }
  // crowd NPCs: one baked rig each (male / female), cloned per spot into the map scenes
  const nm = [await parse('npc_m'), await parse('npc_f'), await parse('npc_e'), await parse('npc_r'), await parse('npc_u'), await parse('npc_l')], meta = g => Object.fromEntries(g.animations.map(a => [a.name, { dur: a.duration, loop: a.name !== 'shove' }]));
  for (const g of nm) g.scene.traverse(o => { if (o.isMesh) { o.castShadow = true; if (o.material.alphaTest > 0) o.material.alphaToCoverage = true; o.frustumCulled = false; o.material.roughness = .9; o.material.metalness = 0; o.material.envMapIntensity = 0; } });
  const nclips = nm.map(g => { const c = readClips(g, meta(g)); c.idle = c.pocket; return c; });
  arms = G.arms = new Arms({ S, fx, G, sfx, msg: (t, c, ms) => ui.msg(t, c, ms), human: f => G.brawl ? !!f.pc : !!G.f && !ais[G.f.indexOf(f)] });
  brawl = new Brawl({ S, fx, G, chars, npc: nm, say(t, c, ms, big) { const q = G.quiet; G.quiet = false; ui.msg(t, c, ms, big); G.quiet = q; } });
  const cheer = L => L.flatMap((s, i) => s[3] === 'c' ? [i] : []), ELLU = Object.fromEntries(Object.entries(NPC_SPOTS).map(([m, L]) => [m, cheer(L)[0]])), ROXX = Object.fromEntries(Object.entries(NPC_SPOTS).map(([m, L]) => [m, cheer(L)[1]])), LOU = Object.fromEntries(Object.entries(NPC_SPOTS).map(([m, L]) => [m, cheer(L)[2]])), RUTH = Object.fromEntries(Object.entries(NPC_SPOTS).map(([m, L]) => [m, L.findIndex(s => s[3] === 'p')]));   // Louisa (npc_l) third cheering spot, Ruth (npc_u, hoodie) first hands-in-pocket spot   // Ellu (npc_e) / Roxxane (npc_r) cheer on the first / second cheering spot of every map, front row
  for (const m in NPC_SPOTS) NPC_SPOTS[m].forEach(([x, y, z, kind, k], i) => { if (ELLU[m] === i) k = 2; if (ROXX[m] === i) k = 3; if (RUTH[m] === i) k = 4; if (LOU[m] === i) k = 5;
    const o = skClone(nm[k].scene); o.position.set(x, y, z); MAPS[m].scene.add(o); const a = new Animator(o, nclips[k]), base = kind === 'c' ? (i % 3 === 1 ? 'cheer2' : 'cheer') : (i % 2 ? 'pocket2' : 'pocket');
    const off = Math.random() * 3; a.play(base, { at: off }); const c = { o, a, kind, base, off, map: m, hot: i % 2 === 0, sp: .9 + Math.random() * .2, yaw: Math.atan2(-x, 3.6 - z) }; o.rotation.y = c.yaw; npcs.push(c);
  });
  bar(1); await warmup(); $('#load').remove(); NAMES.forEach((n, i) => { const b = document.createElement('button'); b.innerHTML = `<img src="${PORT()[n] || ''}" alt=""><span>${n}</span>`; b.dataset.cat = INFO[n].sex; b.onclick = () => { snd.start(); if (!isSplit() && G.selI === i) confirm(); else { snd.sfx('ui'); select(i); } }; $('#grid').appendChild(b); }); Object.entries(CATS).forEach(([c, l]) => { const b = document.createElement('button'); b.dataset.c = c; b.textContent = l; b.onclick = () => { snd.start(); setCat(c); }; $('#cats').appendChild(b); }); catUI(); sideBuild();
  const startFromTitle = () => { snd.start(); snd.sfx('ui'); toMenu(); }; $('#title').onclick = startFromTitle; $('#tStart').onclick = e => { e.stopPropagation(); startFromTitle(); };
  const seg = (id, set) => document.querySelectorAll(id + ' button').forEach(b => b.onclick = () => { snd.start(); snd.sfx('ui'); document.querySelectorAll(id + ' button').forEach(q => q.classList.toggle('on', q === b)); set(b.dataset.v); }); seg('#mode', v => { mode = v; setupUI(); }); seg('#arena', v => stagePreview(v)); seg('#lvl', v => { level = +v; }); $('#mPlay').onclick = () => { snd.start(); snd.sfx('ui'); mode = '1p'; document.querySelectorAll('#mode button').forEach(q => q.classList.toggle('on', q.dataset.v === '1p')); toSelect(); }; $('#m2p').onclick = () => { snd.start(); snd.sfx('ui'); mode = '2p'; document.querySelectorAll('#mode button').forEach(q => q.classList.toggle('on', q.dataset.v === '2p')); toSelect(); }; $('#mCtrl').onclick = () => { snd.start(); snd.sfx('ui'); pause(); }; $('#go').onclick = () => { snd.start(); confirm(); }; $('#selBack').onclick = () => { snd.start(); back(); }; $('#fight').onclick = () => { snd.start(); snd.sfx('ui'); openMatchCard('1v1'); }; $('#sl0').onclick = () => { snd.start(); sideReady(0); }; $('#sl1').onclick = () => { snd.start(); sideReady(1); }; $('#sBack').onclick = () => { snd.start(); back(); }; $('#again').onclick = () => { snd.sfx('ui'); if (G.brawl) brawlStart(); else startMatch(); }; $('#gFight').onclick = () => { snd.start(); snd.sfx('ui'); openMatchCard('gang'); }; $('#matchcard').onclick = () => { if (G.mode === 'matchcard') { snd.sfx('ui'); finishMatchCard(); } }; $('#introbar').onclick = () => { if (G.mode === 'intro') finishIntro(); }; $('#gBack').onclick = () => { snd.start(); back(); }; document.querySelectorAll('#glvl button').forEach(b => b.onclick = () => { snd.start(); snd.sfx('ui'); level = +b.dataset.v; gangsUI(); }); $('#mGang').onclick = () => { snd.start(); snd.sfx('ui'); mode = 'gang'; toSelect(); }; $('#back').onclick = () => { if (G.brawl) { brawlStop(); toGangs(); } else toSelect(); }; $('#resume').onclick = pause; $('#quit').onclick = () => { pause(); toMenu(); }; addEventListener('keydown', () => snd.start(), { once: true }); addEventListener('pointerdown', () => snd.start(), { once: true });
  toTitle(); window.READY = true; requestAnimationFrame(loop);
})().catch(e => { $('#load').innerHTML = 'Failed to load: ' + e.message; console.error(e); });
