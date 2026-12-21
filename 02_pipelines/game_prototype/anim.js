// Small animation engine: clips are baked at 30 fps, poses are blended by hand so every transition starts from what is on screen.
import * as T from 'three';
export const BONES = ['Hips', 'Spine', 'Chest', 'Neck', 'Head', ...['_L', '_R'].flatMap(s => ['Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'Fingers1', 'Fingers2', 'Fingers3', 'Thumb', 'Thumb2', 'UpperLeg', 'LowerLeg', 'Foot', 'Toes'].map(b => b + s))];
const N = BONES.length, SZ = N * 4 + 3;
export function readClips(gltf, meta) {
  const C = {};
  for (const a of gltf.animations) {
    const q = [], f = a.tracks.find(t => t.name === 'Hips.position'), n = f.times.length; for (const b of BONES) q.push(a.tracks.find(t => t.name === b + '.quaternion').values);
    const d = new Float32Array(n * SZ); for (let i = 0; i < n; i++) { for (let b = 0; b < N; b++) for (let k = 0; k < 4; k++) d[i * SZ + b * 4 + k] = q[b][i * 4 + k]; for (let k = 0; k < 3; k++) d[i * SZ + N * 4 + k] = f.values[i * 3 + k]; }
    C[a.name] = { name: a.name, n, d, hits: [], cancel: meta[a.name].dur, ...meta[a.name] };
  } return C;
}
function lerpInto(out, A, ao, B, bo, t) {                                       // out = A + (B - A) t, per bone normalised lerp
  for (let b = 0; b < N * 4; b += 4) {
    const dot = A[ao + b] * B[bo + b] + A[ao + b + 1] * B[bo + b + 1] + A[ao + b + 2] * B[bo + b + 2] + A[ao + b + 3] * B[bo + b + 3], s = dot < 0 ? -t : t, r = 1 - t; let l = 0;
    for (let k = 0; k < 4; k++) { const v = A[ao + b + k] * r + B[bo + b + k] * s; out[b + k] = v; l += v * v; } l = 1 / Math.sqrt(l || 1); for (let k = 0; k < 4; k++) out[b + k] *= l;
  } for (let k = N * 4; k < SZ; k++) out[k] = A[ao + k] * (1 - t) + B[bo + k] * t;
}
export function sample(c, t, out) { let x = t / c.dur * (c.n - 1); if (c.loop) x = ((x % (c.n - 1)) + c.n - 1) % (c.n - 1); else x = Math.min(Math.max(x, 0), c.n - 1); const i = Math.min(Math.floor(x), c.n - 2); lerpInto(out, c.d, i * SZ, c.d, (i + 1) * SZ, x - i); }
export function rootAt(c, t) { if (!c.root) return [0, 0, 0]; const x = Math.min(Math.max(t / c.dur, 0), 1) * (c.root.length - 1), i = Math.min(Math.floor(x), c.root.length - 2), f = x - i, a = c.root[i], b = c.root[i + 1]; return [0, 1, 2].map(k => a[k] + (b[k] - a[k]) * f); }
const ease = t => t * t * (3 - 2 * t);
// Dead blending: the pose we leave keeps moving with the velocity it had (decaying), and the new clip fades in over it.
// So a transition carries momentum instead of starting from a frozen snapshot.
const VN = N * 3 + 3, WMAX = 11, PMAX = 3;                                      // angular speed cap (rad/s), hip speed cap (m/s)
function measure(vel, A, B, dt) {                                               // vel = (A - B) / dt: per bone angular velocity, then hip velocity
  for (let b = 0; b < N; b++) {
    const i = b * 4, ax = A[i], ay = A[i + 1], az = A[i + 2], aw = A[i + 3], bx = -B[i], by = -B[i + 1], bz = -B[i + 2], bw = B[i + 3];
    let x = aw * bx + ax * bw + ay * bz - az * by, y = aw * by - ax * bz + ay * bw + az * bx, z = aw * bz + ax * by - ay * bx + az * bw, w = aw * bw - ax * bx - ay * by - az * bz;   // A * conj(B)
    if (w < 0) { x = -x; y = -y; z = -z; w = -w; } const s = Math.hypot(x, y, z), o = b * 3;
    if (s < 1e-7) { vel[o] = vel[o + 1] = vel[o + 2] = 0; continue; }
    let k = 2 * Math.atan2(s, w) / (s * dt); const m = s * k; if (m > WMAX) k *= WMAX / m; vel[o] = x * k; vel[o + 1] = y * k; vel[o + 2] = z * k;
  }
  for (let k = 0; k < 3; k++) vel[N * 3 + k] = Math.max(-PMAX, Math.min(PMAX, (A[N * 4 + k] - B[N * 4 + k]) / dt));
}
function drift(P, vel, dt) {                                                    // P = exp(vel dt) * P
  for (let b = 0; b < N; b++) {
    const o = b * 3, i = b * 4, wx = vel[o] * dt, wy = vel[o + 1] * dt, wz = vel[o + 2] * dt, a = Math.hypot(wx, wy, wz); if (a < 1e-7) continue;
    const s = Math.sin(a / 2) / a, qx = wx * s, qy = wy * s, qz = wz * s, qw = Math.cos(a / 2), px = P[i], py = P[i + 1], pz = P[i + 2], pw = P[i + 3];
    P[i] = qw * px + qx * pw + qy * pz - qz * py; P[i + 1] = qw * py - qx * pz + qy * pw + qz * px; P[i + 2] = qw * pz + qx * py - qy * px + qz * pw; P[i + 3] = qw * pw - qx * px - qy * py - qz * pz;
  }
  for (let k = 0; k < 3; k++) P[N * 4 + k] += vel[N * 3 + k] * dt;
}
export class Animator {
  constructor(scene, clips) { this.c = clips; this.b = BONES.map(n => scene.getObjectByName(n)); this.pose = new Float32Array(SZ); this.snap = new Float32Array(SZ); this.tmp = new Float32Array(SZ); this.acc = new Float32Array(SZ); this.last = new Float32Array(SZ); this.vel = new Float32Array(VN); this.sv = new Float32Array(VN); this.t = 0; this.clip = clips.idle; this.fade = 0; this.fadeT = 1; this.speed = 1; this.ph = 0; this.loco = null; this.w = { idle: 1, walkF: 0, walkB: 0, strafeL: 0, strafeR: 0, run: 0 }; sample(clips.idle, 0, this.pose); this.last.set(this.pose); }
  start(fade) { this.snap.set(this.pose); this.sv.set(this.vel); this.fadeT = fade; this.fade = 0; this.hl = Math.min(.05, Math.max(.02, fade * .4)); }   // a new transition starts from what is on screen, moving
  play(name, o = {}) { const c = this.c[name]; if (!c) throw Error('clip ' + name); if (this.clip === c && c.loop && !this.loco) return c; this.start(o.fade ?? .10); this.clip = c; this.t = o.at || 0; this.speed = o.speed || 1; this.loco = null; return c; }
  locomotion(fade = .16) { if (this.loco) return; this.start(fade); this.loco = true; this.clip = this.c.idle; this.t = 0; }
  still() { this.vel.fill(0); this.last.set(this.pose); }                        // teleports (reset, snapping into a pair): no momentum to carry
  // v = velocity in the fighter's own space (x = left, z = forward)
  setMove(vx, vz, running, dt) {
    const s = Math.hypot(vx, vz), g = { idle: Math.max(0, 1 - s / .7), walkF: 0, walkB: 0, strafeL: 0, strafeR: 0, run: 0 }, m = 1 - g.idle, r = running ? Math.min(1, Math.max(0, (s - 1.9) / 1.2)) : 0;
    if (s > .01) { const az = Math.abs(vz) / (Math.abs(vx) + Math.abs(vz)), ax = 1 - az; g.run = m * r; g[vz > 0 ? 'walkF' : 'walkB'] += m * (1 - r) * az; g[vx > 0 ? 'strafeL' : 'strafeR'] += m * (1 - r) * ax; }
    const k = 1 - Math.exp(-dt * 13); let rate = 0, tw = 0; for (const n in g) { this.w[n] += (g[n] - this.w[n]) * k; if (n !== 'idle') { rate += this.w[n] * s / (this.c[n].speed * this.c[n].dur); tw += this.w[n]; } } if (tw > .02) this.ph = (this.ph + dt * rate / tw) % 1;
  }
  update(dt) {
    this.t += dt * this.speed; this.fade += dt;
    if (this.loco) { let a = 0; for (const n in this.w) { const w = this.w[n]; if (w < .004) continue; const c = this.c[n]; sample(c, n === 'idle' ? this.t : this.ph * c.dur, this.tmp); a += w; if (a === w) this.acc.set(this.tmp); else lerpInto(this.acc, this.acc, 0, this.tmp, 0, w / a); } this.pose.set(this.acc); }
    else sample(this.clip, this.t, this.pose);
    if (this.fade < this.fadeT) { if (dt > 0) { drift(this.snap, this.sv, dt); const k = Math.exp(-dt * Math.LN2 / this.hl); for (let i = 0; i < VN; i++) this.sv[i] *= k; } lerpInto(this.pose, this.snap, 0, this.pose, 0, ease(this.fade / this.fadeT)); }
    if (dt > 1e-4) { measure(this.vel, this.pose, this.last, dt); this.last.set(this.pose); }   // hit-stop (dt = 0) keeps the velocity from before the freeze
  }
  apply() { const p = this.pose; for (let i = 0; i < N; i++) this.b[i].quaternion.set(p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]); this.b[0].position.set(p[N * 4], p[N * 4 + 1], p[N * 4 + 2]); }
  get done() { return !this.clip.loop && this.t >= this.clip.dur; }
}
