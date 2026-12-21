// K.O. ragdoll: a small Verlet body (15 joints, distance constraints, floor with friction) that takes over the skeleton the moment
// a fighter is knocked out. It starts from the pose on screen, gets the blow as an impulse, and gravity does the rest, so every
// K.O. falls differently and in the direction it was hit. No physics engine: ~60 constraints a step, cheap enough for a brawl.
import * as T from 'three';
const J = ['Hips', 'UpperLeg_L', 'UpperLeg_R', 'Neck', 'UpperArm_L', 'UpperArm_R', 'Head', 'LowerArm_L', 'Hand_L', 'LowerArm_R', 'Hand_R', 'LowerLeg_L', 'Foot_L', 'LowerLeg_R', 'Foot_R'];
const I = Object.fromEntries(J.map((n, i) => [n, i]));
const TORSO = [0, 1, 2, 3, 4, 5];                                                 // a rigid box: every pair constrained
const LINKS = [['Neck', 'Head'], ['UpperArm_L', 'LowerArm_L'], ['LowerArm_L', 'Hand_L'], ['UpperArm_R', 'LowerArm_R'], ['LowerArm_R', 'Hand_R'],
  ['UpperLeg_L', 'LowerLeg_L'], ['LowerLeg_L', 'Foot_L'], ['UpperLeg_R', 'LowerLeg_R'], ['LowerLeg_R', 'Foot_R']];
const SOFT = [['UpperArm_L', 'Head', .35], ['UpperArm_R', 'Head', .35]];         // the neck can flop, not snap
const MIN = [['UpperArm_L', 'Hand_L', .45], ['UpperArm_R', 'Hand_R', .45], ['UpperLeg_L', 'Foot_L', .55], ['UpperLeg_R', 'Foot_R', .55], ['Hips', 'Head', .8]];   // elbows / knees fold, never through
// bones the ragdoll turns: [bone, from joint, to joint] = the bone points along from -> to; torso bones use the torso frame
const SEG = [['UpperArm_L', 'UpperArm_L', 'LowerArm_L'], ['LowerArm_L', 'LowerArm_L', 'Hand_L'], ['UpperArm_R', 'UpperArm_R', 'LowerArm_R'], ['LowerArm_R', 'LowerArm_R', 'Hand_R'],
  ['UpperLeg_L', 'UpperLeg_L', 'LowerLeg_L'], ['LowerLeg_L', 'LowerLeg_L', 'Foot_L'], ['UpperLeg_R', 'UpperLeg_R', 'LowerLeg_R'], ['LowerLeg_R', 'LowerLeg_R', 'Foot_R'], ['Neck', 'Neck', 'Head']];
const GRAV = 13, R0 = .06, FRIC = .82, V = new T.Vector3(), V2 = new T.Vector3(), Q = new T.Quaternion(), M = new T.Matrix4();
const basis = (P, out) => {                                                       // torso frame from hips, the two hip joints and the neck
  const up = V.subVectors(P[3], P[0]).normalize(), side = V2.subVectors(P[2], P[1]); side.addScaledVector(up, -side.dot(up)).normalize();
  const fw = new T.Vector3().crossVectors(side, up); return out.setFromRotationMatrix(M.makeBasis(side, up, fw));
};
export class Ragdoll {
  constructor(obj, imp, ground = 0) {
    obj.updateMatrixWorld(true); this.b = Object.fromEntries([...J, 'Spine', 'Chest'].map(n => [n, obj.getObjectByName(n)])); this.g = ground; this.t = 0;
    this.p = J.map(n => this.b[n].getWorldPosition(new T.Vector3())); this.o = this.p.map(p => p.clone()); this.v = this.p.map(() => new T.Vector3());   // o: position before the step, v: m/s
    const d = (a, b) => this.p[a].distanceTo(this.p[b]), C = this.c = [];
    for (let a = 0; a < TORSO.length; a++) for (let b = a + 1; b < TORSO.length; b++) C.push([TORSO[a], TORSO[b], d(TORSO[a], TORSO[b]), 1, 0]);
    for (const [a, b] of LINKS) C.push([I[a], I[b], d(I[a], I[b]), 1, 0]);
    for (const [a, b, k] of SOFT) C.push([I[a], I[b], d(I[a], I[b]), k, 0]);
    for (const [a, b, f] of MIN) C.push([I[a], I[b], d(I[a], I[b]) * f, 1, 1]);   // kind 1: only pushes apart
    // rest: each driven bone's world rotation and direction now, so no bind-pose assumptions are needed
    this.seg = SEG.map(([n, a, b]) => ({ bone: this.b[n], a: I[a], b: I[b], q0: this.b[n].getWorldQuaternion(new T.Quaternion()), d0: new T.Vector3().subVectors(this.p[I[b]], this.p[I[a]]).normalize() }));
    const B0 = basis(this.p, new T.Quaternion()).invert(); this.tor = ['Hips', 'Spine', 'Chest'].map(n => ({ bone: this.b[n], q0: this.b[n].getWorldQuaternion(new T.Quaternion()).premultiply(B0) }));   // q0 = B0^-1 * Qbone: the bone in torso space
    this.loc = []; obj.traverse(o => { if (o.isBone) this.loc.push([o, o.quaternion.clone()]); });   // bones it does not drive (hands, feet, head, fingers) keep the pose they had
    // the blow: upper body takes most of it (that is what tips you over), the legs stay where they were planted
    const s = imp.power, w = [.55, .25, .25, 1, 1, 1, 1.1, .9, .8, .9, .8, .12, .05, .12, .05];
    this.p.forEach((p, i) => { V.copy(imp.flat).multiplyScalar(s * w[i]); V.y = w[i] > .5 ? .25 + Math.min(.5, Math.max(0, imp.up)) * s * .3 : 0; this.v[i].copy(V); });   // a push, not a launch: the feet stay planted, so the body topples
  }
  step(dt) {
    if (dt < 1e-3) return; this.t += dt; const n = dt > 1 / 45 ? 2 : 1, h = dt / n;   // hit-stop: frozen, like everything else
    for (let k = 0; k < n; k++) {                                                   // position based dynamics: predict, satisfy constraints, velocity = what moved
      for (let i = 0; i < this.p.length; i++) { const v = this.v[i]; v.y -= GRAV * h; v.multiplyScalar(Math.exp(-.4 * h)); this.o[i].copy(this.p[i]); this.p[i].addScaledVector(v, h); }
      for (let it = 0; it < 8; it++) {
        for (const [a, b, L, k2, kind] of this.c) {
          const A = this.p[a], B = this.p[b]; V.subVectors(B, A); const l = V.length() || 1e-6; if (kind && l >= L) continue;
          V.multiplyScalar((l - L) / l * .5 * k2); A.add(V); B.sub(V);
        }
        for (let i = 0; i < this.p.length; i++) {                                   // floor: no sinking, friction while touching
          const p = this.p[i], r = i === 6 ? .1 : R0; if (p.y < this.g + r) { p.y = this.g + r; const o = this.o[i]; o.x = p.x - (p.x - o.x) * FRIC; o.z = p.z - (p.z - o.z) * FRIC; }   // friction: give back part of the slide
        }
      }
      for (let i = 0; i < this.p.length; i++) { const v = this.v[i].subVectors(this.p[i], this.o[i]).divideScalar(h); if (this.p[i].y <= this.g + R0 + 1e-3 && v.y < 0) v.y *= -.15; }   // tiny bounce
    }
  }
  get hip() { return this.p[0]; }
  apply() {                                                                         // joints -> bones, parents first
    for (const [b, q] of this.loc) b.quaternion.copy(q);
    const B = basis(this.p, new T.Quaternion()), qw = new T.Quaternion();
    const set = (bone, w) => { bone.parent.getWorldQuaternion(Q).invert(); bone.quaternion.copy(Q.multiply(w)); bone.updateMatrixWorld(true); };
    const hips = this.b.Hips; hips.parent.updateMatrixWorld(true); hips.position.copy(hips.parent.worldToLocal(V.copy(this.p[0])));
    for (const t of this.tor) set(t.bone, qw.copy(B).multiply(t.q0));
    for (const s of this.seg) { V.subVectors(this.p[s.b], this.p[s.a]).normalize(); set(s.bone, qw.setFromUnitVectors(s.d0, V).multiply(s.q0)); }
  }
}
