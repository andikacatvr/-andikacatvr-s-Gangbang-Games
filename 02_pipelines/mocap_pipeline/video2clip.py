"""Video -> fight clip.  One person on a fixed camera -> MediaPipe 3D pose -> the pose keys of rig_pipeline/moves.py.

usage:
  python video2clip.py VIDEO NAME [--start s] [--end s] [--mirror] [--loop] [--fov deg] [--grip 0..1] [--who Kristin,Jini] [--preview]

  NAME     clip name. If it is a clip that already exists (light1, heavy, gSuplex ...), the recording replaces its motion
           and keeps its hit frames / cancel time, unless --hits is given.  A new name adds a new clip.
  --hits   "t:dmg:react:fx,..." contact frames in seconds from the clip start, e.g. "0.32:8:head:punch"
  --mirror swap left and right (record a right-hander, use it for a southpaw, or fix a flipped recording)
  --face   auto (default): toward the strongest punch or kick, else the hips.  pelvis: the way the hips face at the start.  A number: that, turned by so many degrees
  --who    only these fighters get the clip (default: everyone)

The clip lands in clips/NAME.json; rig_pipeline/build.py picks it up on the next bake:
  cd ../rig_pipeline && ONLY=Kristin python build.py ../../09_Rigged_Characters

Recording tips (README.md): whole body in frame, camera on a tripod at hip height, 3-4 m away, 30 or 60 fps, plain light.
Lengths are stored in units of the performer's own hip height / arm length and rescaled per fighter at bake time,
so a short performer drives a tall fighter without the feet floating or the fists falling short.
"""
import sys, os, json, argparse, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); MODEL = os.path.join(HERE, 'models', 'pose_landmarker_heavy.task'); FPS = 30
NOSE, LEYE, REYE, LEAR, REAR = 0, 2, 5, 7, 8
LSH, RSH, LEL, REL, LWR, RWR = 11, 12, 13, 14, 15, 16
LHIP, RHIP, LKN, RKN, LAN, RAN, LHE, RHE, LTO, RTO = 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
SWAP = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31]

# ------------------------------------------------------------------ 1. video -> landmarks
def track(path, t0=0., t1=None, preview=None):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30; W, H = int(cap.get(3)), int(cap.get(4))
    opt = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.VIDEO, num_poses=1,
                                       min_pose_detection_confidence=.5, min_pose_presence_confidence=.5, min_tracking_confidence=.5)
    det = vision.PoseLandmarker.create_from_options(opt); T, Wl, Il, Vis = [], [], [], []; i = 0; out = None
    while True:
        ok, im = cap.read()
        if not ok: break
        t = i / fps; i += 1
        if t < t0: continue
        if t1 is not None and t > t1: break
        r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), int(round(t * 1000)))
        T.append(t - t0)
        if r.pose_world_landmarks:
            w, n = r.pose_world_landmarks[0], r.pose_landmarks[0]
            Wl.append([(p.x, -p.y, -p.z) for p in w]); Il.append([(p.x * W, p.y * H) for p in n]); Vis.append([p.visibility for p in n])   # world: x right, y up, z toward the camera
        else: Wl.append(None); Il.append(None); Vis.append(None)
        if preview:
            if out is None: out = cv2.VideoWriter(preview, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
            if Il[-1]:
                P = np.array(Il[-1]).astype(int)
                for a, b in ((LSH, RSH), (LSH, LEL), (LEL, LWR), (RSH, REL), (REL, RWR), (LSH, LHIP), (RSH, RHIP), (LHIP, RHIP), (LHIP, LKN), (LKN, LAN), (RHIP, RKN), (RKN, RAN), (LAN, LHE), (LHE, LTO), (RAN, RHE), (RHE, RTO), (LEAR, LEYE), (REAR, REYE)):
                    cv2.line(im, tuple(P[a]), tuple(P[b]), (60, 230, 255) if a % 2 else (255, 140, 60), 3)
            cv2.putText(im, f'{t - t0:.2f}s', (12, 34), 0, 1, (255, 255, 255), 2); out.write(im)
    if out: out.release()
    got = [k for k, w in enumerate(Wl) if w is not None]
    if len(got) < 5: sys.exit('no person found in the video: whole body in frame, good light?')
    T = np.array(T); A, I = np.zeros((len(T), 33, 3)), np.zeros((len(T), 33, 2))
    for k in range(len(T)):                                                       # frames with no detection: filled from their neighbours
        if Wl[k] is None:
            j = min(got, key=lambda g: abs(g - k)); A[k], I[k] = Wl[j], Il[j]
        else: A[k], I[k] = Wl[k], Il[k]
    print(f'  tracked {len(got)}/{len(T)} frames, {fps:.1f} fps, {W}x{H}')
    return T, A, I, (W, H), len(got) / len(T)

# ------------------------------------------------------------------ 2. landmarks -> pose keys
def nz(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
def gauss(X, s):                                                                  # smooth along time, edges held
    if s <= 0: return X
    r = int(3 * s) + 1; k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum(); P = np.concatenate([np.repeat(X[:1], r, 0), X, np.repeat(X[-1:], r, 0)])
    return np.stack([np.apply_along_axis(lambda c: np.convolve(c, k, 'valid'), 0, P[:, j]) for j in range(X.shape[1])], 1) if X.ndim == 3 else np.apply_along_axis(lambda c: np.convolve(c, k, 'valid'), 0, P)
def basis(x, up):                                                                 # columns: x = the body's left, y = up, z = forward  (x cross y = z)
    x = nz(x); z = nz(np.cross(x, up)); y = np.cross(z, x); return np.stack([x, y, z], -1)
def euler(R):                                                                     # rig.E(yaw, pitch, roll) = Ry Rx Rz  ->  degrees
    p = np.arcsin(np.clip(-R[..., 1, 2], -1, 1)); return np.degrees(np.stack([np.arctan2(R[..., 0, 2], R[..., 2, 2]), p, np.arctan2(R[..., 1, 0], R[..., 1, 1])], -1))
def half(R):                                                                      # the rotation that, done twice, gives R
    out = []
    for M in R:
        a = np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1)); v = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
        if a < 1e-6 or np.linalg.norm(v) < 1e-9: out.append(np.eye(3)); continue
        v = v / np.linalg.norm(v); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); h = a / 2; out.append(np.eye(3) + np.sin(h) * K + (1 - np.cos(h)) * K @ K)
    return np.array(out)
def resample(T, X, fps=FPS):
    t = np.arange(0, T[-1] + 1e-9, 1 / fps); return t, np.stack([np.interp(t, T, X[:, j]) for j in range(X.shape[1])], 1) if X.ndim == 2 else np.stack([np.stack([np.interp(t, T, X[:, j, k]) for k in range(X.shape[2])], 1) for j in range(X.shape[1])], 1)

LIMBS = dict(lpunch=(LWR, LSH), rpunch=(RWR, RSH), lkick=(LAN, LHIP), rkick=(RAN, RHIP))
def strikes(A, arm, H0, fps=FPS):
    """contact frames: a fist or a foot whipping out (fast, relative to the hips) and braking hard while reaching out.
    The contact is where its speed has fallen to half the peak: the impact.  Works for jabs and hooks alike -> [(frame, limb, direction, power)]"""
    hip = (A[:, LHIP] + A[:, RHIP]) / 2; out = []; n = len(A); low = A[:, [LAN, RAN, LHE, RHE, LTO, RTO], 1].min(1)
    for limb, (e, r) in LIMBS.items():
        kick = 'kick' in limb; rel = A[:, e] - hip; sp = np.r_[0, np.linalg.norm(np.diff(rel, axis=0), axis=1) * fps] / H0
        if kick: reach = np.hypot(rel[:, 0], rel[:, 2]) / H0; ok = (reach > .42) & ((A[:, e, 1] - low) > .2 * H0); pk = 3.2
        else: reach = np.linalg.norm(A[:, e] - A[:, r], axis=1) / arm; ok = reach > .62; pk = 3.4
        k = 1
        while k < n - 1:
            if sp[k] >= pk and sp[k] >= sp[k - 1] and sp[k] >= sp[k + 1]:
                j = k
                while j < min(n - 1, k + int(.14 * fps)) and sp[j] > .5 * sp[k]: j += 1
                if ok[j]: d = rel[j].copy(); d[1] = 0; out.append((j, limb, d / (np.linalg.norm(d) + 1e-9), float(sp[k] * reach[j])))
                k = j + 1
            else: k += 1
    out.sort(); keep = []
    for x in out:                                                                 # one contact per blow: the strongest within 0.15 s
        if keep and x[0] - keep[-1][0] < .15 * fps:
            if x[3] > keep[-1][3]: keep[-1] = x
        else: keep.append(x)
    return keep
def footlock(A, H0, floor, fps=FPS):
    """a foot on the floor that barely moves is pinned where it stands (world space), blended in and out over a few frames: no skating"""
    for an, he, to in ((LAN, LHE, LTO), (RAN, RHE, RTO)):
        low = A[:, [an, he, to], 1].min(1) - floor; sp = np.r_[0, np.linalg.norm(np.diff(A[:, an][:, [0, 2]], axis=0), axis=1) * fps]
        pl = (low < .05 * H0) & (sp < .35 * H0); k = 0; n = len(A); W = np.zeros(n); tgt = np.zeros((n, 2))
        while k < n:
            if not pl[k]: k += 1; continue
            j = k
            while j < n and pl[j]: j += 1
            if j - k >= 3:
                p = A[k:j, an][:, [0, 2]].mean(0); r = min(3, (j - k) // 2)
                for q in range(k, j): tgt[q] = p; W[q] = min(1, (q - k + 1) / (r + 1), (j - q) / (r + 1))
            k = j
        W = W * W * (3 - 2 * W); d = (tgt - A[:, an][:, [0, 2]]) * W[:, None]
        for m in (an, he, to): A[:, m, 0] += d[:, 0]; A[:, m, 2] += d[:, 1]
    return A

def convert(T, A, I=None, size=None, mirror=False, fov=65., face='auto', grip=1., smooth=1.2, absolute=False):
    """A: 33 landmarks per frame, y up.  Video: hip-centred, the travel comes from the picture (I, size).
    absolute=True (mocap files): A is in world space, the floor is y = its lowest foot, the travel is exact."""
    src = 1 / max(np.median(np.diff(T)), 1e-6)
    if src > 1.4 * FPS: A = gauss(A, .5 * src / FPS)                               # anti-alias before dropping to 30 fps
    t, A = resample(T, A); n = len(t)
    if I is not None: _, I = resample(T, I)
    if mirror:
        A = A[:, SWAP] * np.array([-1, 1, 1])
        if I is not None: I = I[:, SWAP]                                         # (image x stays: only used for the hip path, mirrored below)
    A = gauss(A, smooth)
    if I is not None: I = gauss(I, smooth)
    up = np.array([0, 1., 0]); seg = lambda a, b: np.linalg.norm(A[:, a] - A[:, b], axis=-1); FEET = [LAN, RAN, LHE, RHE, LTO, RTO]
    arm = np.median(np.r_[seg(LSH, LEL) + seg(LEL, LWR), seg(RSH, REL) + seg(REL, RWR)])
    if absolute:
        floor = np.percentile(A[:, FEET, 1].min(1), 3); hip = (A[:, LHIP] + A[:, RHIP]) / 2; H0 = np.percentile(hip[:, 1] - floor, 90); A = footlock(A, H0, floor)
    hip = (A[:, LHIP] + A[:, RHIP]) / 2; sh = (A[:, LSH] + A[:, RSH]) / 2
    low = hip[:, 1] - (floor if absolute else A[:, FEET, 1].min(1))               # hip above the floor (video: above the lowest foot)
    if not absolute: H0 = np.percentile(low, 90)
    # ---- the root frame. auto: toward the strongest strike in the clip (a boxer stands side-on: his hips do not point at the target)
    hits = strikes(A, arm, H0); f0 = nz(np.cross(A[:min(n, 8), LHIP] - A[:min(n, 8), RHIP], up).mean(0) * [1, 0, 1]); how = 'hips'
    if face == 'auto' and hits: f0 = max(hits, key=lambda h: h[3])[2]; how = 'strike'
    elif face not in ('auto', 'pelvis'):
        a = np.radians(float(face)); f0 = np.array([f0[0] * np.cos(a) + f0[2] * np.sin(a), 0, -f0[0] * np.sin(a) + f0[2] * np.cos(a)]); how = f'hips {float(face):+.0f}'
    Rr = np.stack([np.cross(up, f0), up, f0], -1); L = lambda v: v @ Rr               # world -> root space (rows)
    if absolute: hy = low; path = L(hip - hip[0]) * [1, 0, 1]
    else:
        # ---- hip path from the picture: a pinhole camera, distance from how many pixels a metre of body is
        W, Hh = size; fpx = .5 * max(W, Hh) / np.tan(np.radians(fov) / 2); cx, cy = W / 2, Hh / 2
        pairs = [(LSH, LHIP), (RSH, RHIP), (LHIP, LKN), (RHIP, RKN), (LKN, LAN), (RKN, RAN)]
        ppm = np.max([np.linalg.norm(I[:, a] - I[:, b], axis=-1) / (seg(a, b) + 1e-6) for a, b in pairs], 0); ppm = gauss(ppm[:, None], 6)[:, 0]
        D = fpx / ppm; ih = (I[:, LHIP] + I[:, RHIP]) / 2; cam = np.stack([(ih[:, 0] - cx) / fpx * D * (-1 if mirror else 1), np.zeros(n), -D], -1)   # camera x right, z toward the camera
        lowpx = I[:, FEET, 1].max(1); fl = np.array([np.percentile(lowpx[max(0, k - 22):k + 23], 85) for k in range(n)])
        air = np.clip((fl - lowpx) / ppm - .05, 0, None); air = gauss(air[:, None], 1.5)[:, 0]   # both feet off the ground: a jump
        hy = low + air; path = L(cam - cam[0]) * [1, 0, 1]
    root = gauss(path, 7) if not absolute else gauss(path, 4); hipoff = path - root   # slow travel -> root motion, the quick sway stays in the hips
    # ---- body frames
    Rh = basis(A[:, LHIP] - A[:, RHIP], nz(nz(sh - hip) + up)); Rc = basis(A[:, LSH] - A[:, RSH], nz(sh - hip))
    eye = (A[:, LEYE] + A[:, REYE]) / 2; ear = (A[:, LEAR] + A[:, REAR]) / 2; ex = nz(A[:, LEAR] - A[:, REAR]); fz = nz(eye - ear); fz = nz(fz - ex * (fz * ex).sum(-1, keepdims=True)); Rhd = np.stack([ex, np.cross(fz, ex), fz], -1)
    RrT = Rr.T; Rh_r = RrT @ Rh; Rc_r = RrT @ Rc
    hr = euler(Rh_r); hr[:, 0] = np.degrees(np.unwrap(np.radians(hr[:, 0])))
    sp = euler(half(np.swapaxes(Rh_r, 1, 2) @ Rc_r)) * 2
    hd = euler(np.swapaxes(Rc, 1, 2) @ Rhd)
    keys = []
    def foot(an, he, to):
        p = L(A[:, an] - hip); h = A[:, an, 1] - (hip[:, 1] - hy); d = L(A[:, to] - A[:, he]); yaw = np.degrees(np.arctan2(d[:, 0], d[:, 2])); pit = np.degrees(np.arctan2(-d[:, 1], np.hypot(d[:, 0], d[:, 2])))
        a0 = np.percentile(h, 10); y = np.clip(h - a0, 0, None); flat = y < .02 * H0; pit = pit - (np.median(pit[flat]) if flat.any() else 0)
        return p, y, np.degrees(np.unwrap(np.radians(yaw))), np.where(flat, np.clip(pit, -10, 10) * .3, pit)
    F = {s: foot(*k) for s, k in (('l', (LAN, LHE, LTO)), ('r', (RAN, RHE, RTO)))}
    def kneepole(hp, kn, an):
        d = nz(A[:, an] - A[:, hp]); v = A[:, kn] - A[:, hp]; return nz(L(v - d * (v * d).sum(-1, keepdims=True)))
    def armkeys(s, e, w, sg):
        v = (np.swapaxes(Rc, 1, 2) @ (A[:, w] - A[:, s])[..., None])[..., 0] / arm; d = nz(A[:, w] - A[:, s]); q = A[:, e] - A[:, s]; pole = q - d * (q * d).sum(-1, keepdims=True)
        pc = (np.swapaxes(Rc, 1, 2) @ pole[..., None])[..., 0]; k = np.clip(np.linalg.norm(pole, axis=1) / (.12 * arm), 0, 1)[:, None]   # a straight arm has no elbow direction: lean on the natural one
        return v, nz(gauss(nz(pc) * k + nz(np.array([.8 * sg, -1, -.2])) * (1 - k), 1.))
    lv, lp = armkeys(LSH, LEL, LWR, 1); rv, rp = armkeys(RSH, REL, RWR, -1); lkp, rkp = kneepole(LHIP, LKN, LAN), kneepole(RHIP, RKN, RAN)
    R3 = lambda v: [round(float(x), 4) for x in v]
    for k in range(n):
        hp = np.r_[hipoff[k, 0], hy[k], hipoff[k, 2]] / H0
        pose = dict(hip=['l'] + R3(hp), hr=R3(hr[k]), sp=R3(sp[k]), hd=R3(hd[k]), lk=0., lh=['s'] + R3(lv[k]), rh=['s'] + R3(rv[k]), le=R3(lp[k]), re=R3(rp[k]),
                    lt=20., rt=20., lw=0., rw=0., lg=grip, rg=grip,
                    lf=['l'] + R3((F['l'][0][k] + hipoff[k]) / H0 * [1, 0, 1] + [0, F['l'][1][k] / H0, 0]), rf=['l'] + R3((F['r'][0][k] + hipoff[k]) / H0 * [1, 0, 1] + [0, F['r'][1][k] / H0, 0]),
                    lfr=R3([F['l'][2][k], F['l'][3][k]]), rfr=R3([F['r'][2][k], F['r'][3][k]]), lk_=R3(lkp[k] * .6), rk_=R3(rkp[k] * .6))
        keys.append([round(float(t[k]), 4), pose])
    rt = [[round(float(t[k]), 4)] + R3([root[k, 0] / H0, root[k, 2] / H0, 0.]) for k in sorted(set(range(0, n, 3)) | {n - 1})]   # every 3rd frame and the last, never twice
    contacts = [dict(t=round(float(t[k]), 3), limb=l) for k, l, d, s in hits]
    print(f'  {n} keys over {t[-1]:.2f}s; hip height {H0:.2f}, arm {arm:.2f}; travel {np.linalg.norm(root[-1]):.2f}; facing from {how}; contacts: ' + (', '.join(f"{c['limb']} {c['t']:.2f}s" for c in contacts) or 'none'))
    return keys, rt, contacts

def make_loop(keys, blend=.25):                                                   # ease the last frames back into the first
    n = len(keys); m = max(1, int(blend * FPS)); a = keys[0][1]
    def mixv(x, y, w):
        if isinstance(x, list) and x and isinstance(x[0], str): return [x[0]] + [round((1 - w) * p + w * q, 4) for p, q in zip(x[1:], y[1:])]
        if isinstance(x, list): return [round((1 - w) * p + w * q, 4) for p, q in zip(x, y)]
        return (1 - w) * x + w * y
    for j in range(m):
        k = n - m + j; w = (j + 1) / m; w = w * w * (3 - 2 * w); keys[k][1] = {q: mixv(keys[k][1][q], a[q], w) for q in a}
    return keys

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('name'); ap.add_argument('--start', type=float, default=0.); ap.add_argument('--end', type=float)
    ap.add_argument('--mirror', action='store_true'); ap.add_argument('--loop', action='store_true'); ap.add_argument('--fov', type=float, default=65.); ap.add_argument('--face', default='auto')
    ap.add_argument('--grip', type=float, default=1.); ap.add_argument('--smooth', type=float, default=1.2); ap.add_argument('--hits'); ap.add_argument('--who'); ap.add_argument('--preview', action='store_true'); ap.add_argument('--out', default=os.path.join(HERE, 'clips'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    print(f'{a.name}: tracking {a.video}')
    T, A, I, size, cover = track(a.video, a.start, a.end, os.path.join(a.out, a.name + '_preview.mp4') if a.preview else None)
    if cover < .8: print(f'  WARNING: the body was only found in {cover:.0%} of the frames, expect glitches')
    keys, root, contacts = convert(T, A, I, size, a.mirror, a.fov, a.face, a.grip, a.smooth)
    if a.loop: keys = make_loop(keys)
    clip = dict(mocap=True, src=os.path.basename(a.video), keys=keys, root=root, loop=bool(a.loop), contacts=contacts)
    if a.hits: clip['hits'] = [dict(t=float(h[0]), dmg=float(h[1]), range=.95, react=h[2] if len(h) > 2 else 'head', fx=h[3] if len(h) > 3 else 'punch', push=.15) for h in (s.split(':') for s in a.hits.split(','))]
    if a.who: clip['who'] = a.who.split(',')
    p = os.path.join(a.out, a.name + '.json'); json.dump(clip, open(p, 'w'), separators=(',', ':')); print('  ->', p)
if __name__ == '__main__': main()
