"""prep_kirana.py sheet.png out_dir : cut the front and back views out of Kirana's turnaround sheet (grey backdrop ~(100,100,105))
and put each in the cast frame (1080 x 1920, crown y 44, soles y 1868, body centre on x 540). Also writes the face close-up (top right panel).
writes Kirana_fb.png + mask.png (front), Kirana_bk.png + mask_bk.png (back, as photographed), Kirana_face.png, Kirana_sd.png + mask_sd.png (side view, facing image right: depth tables are measured on it)"""
import sys, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]
sheet = cv2.imread(src)
def cut(x0, x1, name, mname, cx=None):
    im = sheet[:, x0:x1].copy(); im[:62, :max(0, 175 - x0)] = sheet[70:80, x0:x0 + 1].mean((0, 1))      # the 'PS3' logo
    bg = np.median(np.r_[im[:, :6].reshape(-1, 3), im[:, -6:].reshape(-1, 3)], 0).astype(np.float32)
    d = np.abs(cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.0) - bg).max(2)
    m = (d > 16).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); m = (lab == k).astype(np.uint8)
    ff = m.copy(); fl = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
    ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max()
    if cx is None:
        r = np.nonzero(m[int(top + .35 * (bot - top))])[0]; cx = (r.min() + r.max()) / 2                    # between the legs at the knee... use hips/thigh line
    else: cx = cx - x0
    S = (1868 - 44) / (bot - top); tx = 540 - cx * S; ty = 44 - top * S
    M = np.float32([[S, 0, tx], [0, S, ty]])
    fb = cv2.warpAffine(im, M, (1080, 1920), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(m.astype(np.float32), M, (1080, 1920), flags=cv2.INTER_LINEAR)
    cv2.imwrite(out + '/' + name, fb); cv2.imwrite(out + '/' + mname, ((a > .5) * 255).astype(np.uint8))
    print('%s scale %.4f top %d bot %d centre x %.1f' % (name, S, top, bot, x0 + cx))
    return S, tx, ty
cut(0, 400, 'Kirana_fb.png', 'mask.png', float(sys.argv[3]) if len(sys.argv) > 3 else None)
cut(590, 895, 'Kirana_bk.png', 'mask_bk.png', float(sys.argv[4]) if len(sys.argv) > 4 else None)
cut(398, 590, 'Kirana_sd.png', 'mask_sd.png', 488.0)                          # side view (faces image right), x 540 = the ear line
cv2.imwrite(out + '/Kirana_face.png', sheet[14:462, 896:1286])
