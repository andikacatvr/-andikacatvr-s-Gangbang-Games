import cv2, numpy as np, sys
src = sys.argv[1]; out = sys.argv[2]
img = cv2.imread(src)  # BGR
h, w = img.shape[:2]
# background model: blur of border-ish -> estimate with large median of image corners rows
bg = np.median(np.concatenate([img[:20].reshape(-1,3), img[-20:].reshape(-1,3), img[:, :20].reshape(-1,3), img[:, -20:].reshape(-1,3)]), axis=0)
f = img.astype(np.float32)
diff = np.abs(f - bg).max(axis=2)
gray = f.mean(axis=2)
sat = f.max(axis=2) - f.min(axis=2)
m = ((diff > 14) | (sat > 12)).astype(np.uint8) * 255
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
# keep largest component
n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
m = np.where(lab == big, 255, 0).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21,21)))
# fill holes
inv = 255 - m
n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv)
for i in range(1, n2):
    x,y,ww,hh,a = st2[i]
    if x > 0 and y > 0 and x+ww < w and y+hh < h:
        m[lab2 == i] = 255
# trim thin single-pixel fingertip spikes on both hands (they become "drips" in 3D)
for xs0, xs1 in ((120, 270), (755, 905)):
    roi = m[690:830, xs0:xs1]
    roi[:] = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
# patch the notch on the outer edge of the right-hand jeans leg
roi = m[950:1350, 640:820]
roi[:] = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61,61)))
cv2.imwrite(out, m)
ys, xs = np.nonzero(m)
print("bg", bg, "bbox x", xs.min(), xs.max(), "y", ys.min(), ys.max())
