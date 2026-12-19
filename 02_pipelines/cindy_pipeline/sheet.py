"""sheet.py prefix out.png view,view,... : join rendered views side by side on grey"""
import cv2, sys, numpy as np
p, out, names = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
def load(n):
    i = cv2.imread(f'{p}_{n}.png', -1).astype(np.float32); a = i[..., 3:] / 255
    return (i[..., :3] * a + 88 * (1 - a)).astype(np.uint8)
cv2.imwrite(out, np.hstack([load(n) for n in names]))
