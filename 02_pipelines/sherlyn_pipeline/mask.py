"""mask.py ref.png mask.png : silhouette of the character on a plain white background"""
import cv2, sys, numpy as np
im = cv2.imread(sys.argv[1]); m = (np.abs(im.astype(int) - im[0, 0].astype(int)).max(2) > 14).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(m); cv2.imwrite(sys.argv[2], (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8) * 255)
