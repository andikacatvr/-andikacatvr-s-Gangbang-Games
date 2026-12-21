"""The Kimi model (build_kimi.py) is Jini's new look: copy it in as Jini V19 source files for rig_pipeline/build.py.
usage (repo root): python 02_pipelines/kimi_pipeline/to_jini.py
-> Characters_Female/11_Version_Jini/v19/JINI_PS2_V19_HD.glb (2048 atlas) and JINI_PS2_V19.glb (1024 atlas)"""
import os, json, struct, numpy as np, cv2
R = os.path.join(os.path.dirname(__file__), '..', '..') + '/'
SRC = R + 'Characters_Female/29_Version_Kimi/v1/KIMI_PS2_V1_HD.glb'; OUT = R + 'Characters_Female/11_Version_Jini/v19/JINI_PS2_V19'

def load(p):
    b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); o = 20 + n; m = struct.unpack('<I', b[o:o + 4])[0]
    return J, bytearray(b[o + 8:o + 8 + m])
def save(J, buf, p):
    js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); buf = bytes(buf) + b'\0' * (-len(buf) % 4)
    with open(p, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(buf), 0x004E4942) + buf)

J, B = load(SRC)
for k in ('nodes', 'meshes', 'materials'):
    for x in J[k]: x['name'] = x['name'].replace('Kimi', 'Jini')
J['asset']['generator'] = 'build_kimi.py + to_jini.py'
os.makedirs(os.path.dirname(OUT), exist_ok=True); save(J, B, OUT + '_HD.glb')
# low: same mesh, 1024 atlas (the image is the last bufferView)
iv = J['bufferViews'][J['images'][0]['bufferView']]; img = cv2.imdecode(np.frombuffer(bytes(B[iv['byteOffset']:iv['byteOffset'] + iv['byteLength']]), np.uint8), -1)
png = cv2.imencode('.png', cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_AREA))[1].tobytes()
B2 = B[:iv['byteOffset']] + png; iv['byteLength'] = len(png); J['buffers'][0]['byteLength'] = len(B2); save(J, B2, OUT + '.glb')
print(OUT, os.path.getsize(OUT + '_HD.glb') // 1024, 'KB HD', os.path.getsize(OUT + '.glb') // 1024, 'KB')
