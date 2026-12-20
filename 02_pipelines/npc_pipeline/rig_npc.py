"""Rig the crowd NPCs with the cast skeleton and bake their crowd clips only (the fighters' build is not touched).
usage (from 02_pipelines/rig_pipeline): python ../npc_pipeline/rig_npc.py ../../22_NPC_Crowd/v1
  -> NPC_MALE_RIGGED_V1(.glb/_HD.glb), NPC_FEMALE_RIGGED_V1(...) with clips:
     cheer   both arms up, pumping, little hops            cheer2  one fist pumping, the other hand cupped at the mouth
     pocket  both hands in the kangaroo pocket, weight shifting, head following the fight
     pocket2 the same, slouched, nodding
     (NPC_ELLU = Ellu, no hoodie: placed on cheering spots only)
     shove   grabs a fighter that walked into the crowd, yanks, shoves her back to the ring (one shot)"""
import sys, os, numpy as np
sys.path.insert(0, os.getcwd())
sys.argv = [sys.argv[0], os.environ.get('TMP', '.') + '/_npc_unused'] + sys.argv[1:]
src = open('build.py', encoding='utf-8').read(); exec(src[:src.index('META = {}')])          # pchip / flat / bake / write without baking the cast
from moves import P, add, STAND, D0
OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
NPC = dict(NPC_MALE='22_NPC_Crowd/v1/NPC_MALE_PS2_V1', NPC_FEMALE='22_NPC_Crowd/v1/NPC_FEMALE_PS2_V1',
           NPC_ELLU='Characters_Female/28_Version_Ellu/v1/ELLU_PS2_V1', NPC_ROXXANE='Characters_Female/19_Version_Roxxane/v4/ROXXANE_PS2_V4',
           NPC_RUTH='Characters_Female/06_Version_Ruth/v8/RUTH_PS2_V8', NPC_LOUISA='Characters_Female/21_Version_Louisa/v1/LOUISA_PS2_V1')   # Roxxane: no longer a fighter, a spectator   # Ellu: punk girl in the front row, cheering (main.js gives her the 'c' spots only)
if os.environ.get('ONLY'): NPC = {k: v for k, v in NPC.items() if k in os.environ['ONLY'].split(',')}   # ONLY=NPC_ELLU: rig just that one

ST0 = P(STAND, hip=(0, .945, -.01))
UP = P(ST0, lh=(.20, .60, .06), rh=(-.20, .60, .06), le=(1, -.1, -.4), re=(-1, -.1, -.4), lt=0., rt=0., lg=1., rg=1., hd=(0, -12, 0))
UPd = P(UP, lh=(.25, .40, .10), rh=(-.25, .40, .10), le=(1, -.5, -.3), re=(-1, -.5, -.3))
FIST = P(ST0, lh=(.20, .58, .10), le=(1, -.2, -.3), lg=1., rh=(-.05, .30, .17), re=(-1, -.6, .2), rg=.2, rt=60., hd=(0, -8, 0))
POCK = P(ST0, lh=(.065, -.235, .105), rh=(-.065, -.235, .105), le=(1, -.4, -.7), re=(-1, -.4, -.7), lt=10., rt=10., lg=.8, rg=.8)
SLOU = add(POCK, hip=(0, -.01, -.01), sp=(0, 7, 0), hd=(0, 6, 0))
CLIPS = dict(
    cheer=dict(keys=[(0, P(UP, hip=(0, .93, -.01))), (.17, P(UPd, hip=(0, .975, -.01), lf=(.10, .03, .03), rf=(-.10, .03, -.03))), (.34, P(UP, hip=(0, .93, -.01))),
                     (.52, P(UPd, hip=(.02, .965, -.01), hd=(4, -12, 0), sp=(4, 0, 0))), (.70, P(UP, hip=(0, .93, -.01)))], loop=True),
    cheer2=dict(keys=[(0, FIST), (.22, add(FIST, lh=(.02, -.16, .04), hip=(0, -.012, 0))), (.44, FIST), (.66, add(FIST, lh=(.02, -.16, .04), hip=(0, -.012, 0), hd=(6, 0, 0))), (.88, FIST)], loop=True),
    pocket=dict(keys=[(0, POCK), (1.1, add(POCK, hip=(.025, -.006, 0), hr=(4, 0, 2), hd=(12, 2, 0))), (2.2, add(POCK, hip=(-.02, 0, 0), hr=(-4, 0, -1), hd=(-10, 0, 0))), (3.3, POCK)], loop=True),
    pocket2=dict(keys=[(0, SLOU), (.7, add(SLOU, hd=(0, 8, 0))), (1.0, SLOU), (1.7, add(SLOU, hd=(0, 8, 0), hip=(.015, 0, 0))), (2.0, SLOU), (3.0, add(SLOU, hd=(14, 0, 0))), (4.0, SLOU)], loop=True),
    # crowd pushes a fighter back into the ring: reach out and grab (.20), yank in (.40), both palms shove (.55), settle
    shove=dict(keys=[(0, ST0), (.20, P(ST0, hip=(0, .935, .05), sp=(0, 16, 0), lh=(.15, .02, .44), rh=(-.15, .02, .44), le=(1, -.6, -.2), re=(-1, -.6, -.2), lg=.75, rg=.75, hd=(0, 8, 0))),
                     (.40, P(ST0, hip=(0, .94, -.07), sp=(0, -6, 0), lh=(.16, .06, .20), rh=(-.16, .06, .20), le=(1, -.8, -.5), re=(-1, -.8, -.5), lg=1., rg=1., hd=(0, -4, 0), lf=(.10, 0, -.10))),
                     (.55, P(ST0, hip=(0, .925, .13), sp=(0, 20, 0), hr=(0, 6, 0), lh=(.14, .10, .52), rh=(-.14, .10, .52), le=(1, -.4, 0), re=(-1, -.4, 0), lg=0., rg=0., hd=(0, 4, 0), rf=(-.10, 0, .22))),
                     (.75, P(ST0, hip=(0, .935, .08), sp=(0, 10, 0), lh=(.15, .02, .40), rh=(-.15, .02, .40), lg=.3, rg=.3, rf=(-.10, 0, .16))), (1.1, ST0)]))

for who, srcp in NPC.items():
    ch = rig.Char(R + srcp + '_HD.glb', who); B = {n: bake(ch, c) for n, c in CLIPS.items()}
    bad = [n for n, b in B.items() if not np.isfinite(b[1]).all()]
    fn = f'{OUT}/{who}_RIGGED_V1'; write(ch, R + srcp + '_HD.glb', B, fn + '_HD.glb'); write(rig.Char(R + srcp + '.glb', who), R + srcp + '.glb', B, fn + '.glb')
    print(who, list(B), 'NaN:', bad, os.path.getsize(fn + '.glb') // 1024, 'KB')
