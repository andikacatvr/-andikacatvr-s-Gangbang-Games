"""SmackDown-style wrestling: grapples out of the lock-up, ground attacks, pin and pick-up.
Same conventions as moves.py: attacker faces +z, the victim stands 0.72 m in front, victim clips live in the victim's own space
(z toward the attacker). Bodies that leave their feet are posed with lay(): pitch + = falling forward, so a flip goes 0 -> 180 -> 272
(272 is the same rotation as LIE's -88: on the back, head pointing back at where the throw came from)."""
import numpy as np
from moves import P, add, W, LIE, grips, strikes, react_pose, vic, hit, hang, mixw
from rig import E

def lay(hip, pitch, yaw=0., roll=0., spread=.11, ext=.78, base=LIE, **k):
    """a body in the air (or on the floor) at any angle: legs straight along the body, hands in chest space"""
    R = E(yaw, pitch, roll); h = np.array(hip, float); ft = {}
    for s, sg in (('l', 1), ('r', -1)):
        a = h + R @ np.array([sg * spread, -ext, 0.]); ft[s + 'f'] = (float(a[0]), float(a[1] - .092), float(a[2])); ft[s + 'fr'] = (sg * 8., float(pitch) + 20.)
    d = dict(hip=tuple(h), hr=(yaw, pitch, roll), lk=0., **ft); d.update(k); return P(base, **d)
DANGLE = dict(lh=(.26, .22, .06), rh=(-.26, .24, .06), le=(1, -.2, .3), re=(-1, -.2, .3), lg=.4, rg=.4, sp=(0, 6, 0), hd=(0, -10, 0))     # arms hanging toward the floor while upside down
def far(t, d, fx='punch', **k): return hit(t, d, 9, 'x', fx, 0, **k)
def sit_up(st):
    sit = P(LIE, hip=(0, .13, -.02), hr=(-14, -34, 0), sp=(0, 46, 0), hd=(0, 20, 0), lh=(.10, -.10, .26), rh=W(-.34, .10, -.22), re=(-.6, .3, -1), rg=0., rw=-60., lf=(.12, 0, .42), rf=(-.12, 0, .34), lfr=(8, -10), rfr=(-10, 0))
    cr = P(st, hip=(0, .42, -.02), hr=(-10, 34, 0), sp=(0, 26, 0), hd=(0, 10, 0), lh=(.16, -.16, .22), rh=W(-.28, .14, .10), re=(-1, 0, -.4), rg=0., lf=(.12, 0, .20), rf=(-.13, 0, -.12), rfr=(-14, 38))
    return sit, cr
def up_from_back(st, t):
    """attacker lying on the back at t: sit up, crouch, stand"""
    sit, cr = sit_up(st); return [(t, LIE), (t + .26, sit), (t + .50, cr), (t + .72, add(st, hip=(0, -.10, 0), hr=(0, 10, 0))), (t + .90, st)]
def land(t, pitch=272., dz=0., yaw=0.):
    """the moment the back hits the floor, a bounce and the settle (keys only; root travel is the caller's)"""
    L = P(LIE, hr=(0, pitch, 0)); imp = P(L, lf=(.14, .30, .76), rf=(-.12, .24, .70), hd=(0, -10, 0), lh=(.36, .02, -.02), rh=(-.38, .10, -.02))
    return [(t, imp), (t + .09, P(L, hip=(0, .17, 0), lf=(.14, .10, .80), rf=(-.12, .08, .74))), (t + .17, add(L, hip=(0, -.006, 0), sp=(0, -2, 0))), (t + .32, L), (t + .50, L)]

def attacks(who, st):
    S = strikes(st); g0, _ = grips(st); C = {}; Z = (0, 0, 0, 0)
    # ---------------- weak: body slam (scoop, carry across the arms, drop)
    lift = P(st, hip=(0, .92, .02), hr=(0, -6, 0), sp=(0, -8, 0), lh=(.17, -.14, .24), rh=(-.17, -.14, .24), le=(1, -.8, -.3), re=(-1, -.8, -.3), lt=-60., rt=-60., lg=.2, rg=.2, lf=(.17, 0, .10), rf=(-.17, 0, -.08), rfr=(-14, 0), lfr=(12, 0))
    scoop = P(st, hip=(0, .62, .10), hr=(0, 28, 0), sp=(0, 26, 0), lh=(.17, -.16, .28), rh=(-.17, -.20, .28), lt=-60., rt=-60., lg=.2, rg=.2, le=(1, -.4, 0), re=(-1, -.4, 0), lf=(.17, 0, .16), rf=(-.17, 0, -.10))
    slam = P(st, hip=(0, .52, .12), hr=(0, 40, 0), sp=(0, 38, 0), hd=(0, 30, 0), lh=(.17, -.28, .26), rh=(-.17, -.30, .26), lg=.2, rg=.2, le=(1, 0, 0), re=(-1, 0, 0), lf=(.18, 0, .20), rf=(-.18, 0, -.14), rfr=(-10, 34))
    C['gSlam'] = dict(keys=[(0, g0), (.28, scoop), (.64, lift), (.86, add(lift, hip=(0, .01, -.02), hr=(0, -3, 0))), (1.06, slam), (1.24, slam), (1.65, st)], hits=[far(1.05, 10, 'slam', end=True)])
    # ---------------- weak: two knees to the gut, then shove him over
    knee = P(g0, hip=(.04, .90, .10), hr=(12, -6, 0), sp=(0, 10, 0), rf=(-.03, .50, .26), rfr=(0, 45), rk_=(0, .6, 1), lf=(.09, 0, .10), lfr=(16, 6)); pre = P(g0, rf=(-.13, .03, -.26), hip=(0, .84, .04))
    psh = P(g0, hip=(0, .84, .16), hr=(-30, 18, 0), sp=(-14, 12, 0), lh=(.12, .0, .37), rh=(-.10, .0, .37), lg=0., rg=0., lf=(.13, 0, .30), rfr=(-10, 44))
    C['gKnee'] = dict(keys=[(0, g0), (.18, pre), (.33, knee), (.48, g0), (.60, pre), (.70, knee), (.86, g0), (1.00, P(g0, hip=(0, .80, -.04), hr=(46, 4, 0), sp=(10, 6, 0))), (1.12, psh), (1.50, st)], hits=[far(.33, 3, 'kick'), far(.70, 3, 'kick'), far(1.11, 4, 'heavy', end=True)])
    # ---------------- suplex: front facelock, up and over, both go down (weak = snap, strong = held up first)
    fl = P(g0, hip=(0, .86, .02), hr=(0, 18, 0), sp=(0, 10, 0), hd=(0, 4, 0), lh=W(.03, 1.17, .30), rh=W(-.08, .98, .62), le=(1, .3, .2), re=(-1, -.3, 0), lt=40., lg=.8, rg=.9)
    dip = P(fl, hip=(0, .76, .02), hr=(0, 24, 0))
    top = P(st, hip=(0, .95, -.02), hr=(0, -8, 0), sp=(0, -12, 0), hd=(0, -14, 0), lk=0., lh=W(.06, 1.52, .26), rh=W(-.08, 1.62, .30), le=(1, -.3, .4), re=(-1, -.3, .4), lt=-20., rt=-20., lg=.8, rg=.8, lf=(.13, 0, .04), rf=(-.13, 0, -.06), lfr=(10, 0), rfr=(-10, 0))
    back = lay((0, .62, -.02), -42, base=top, lh=W(.06, 1.30, -.20), rh=W(-.08, 1.34, -.16))
    def suplex(hold):
        t0, t1, t2 = .26, .46, .78; t3 = t2 + hold; t4 = t3 + .22; t5 = t3 + .42
        return dict(keys=[(0, g0), (t0, fl), (t1, dip), (t2, top), (t3, add(top, hip=(0, .01, 0), hr=(0, -3, 0))), (t4, back), (t5, P(LIE, lh=(.34, .10, .10), rh=(-.34, .10, .10)))] + up_from_back(st, t5 + .42)[0:],
                    root=[Z, (t3, 0, 0, 0), (t5, 0, -.25, 0), (t5 + .4, 0, -.25, 0)])
    C["gSnap"] = suplex(.02); C["gSnap"]["hits"] = [far(.78 + .02 + .42, 11, 'slam', end=True)]
    C['gSuplex'] = suplex(.75); C['gSuplex']['hits'] = [far(.78 + .75 + .42, 18, 'slam', end=True)]; C['gSuplex']['slow'] = (.78 + .75 + .25, .78 + .75 + .45)
    # ---------------- strong: back body drop (duck under, stand up through him, he flips over the back)
    duck = P(st, hip=(0, .60, .06), hr=(0, 46, 0), sp=(0, 24, 0), hd=(0, -20, 0), lh=W(.16, .86, .54), rh=W(-.16, .84, .54), le=(1, -.5, .2), re=(-1, -.5, .2), lg=.8, rg=.8, lf=(.16, 0, .20), rf=(-.16, 0, -.18), rfr=(-14, 30))
    rise = P(st, hip=(0, .96, -.02), hr=(0, -14, 0), sp=(0, -16, 0), hd=(0, -26, 0), lk=0., lh=W(.16, 1.62, .10), rh=W(-.16, 1.62, .10), le=(1, -.2, .3), re=(-1, -.2, .3), lg=.2, rg=.2, lf=(.14, .02, .06), rf=(-.14, .02, -.06), lfr=(10, 20), rfr=(-10, 20))
    C['gBack'] = dict(keys=[(0, g0), (.22, P(g0, hip=(0, .80, .04), hr=(0, 20, 0))), (.40, duck), (.52, add(duck, hip=(0, -.02, .02))), (.72, rise), (.90, add(rise, lh=(0, .1, -.1), rh=(0, .1, -.1))), (1.06, add(rise, hip=(0, -.04, 0))), (1.50, st)],
                      hits=[far(.42, 4, 'heavy'), far(1.00, 13, 'slam', end=True)], root=[Z, (.40, 0, .10, 0)])
    # ---------------- strong: spinebuster (lift by the waist, turn with him, drive him into the floor)
    gr = P(st, hip=(0, .74, .08), hr=(0, 22, 0), sp=(0, 14, 0), hd=(0, 10, 0), lh=W(.15, .98, .50), rh=W(-.15, .98, .50), le=(1, -.4, 0), re=(-1, -.4, 0), lg=.9, rg=.9, lf=(.15, 0, .18), rf=(-.15, 0, -.16), rfr=(-14, 30))
    up = P(st, hip=(0, .93, .0), hr=(0, -10, 0), sp=(0, -10, 0), hd=(0, -6, 0), lh=W(.15, 1.20, .42), rh=W(-.15, 1.20, .42), le=(1, -.5, 0), re=(-1, -.5, 0), lg=.9, rg=.9, lf=(.15, 0, .06), rf=(-.15, 0, -.06), lfr=(10, 0), rfr=(-10, 0))
    kn = P(st, hip=(0, .48, .14), hr=(0, 56, 0), sp=(0, 30, 0), hd=(0, 26, 0), lh=W(.15, .30, .66), rh=W(-.15, .30, .66), le=(1, 0, 0), re=(-1, 0, 0), lg=.6, rg=.6, lf=(.18, 0, .34), rf=(-.16, .04, -.42), lfr=(12, 0), rfr=(-10, 70))
    C['gSpine'] = dict(keys=[(0, g0), (.24, gr), (.50, up), (.68, add(up, hip=(0, .01, 0))), (.90, add(up, hip=(0, -.02, .02), hr=(0, 6, 0))), (1.06, kn), (1.20, add(kn, hip=(0, -.02, 0))), (1.55, kn), (1.80, add(st, hip=(0, -.12, 0), hr=(0, 16, 0))), (2.05, st)],
                       hits=[far(1.05, 16, 'slam', end=True)], root=[Z, (.50, 0, 0, 0), (.95, 0, 0, 180), (2.05, 0, 0, 180)], lock=(0, 1.0))
    # ---------------- weak: neckbreaker (hook the head, sit down hard, his neck hits first)
    hk = P(g0, hip=(.03, .86, .06), hr=(-30, 8, 0), sp=(-10, 6, 0), rh=W(-.02, 1.44, .58), re=(-1, .4, .2), lh=W(.14, 1.18, .58), rg=.9)
    sitd = P(LIE, hip=(0, .30, -.02), hr=(-20, -38, 0), sp=(0, 30, 0), hd=(0, 16, 0), lk=.3, lh=(.20, -.16, .16), rh=W(-.10, .40, .36), re=(-1, .3, -.2), lf=(.13, .03, .40), rf=(-.12, .05, .34), lfr=(8, -20), rfr=(-8, -20))
    sit, cr = sit_up(st)
    C['gNeck'] = dict(keys=[(0, g0), (.22, hk), (.34, add(hk, hip=(0, .04, 0))), (.52, sitd), (.60, add(sitd, hip=(0, -.03, 0))), (.86, sitd), (1.06, cr), (1.30, add(st, hip=(0, -.10, 0), hr=(0, 10, 0))), (1.50, st)],
                      hits=[far(.52, 9, 'slam', end=True)], root=[Z, (.22, 0, .05, 0), (.52, 0, .02, 0)])
    # ---------------- on the ground: stomp, fist drop, cover, pick-up
    C['stomp'] = dict(keys=[(0, st), (.18, P(st, hip=(0, .91, -.02), hr=(0, -6, 0), rf=(-.07, .46, .30), rfr=(-10, 30), lf=(.11, 0, .06), lfr=(10, 0), lh=(.16, .02, .20), rh=(-.20, .0, .14))), (.30, P(st, hip=(0, .82, .04), hr=(0, 16, 0), sp=(0, 10, 0), hd=(0, 24, 0), rf=(-.05, .13, .52), rfr=(-6, 0), lf=(.11, 0, .02), lfr=(10, 0))), (.42, P(st, hip=(0, .84, .04), hr=(0, 12, 0), hd=(0, 22, 0), rf=(-.05, .13, .50), rfr=(-6, 0), lf=(.11, 0, .02))), (.70, st)],
                     hits=[hit(.29, 4, 1, 'ground', 'heavy', 0)], cancel=.50)
    cock = P(st, hip=(0, .93, -.02), hr=(0, -8, 0), sp=(-20, -6, 0), rh=(-.20, .40, -.10), re=(-1, .6, -.4), rg=1., lh=(.16, .06, .22))
    fist = P(st, hip=(0, .50, .10), hr=(0, 50, 0), sp=(10, 30, 0), hd=(0, 30, 0), rh=W(-.04, .22, .60), re=(-1, .2, -.2), rt=60., rg=1., lh=(.20, -.10, .20), lf=(.17, 0, .30), rf=(-.15, .04, -.36), lfr=(12, 0), rfr=(-10, 70))
    C['gDrop'] = dict(keys=[(0, st), (.22, cock), (.40, fist), (.52, add(fist, hip=(0, -.02, 0))), (.80, fist), (1.10, st)], hits=[hit(.40, 8, 1, 'ground', 'heavy', 0)], cancel=.95)
    cov = P(st, hip=(0, .46, .04), hr=(0, 58, 0), sp=(0, 18, 0), hd=(0, 30, 0), lk=.3, lh=W(.12, .22, .56), rh=W(-.18, .20, .46), le=(1, -.2, -.2), re=(-1, -.2, -.2), lg=.3, rg=.3, lf=(.16, .04, -.36), lfr=(10, 70), rf=(-.16, .04, -.38), rfr=(-10, 70))
    C['cover'] = dict(keys=[(0, st), (.16, add(st, hip=(0, -.14, .02), hr=(0, 20, 0))), (.34, cov), (.42, add(cov, hip=(0, -.01, 0)))])
    C['pinHold'] = dict(keys=[(0, cov), (.4, add(cov, hip=(0, -.008, 0), hr=(0, 2, 0), lh=(0, -.01, 0))), (.8, cov)], loop=True)
    C['coverOff'] = dict(keys=[(0, cov), (.18, P(cov, hip=(0, .52, -.12), hr=(0, 10, 0), lh=(.20, .06, .20), rh=(-.20, .06, .20))), (.46, P(cr, hip=(0, .50, -.02))), (.74, st)], root=[Z, (.18, 0, -.20, 0)], cancel=.6)
    C['liftUp'] = dict(keys=[(0, st), (.24, P(st, hip=(0, .64, .06), hr=(0, 42, 0), sp=(0, 18, 0), hd=(0, 16, 0), lh=W(.16, .42, .62), rh=W(-.16, .42, .62), lg=1., rg=1., lf=(.15, 0, .20), rf=(-.15, 0, -.16))), (.34, P(st, hip=(0, .66, .06), hr=(0, 40, 0), sp=(0, 16, 0), lh=W(.16, .50, .60), rh=W(-.16, .50, .60), lg=1., rg=1.)), (.62, P(st, hip=(0, .90, -.02), hr=(0, -6, 0), lh=W(.16, 1.24, .46), rh=W(-.16, 1.24, .46), lg=1., rg=1.)), (.90, st)], cancel=.80)
    # taunt: arms wide to the crowd
    C['taunt'] = dict(keys=[(0, st), (.30, P(st, hip=(0, .93, -.02), hr=(0, -10, 0), sp=(0, -14, 0), hd=(0, -22, 0), lh=(.46, .22, .0), rh=(-.46, .22, .0), le=(1, -.3, 0), re=(-1, -.3, 0), lg=1., rg=1.)), (.60, P(st, hip=(0, .95, -.02), hr=(0, -12, 0), sp=(0, -16, 0), hd=(0, -26, 0), lh=(.40, .40, .02), rh=(-.40, .40, .02), le=(1, -.1, 0), re=(-1, -.1, 0), lg=1., rg=1.)), (1.10, P(st, hip=(0, .95, -.02), hr=(0, -12, 0), sp=(0, -16, 0), hd=(0, -26, 0), lh=(.42, .42, .0), rh=(-.42, .42, .0), le=(1, -.1, 0), re=(-1, -.1, 0), lg=1., rg=1.)), (1.40, st)], cancel=1.3)
    return C

def victims(st):
    """generic: every fighter takes every grapple the same way"""
    C = {}; _, held = grips(st)
    # body slam (same as the old Sherlyn throw)
    tip = P(LIE, hip=(0, .86, 0), hr=(0, -34, 0), sp=(0, 10, 0), hd=(0, 14, 0), lf=(.12, .22, .36), rf=(-.12, .28, .34), lfr=(6, -10), rfr=(-6, -10))
    C['v_gSlam'] = dict(keys=[(0, held), (.28, P(held, hip=(0, .86, -.02))), (.46, tip), (.66, hang(1.16)), (.88, hang(1.19)), (1.06, P(LIE, lf=(.14, .18, .78), rf=(-.12, .14, .72))), (1.18, P(LIE, hip=(0, .165, 0), lf=(.14, .06, .8), rf=(-.12, .05, .74))), (1.34, LIE), (1.7, LIE)], root=[(0, 0, 0, 0), (.28, 0, .04, 0), (.66, 0, .33, -90), (.90, 0, .33, -90), (1.06, 0, .16, -90)], hold=True)
    ks, r = vic(st, [(.33, 'body', 1.1), (.70, 'body', 1.25)], 1.11, 1.25, 0, .10, .55, base=held); C['v_gKnee'] = dict(keys=ks, root=r, hold=True)
    # suplex: bent into the facelock, lifted upside down, over the top, flat on the back behind the attacker
    bent = P(held, hip=(0, .82, .0), hr=(0, 58, 0), sp=(0, 24, 0), hd=(0, 14, 0), lk=0., lh=(.18, -.30, .24), rh=(-.18, -.30, .22), lg=.5, rg=.5, lf=(.13, 0, -.04), rf=(-.13, 0, -.12))
    def suplex(hold):
        t0, t1, t2 = .26, .46, .78; t3 = t2 + hold; t4 = t3 + .22; t5 = t3 + .42
        k = [(0, held), (t0, bent), (t1, P(bent, hip=(0, .86, 0), hr=(0, 80, 0))), (t1 + .16, lay((0, 1.32, 0), 130, **DANGLE)), (t2, lay((0, 1.74, 0), 178, **DANGLE)), (t3, lay((0, 1.76, 0), 182, **DANGLE)), (t4, lay((0, 1.40, 0), 224, **DANGLE)), (t5 - .08, lay((0, .62, 0), 258, lh=(.36, .14, -.06), rh=(-.36, .16, -.06)))] + land(t5)
        return dict(keys=k, root=[(0, 0, 0, 0), (t0, 0, .06, 0), (t1, 0, .14, 0), (t2, 0, .30, 0), (t3, 0, .32, 0), (t4, -.10, .92, 0), (t5, -.30, 2.05, 0), (t5 + .3, -.30, 2.20, 0)], hold=True)
    C["v_gSnap"] = suplex(.02); C["v_gSuplex"] = suplex(.75)
    # back body drop: folded over the attacker's back, flipped high, lands behind him
    C['v_gBack'] = dict(keys=[(0, held), (.22, react_pose(st, 'body', 1.2)), (.40, P(held, hip=(0, 1.02, 0), hr=(0, 48, 0), sp=(0, 20, 0), hd=(0, 10, 0), lk=0., lh=(.20, -.30, .20), rh=(-.20, -.30, .18), lf=(.12, .14, -.16), rf=(-.12, .10, -.20), lfr=(8, 40), rfr=(-8, 40))),
                                 (.58, lay((0, 1.40, 0), 110, **DANGLE)), (.76, lay((0, 1.95, 0), 178, **DANGLE)), (.90, lay((0, 1.30, 0), 238, lh=(.36, .20, 0), rh=(-.36, .20, 0))), (.96, lay((0, .70, 0), 262, lh=(.36, .14, -.06), rh=(-.36, .16, -.06)))] + land(1.00),
                        root=[(0, 0, 0, 0), (.22, 0, .04, 0), (.40, 0, .20, 0), (.58, 0, .52, 0), (.76, 0, .86, 0), (.90, 0, 1.38, 0), (1.00, 0, 1.62, 0), (1.30, 0, 1.76, 0)], hold=True)
    # spinebuster: lifted at the waist, carried round, driven down on the back
    lifted = P(held, hip=(0, 1.10, .0), hr=(0, -16, 0), sp=(0, 14, 0), hd=(0, 18, 0), lk=0., lh=W(.20, 1.40, .62), rh=W(-.20, 1.40, .62), le=(1, -.4, 0), re=(-1, -.4, 0), lf=(.12, .24, -.04), rf=(-.12, .30, .02), lfr=(8, 40), rfr=(-8, 40))
    C['v_gSpine'] = dict(keys=[(0, held), (.24, react_pose(st, 'body', 1.0)), (.50, lifted), (.90, add(lifted, hip=(0, .02, 0))), (1.00, lay((0, .62, 0), -66, lh=(.36, .10, .06), rh=(-.36, .12, .06)))] + land(1.06, -88.),
                         root=[(0, 0, 0, 0), (.24, 0, .04, 0), (.50, 0, .14, 0), (.92, 0, .14, 0), (1.06, 0, .02, 0)], hold=True)
    # neckbreaker: head yanked down beside the attacker, lands across his legs' line
    C['v_gNeck'] = dict(keys=[(0, held), (.22, react_pose(st, 'head', 1.1)), (.34, P(react_pose(st, 'head', 1.3), hip=(0, .84, .02), hr=(0, -20, 0))), (.46, lay((0, .66, 0), -58, lh=(.30, .10, .10), rh=(-.30, .12, .10)))] + land(.52, -88.),
                        root=[(0, 0, 0, 0), (.22, 0, .06, 0), (.34, 0, .10, -30), (.52, -.42, .20, -90), (.90, -.44, .20, -90)], hold=True)
    # on the ground
    jolt = P(LIE, hip=(0, .17, 0), sp=(0, 16, 0), hd=(0, 22, 0), lh=(.24, .02, .14), rh=(-.24, .04, .14), lf=(.14, .10, .56), rf=(-.12, .08, .52), lfr=(14, -40), rfr=(-18, -40))
    C['lieHit'] = dict(keys=[(0, LIE), (.07, jolt), (.18, add(jolt, hip=(0, -.02, 0), sp=(0, -6, 0))), (.45, LIE)], jolt=1.5)
    kick = P(LIE, hip=(0, .14, 0), sp=(0, 34, 0), hd=(0, 26, 0), lh=(.30, .10, .18), rh=(-.30, .12, .18), le=(1, -.3, .2), re=(-1, -.3, .2), lf=(.14, .14, .64), rf=(-.12, .04, .74), lfr=(14, -40))
    C['kickout'] = dict(keys=[(0, LIE), (.12, kick), (.26, add(kick, sp=(0, 4, 0))), (.60, LIE)])
    return C
