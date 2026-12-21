"""All fight animation, authored as key poses (hands in chest space, feet in root space) and solved per character by rig.solve.
A clip = dict(keys=[(t, pose)], loop, root=[(t, x, z, yaw)], hits=[...], cancel=t).  z = toward the opponent."""
import numpy as np
D0 = dict(hip=(0, .86, -.02), hr=(0, 0, 0), sp=(0, 0, 0), hd=(0, 0, 0), lk=.9, lh=(.08, .10, .25), rh=(-.08, .10, .22), le=(.55, -1, -.25), re=(-.55, -1, -.25), lt=20., rt=20., lw=0., rw=0., lg=1., rg=1.,
          lf=(.10, 0, .17), rf=(-.12, 0, -.20), lfr=(8, 0), rfr=(-38, 12), lk_=(0, 0, 0), rk_=(0, 0, 0))
KEYS = list(D0)
def P(b, **k): d = dict(b); d.update(k); return d
def add(b, **k):
    d = dict(b)
    for n, v in k.items():
        o = b[n]
        if isinstance(o, tuple) and o[0] == 'w': d[n] = ('w',) + tuple(np.add(o[1:], v))
        else: d[n] = tuple(np.add(o, v)) if isinstance(o, tuple) else o + v
    return d
def mix(a, b, t): return {k: tuple((1 - t) * np.array(a[k], float) + t * np.array(b[k], float)) if isinstance(a[k], tuple) else (1 - t) * a[k] + t * b[k] for k in a}
W = lambda x, y, z: ('w', x, y, z)                                                # hand target given in root space; converted per character in build.py

# ------------------------------------------------------------------ fighting stances
ST = dict(
    Kristin=P(D0, hr=(-22, 8, 0), sp=(2, 8, 0), lh=(.12, .04, .24), rh=(-.10, .07, .19), le=(.8, -1, -.2), re=(-.8, -1, -.2)),
    Sherlyn=P(D0, hip=(0, .82, -.03), hr=(-12, 14, 0), sp=(2, 14, 0), lh=(.17, .02, .27), rh=(-.16, .0, .24), le=(1, -.7, -.2), re=(-1, -.7, -.2), lg=.25, rg=.25, lt=45., rt=45., lf=(.13, 0, .13), rf=(-.14, 0, -.14), rfr=(-28, 6)),
    Brittany=P(D0, hip=(0, .885, -.03), hr=(-38, 3, 0), sp=(8, 5, 0), lh=(.12, .02, .26), rh=(-.05, .12, .20), lf=(.07, 0, .18), rf=(-.10, 0, -.19), rfr=(-55, 14)),
    Ruth=P(D0, hip=(0, .85, -.02), hr=(-26, 8, 0), sp=(4, 10, 0), lh=(.07, .12, .24), rh=(-.05, .13, .17), le=(.35, -1, -.1), re=(-.35, -1, -.1)),
    # Jini: upright and lazy, chin up, left hand guards, the right hand keeps the cigarette low and away
    Jini=P(D0, hip=(0, .895, -.02), hr=(-30, 3, 0), sp=(4, 2, 0), hd=(0, -5, 0), lh=(.11, .06, .26), rh=(-.17, -.12, .10), le=(.8, -1, -.2), re=(-1, -.4, -.4), rt=30., rg=.25, lf=(.08, 0, .15), rf=(-.10, 0, -.17), rfr=(-48, 10)),
    # Tifa: light on the toes, side-on like a kicker, hands high and loose
    Tifa=P(D0, hip=(0, .885, -.02), hr=(-36, 4, 0), sp=(6, 5, 0), hd=(0, -3, 0), lh=(.12, .03, .25), rh=(-.06, .09, .19), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=.7, rg=.7, lf=(.07, 0, .17), rf=(-.10, 0, -.19), rfr=(-52, 14)),
    # Nina: capoeira ginga, low and wide, hands loose and moving
    Nina=P(D0, hip=(0, .835, -.02), hr=(-24, 6, 0), sp=(8, 8, 0), hd=(0, -4, 0), lh=(.15, .05, .25), rh=(-.10, .0, .19), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=.4, rg=.4, lf=(.13, 0, .17), rf=(-.15, 0, -.21), rfr=(-46, 12)),
    # Cindy: krav maga, upright and compact, both hands up at the chin
    Cindy=P(D0, hip=(0, .87, -.02), hr=(-28, 6, 0), sp=(4, 7, 0), hd=(0, -2, 0), lh=(.10, .08, .25), rh=(-.08, .10, .20), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=.85, rg=.85, lf=(.09, 0, .17), rf=(-.11, 0, -.20), rfr=(-42, 12)),
    # Roxxane: muay thai, tall and square, weight on the back leg, long high guard
    Roxxane=P(D0, hip=(0, .885, -.02), hr=(-24, 4, 0), sp=(2, 4, 0), hd=(0, -4, 0), lh=(.11, .10, .27), rh=(-.08, .12, .20), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=.75, rg=.75, lf=(.10, 0, .16), rf=(-.12, 0, -.19), rfr=(-40, 12)),
    # Louisa: wing chun, upright on the centre line, lead hand forward and open, rear hand guarding the chin
    Louisa=P(D0, hip=(0, .88, -.02), hr=(-14, 4, 0), sp=(2, 5, 0), hd=(0, -2, 0), lh=(.04, .06, .32), rh=(-.03, .10, .22), le=(.5, -1, -.2), re=(-.5, -1, -.2), lg=.3, rg=.6, lf=(.09, 0, .15), rf=(-.10, 0, -.17), rfr=(-30, 10)),
    # Lucius: bare-knuckle, tall and loose, shoulders rolled forward, chin down, hands low like he doesn't need them
    # Mikell: street pencak silat, low and wide, scowling chin down, lead hand open and forward, rear hand loose at the hip
    Mikell=P(D0, hip=(0, .85, -.02), hr=(-30, 6, 0), sp=(4, 8, 0), hd=(0, 6, 0), lh=(.14, .08, .28), rh=(-.08, .04, .19), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=.3, rg=.6, lf=(.13, 0, .17), rf=(-.14, 0, -.21), rfr=(-45, 12)),
    # Lee: kenka karate, a yankii's square stance, chin tucked, fists closed and held at chest height, rear fist chambered
    Lee=P(D0, hip=(0, .87, -.02), hr=(-24, 6, 0), sp=(4, 8, 0), hd=(0, 4, 0), lh=(.12, .10, .25), rh=(-.10, .02, .16), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=1., rg=1., lf=(.11, 0, .16), rf=(-.13, 0, -.20), rfr=(-40, 12)),
    # Steve: savate, tall and side-on, light on the balls of his feet, lead fist high and loose, rear fist by the chin, boots ready to snap
    Steve=P(D0, hip=(0, .90, -.02), hr=(-34, 6, 0), sp=(2, 6, 0), hd=(0, 2, 0), lh=(.13, .12, .27), rh=(-.09, .08, .17), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=.9, rg=.9, lf=(.11, 0, .19), rf=(-.12, 0, -.20), rfr=(-45, 12)),
    # Kirana: taekwondo, side-on and light, bouncing on the balls of her feet, hands held low and loose, rear leg loaded for the kick
    Kirana=P(D0, hip=(0, .89, -.02), hr=(-38, 6, 0), sp=(2, 5, 0), hd=(0, -2, 0), lh=(.12, .04, .26), rh=(-.08, .02, .17), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=.9, rg=.9, lf=(.10, 0, .18), rf=(-.11, 0, -.20), rfr=(-48, 12)),
    # Jacob: street boxing, a little crouched, chin tucked behind both fists held high at the cheeks, bouncing
    Jacob=P(D0, hip=(0, .875, -.02), hr=(-22, 8, 0), sp=(4, 10, 0), hd=(0, 8, 0), lh=(.10, .12, .24), rh=(-.08, .13, .18), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=1., rg=1., lf=(.11, 0, .17), rf=(-.13, 0, -.20), rfr=(-38, 12)),
    Lucius=P(D0, hip=(0, .89, -.02), hr=(-20, 6, 0), sp=(4, 12, 0), hd=(0, 10, 0), lh=(.12, -.02, .22), rh=(-.10, .0, .17), le=(.8, -1, -.2), re=(-.8, -1, -.2), lg=.9, rg=.9, lf=(.11, 0, .16), rf=(-.12, 0, -.20), rfr=(-40, 12)))
STAND = P(D0, hip=(0, .945, -.01), lh=(.225, -.37, .045), rh=(-.225, -.37, .045), le=(.4, -.1, -1), re=(-.4, -.1, -1), lt=0., rt=0., lg=.35, rg=.35, lf=(.10, 0, .03), rf=(-.10, 0, -.03), lfr=(6, 0), rfr=(-10, 0))
LIE = P(D0, hip=(0, .125, 0), hr=(0, -88, 0), sp=(0, -2, 0), hd=(12, 4, 0), lk=0., lh=(.33, -.10, -.03), rh=(-.36, .06, -.03), le=(1, -.6, .2), re=(-1, -.6, .2), lt=0., rt=0., lg=.4, rg=.3, lf=(.13, -.03, .80), rf=(-.10, .0, .74), lfr=(14, -68), rfr=(-18, -62), rk_=(-.15, 0, 0))

def puff(st):
    """right hand at the mouth, cigarette on the lips (found by search against Jini's mesh, see rig_pipeline notes; re-found for the V17 head)"""
    return P(st, rh=(-.0673, .0439, .0442), re=(-.852, -.189, .662), rt=112.6, rw=65.5, rg=.2)
def loco(st, who):
    C = {}
    n, dt, dy, sw = dict(Ruth=(4, .24, .022, .030), Brittany=(4, .30, .018, .015), Sherlyn=(2, .60, .016, .040), Kristin=(2, .52, .018, .028), Jini=(2, .60, .012, .020), Tifa=(4, .28, .018, .018), Nina=(2, .46, .020, .050), Cindy=(2, .50, .018, .024), Roxxane=(2, .48, .016, .022), Louisa=(2, .50, .016, .022), Lucius=(2, .62, .014, .020), Mikell=(2, .50, .018, .026), Lee=(2, .54, .016, .022), Steve=(2, .42, .022, .018), Kirana=(2, .40, .024, .016), Jacob=(2, .36, .022, .026))[who]; k = []
    for i in range(n):
        s = 1 if i % 2 else -1; k += [(i * 2 * dt, add(st, hip=(s * sw, 0, s * .006), sp=(s * 2, 0, s * 1.5), lh=(0, .004, 0))), ((i * 2 + 1) * dt, add(st, hip=(0, -dy, .004), sp=(0, 2, 0), lh=(.004, -.014, .010), rh=(-.004, -.010, -.006)))]
    C['idle'] = dict(keys=k + [(n * 2 * dt, k[0][1])], loop=True)
    # ---- walks: feet travel along the ground at exactly the root speed, so nothing skates
    def walk(dx, dz, T=.62, lift=.07, L=.50, y=-.015):
        v = np.array([dx, dz], float) * L; k = []; N = 8
        def foot(ph, base):
            ph %= 1
            if ph < .6: u = ph / .6; o = .5 - u; h = 0; pit = 0 if u < .6 else 22 * (u - .6) / .4
            else: u = (ph - .6) / .4; o = -.5 + (1 - np.cos(np.pi * u)) / 2; h = lift * np.sin(np.pi * u); pit = 22 * (1 - u) ** 2
            return (base[0] + v[0] * o, h, base[2] + v[1] * o), pit
        for i in range(N + 1):
            ph = i / N; l, lp = foot(ph, st['lf']); r, rp = foot(ph + .5, st['rf']); b = np.cos(4 * np.pi * (ph - .05)); s = np.sin(2 * np.pi * (ph - .05)); c = np.cos(2 * np.pi * ph)
            k.append((ph * T, P(add(st, hip=(.018 * s, y - .010 * b, 0), hr=(4 * c * dz, 2 * dz, 1.5 * s - 3 * dx), sp=(-5 * c * dz, 0, -1.2 * s), lh=(0, .008 * b, .016 * c), rh=(0, .008 * b, -.016 * c)), lf=l, rf=r, lfr=(st['lfr'][0], lp), rfr=(st['rfr'][0], max(rp, st['rfr'][1] * .5)))))
        return dict(keys=k, loop=True, speed=L / (.6 * T))
    C.update(walkF=walk(0, 1), walkB=walk(0, -1, .60, L=.44), strafeL=walk(1, 0, .60, L=.42), strafeR=walk(-1, 0, .60, L=.42))
    def run(T=.56, L=.84):
        k = []; N = 8; R0 = P(STAND, hip=(0, .875, .02), hr=(0, 16, 0), sp=(0, 8, 0))
        def foot(ph, x):
            ph %= 1
            if ph < .38: u = ph / .38; z = L * (.5 - u) * .95 + .02; h = 0; pit = 38 * max(0, u - .4) / .6
            else: u = (ph - .38) / .62; z = L * .95 * (-.5 + (1 - np.cos(np.pi * u)) / 2) + .02; h = .30 * np.sin(np.pi * u ** .75) ** 1.2; pit = 55 * np.sin(np.pi * min(1, .35 + u * .65)) - 14 * u
            return (x, h, z), pit
        for i in range(N + 1):
            ph = i / N; l, lp = foot(ph, .065); r, rp = foot(ph + .5, -.065); c = np.cos(2 * np.pi * ph); b = np.cos(4 * np.pi * (ph - .16))
            k.append((ph * T, P(add(R0, hip=(0, -.024 * b, 0), hr=(-9 * c, 0, 0), sp=(20 * c, 0, 0)), lf=l, rf=r, lfr=(2, lp), rfr=(-2, rp), lh=(.10, -.16 - .05 * c, .06 - .20 * c), rh=(-.10, -.16 + .05 * c, .06 + .20 * c), le=(.45, -.3, -1), re=(-.45, -.3, -1), lg=.9, rg=.9)))
        return dict(keys=k, loop=True, speed=L * .95 / (.38 * T))
    C['run'] = run(); s = run(.50, .72)
    C['stumble'] = dict(keys=[(t, P(add(p, hr=(0, 20, 6 * np.sin(t * 4 * np.pi)), sp=(0, 12, 0), hip=(0, -.05, 0)), lh=(.30, -.05, .16), rh=(-.28, .02, .12), lg=.2, rg=.2, le=(1, -.4, -.3), re=(-1, -.4, -.3), hd=(0, 18, 0))) for t, p in s['keys']], loop=True, speed=s['speed'])
    return C

# ------------------------------------------------------------------ strike library: name -> (windup, contact, follow-through)
def strikes(st):
    S = {}
    S['jab'] = (add(st, hr=(6, 0, 0), lh=(0, -.02, -.05), hip=(0, -.01, -.02)), P(st, hip=(0, .85, .09), hr=(-44, 8, 0), sp=(-14, 6, 0), lh=W(.0, 1.39, .62), le=(.7, -.8, 0), lt=80., lf=(.10, 0, .30), rfr=(-40, 26)), None)
    S['cross'] = (add(st, hr=(-12, 0, 0), sp=(-8, 0, 0), rh=(-.03, -.02, -.05), hip=(0, -.015, -.02)), P(st, hip=(.02, .845, .12), hr=(24, 10, 0), sp=(22, 6, -3), rh=W(.02, 1.38, .66), re=(-.7, -.8, 0), rt=85., lh=(.08, .09, .16), lf=(.11, 0, .26), rfr=(-8, 44)), None)
    S['lhook'] = (add(st, hr=(22, 2, 0), sp=(18, 0, 0), lh=(.12, -.04, -.10), hip=(.03, -.03, 0)), P(st, hip=(-.02, .85, .10), hr=(-50, 6, 0), sp=(-28, 4, 0), lh=W(-.09, 1.39, .50), le=(1, .12, -.35), lt=55., rh=(-.06, .12, .15), lf=(.12, 0, .24), lfr=(-38, 26)), P(st, hip=(-.03, .84, .08), hr=(-62, 6, 0), sp=(-36, 4, 0), lh=(-.12, .08, .24), le=(1, .0, -.2), lf=(.12, 0, .24), lfr=(-46, 26)))
    S['rhook'] = (add(st, hr=(-24, 2, 0), sp=(-20, 0, 0), rh=(-.14, -.05, -.10), hip=(-.03, -.03, 0)), P(st, hip=(.03, .845, .13), hr=(40, 8, 0), sp=(32, 4, 0), rh=W(.10, 1.39, .52), re=(-1, .12, -.35), rt=55., lh=(.08, .10, .14), lf=(.12, 0, .24), rfr=(12, 44)), P(st, hip=(.04, .83, .13), hr=(56, 10, 0), sp=(40, 6, 0), rh=(.12, .06, .24), re=(-1, 0, -.2), lf=(.12, 0, .24), rfr=(22, 46)))
    S['body'] = (add(st, hr=(26, 6, 0), sp=(16, 8, 8), lh=(.10, -.20, -.12), hip=(.05, -.08, 0)), P(st, hip=(.0, .78, .13), hr=(-40, 12, 0), sp=(-22, 12, 0), lh=W(-.03, 1.06, .52), le=(1, -.35, -.5), lt=35., rh=(-.06, .13, .15), lf=(.13, 0, .25), lfr=(-28, 20)), None)
    S['upper'] = (add(st, hip=(-.03, -.13, .02), hr=(-24, 10, 0), sp=(-14, 10, -8), rh=(-.06, -.34, -.04)), P(st, hip=(.03, .93, .16), hr=(34, -6, 0), sp=(26, -10, 0), rh=W(.02, 1.48, .48), re=(-.5, -1, .1), rt=-70., lh=(.09, .04, .12), lf=(.12, 0, .22), rfr=(4, 52)), P(st, hip=(.03, .94, .16), hr=(44, -10, 0), sp=(32, -14, 0), rh=W(.06, 1.70, .38), re=(-.4, -.6, .6), rt=-70., lh=(.10, .0, .10), lf=(.12, 0, .22), rfr=(8, 54)))
    S['over'] = (add(st, hip=(-.04, -.02, -.07), hr=(-34, -8, 0), sp=(-28, -8, 6), rh=(-.20, .16, -.14), re=(-.4, .9, -.6)), P(st, hip=(.04, .82, .20), hr=(36, 20, 0), sp=(30, 14, 0), rh=W(.07, 1.33, .68), re=(-.9, .4, -.2), rt=70., lh=(.12, -.02, .10), lf=(.13, 0, .34), rfr=(10, 48)), P(st, hip=(.05, .78, .22), hr=(52, 28, 0), sp=(36, 18, 0), rh=(.16, -.16, .28), re=(-.9, .1, -.2), lf=(.13, 0, .34), rfr=(18, 50)))
    S['elbow'] = (add(st, hr=(-24, 0, 0), sp=(-18, 0, 0), rh=(.0, -.02, -.06)), P(st, hip=(.03, .84, .20), hr=(52, 10, 0), sp=(40, 4, 0), rh=(.05, .09, .12), re=(-.55, .25, 1.2), rt=30., lh=(.12, -.02, .12), lf=(.13, 0, .30), rfr=(16, 46)), None)
    S['axeh'] = (add(st, hip=(0, .05, -.04), hr=(8, -10, 0), sp=(0, -16, 0), lh=(-.05, .36, -.02), rh=(-.02, .36, -.04), le=(1, .2, .3), re=(-1, .2, .3)), P(st, hip=(0, .78, .14), hr=(6, 24, 0), sp=(0, 26, 0), lh=W(.02, 1.28, .58), rh=W(-.02, 1.30, .58), le=(1, .0, 0), re=(-1, .0, 0), lf=(.13, 0, .26)), P(st, hip=(0, .72, .14), hr=(6, 34, 0), sp=(0, 34, 0), lh=(.03, -.26, .24), rh=(-.03, -.26, .24), le=(1, .0, 0), re=(-1, .0, 0), lf=(.13, 0, .26)))
    S['chop'] = (add(st, hr=(20, 0, 0), sp=(22, 0, 0), lh=(-.18, .10, -.10), hip=(0, 0, -.02)), P(st, hip=(0, .82, .12), hr=(-30, 10, 0), sp=(-30, 4, 0), lh=W(.06, 1.30, .56), le=(.6, -.2, -.6), lt=-20., lg=0., rh=(-.12, -.02, .14), lf=(.14, 0, .26)), None)
    S['palm'] = (add(st, hr=(-14, 0, 0), sp=(-12, 0, 0), rh=(0, -.04, -.10)), P(st, hip=(.02, .82, .15), hr=(26, 12, 0), sp=(22, 4, 0), rh=W(.0, 1.31, .64), re=(-.8, -.6, 0), rg=0., rw=-70., rt=90., lf=(.13, 0, .26), rfr=(-4, 40)), None)
    S['shoulder'] = (add(st, hip=(0, -.05, -.08), hr=(-20, 8, 0)), P(st, hip=(0, .74, .26), hr=(48, 32, 0), sp=(22, 10, 0), hd=(0, 0, 0), rh=(-.10, -.16, .10), re=(-1, -.3, -.2), lh=(.10, -.06, .14), lf=(.14, 0, .40), rf=(-.12, 0, -.24), rfr=(4, 50)), None)
    # kicks: the standing foot turns out, the hip opens, the arms counter-swing
    S['low'] = (add(st, hip=(.04, 0, 0), hr=(-12, 0, 0), rf=(-.04, .06, .10)), P(st, hip=(.06, .85, .05), hr=(58, 4, -6), sp=(-12, 4, 0), rf=(.02, .34, .62), rfr=(62, 40), rk_=(-.4, .2, .4), lf=(.10, 0, .15), lfr=(48, 0), rh=(-.22, -.16, .02), lh=(.06, .12, .18)), P(st, hip=(.06, .86, .05), hr=(80, 4, -6), sp=(-16, 4, 0), rf=(.22, .34, .52), rfr=(86, 40), rk_=(-.4, .2, .4), lf=(.10, 0, .15), lfr=(60, 0), rh=(-.22, -.16, .02)))
    S['front'] = (P(st, hip=(.04, .90, .02), hr=(0, -4, 0), sp=(0, 8, 0), rf=(-.05, .52, .24), rfr=(0, 20), lf=(.08, 0, .12), lfr=(22, 0)), P(st, hip=(.05, .90, .10), hr=(14, -24, 0), sp=(-6, 22, 0), rf=(.0, .92, .80), rfr=(6, -30), lf=(.08, 0, .12), lfr=(34, 0), lh=(.12, .0, .18), rh=(-.16, -.10, .10)), P(st, hip=(.04, .90, .05), hr=(6, -8, 0), sp=(0, 10, 0), rf=(-.04, .55, .34), rfr=(0, 10), lf=(.08, 0, .12), lfr=(26, 0)))
    S['side'] = (P(st, hip=(.05, .90, .0), hr=(64, 2, 0), sp=(-16, 4, 0), rf=(-.02, .58, .24), rfr=(80, 10), rk_=(-.5, .5, 0), lf=(.06, 0, .08), lfr=(66, 0), lh=(.08, .08, .20), rh=(-.10, .02, .16)), P(st, hip=(.04, .90, .10), hr=(100, 2, -32), sp=(-40, 2, 16), rf=(.0, .98, .84), rfr=(98, -12), rk_=(-.8, .4, 0), lf=(.06, 0, .08), lfr=(112, 0), lh=(.06, .10, .16), rh=(-.24, -.12, .02)), P(st, hip=(.04, .90, .04), hr=(70, 2, -8), sp=(-20, 4, 4), rf=(.0, .56, .34), rfr=(80, 10), rk_=(-.5, .5, 0), lf=(.06, 0, .08), lfr=(80, 0)))
    S['round'] = (P(st, hip=(.05, .89, .0), hr=(14, 4, 0), sp=(-14, 4, 0), rf=(-.24, .50, .08), rfr=(30, 40), rk_=(-.8, .6, .3), lf=(.08, 0, .12), lfr=(50, 8), lh=(.08, .12, .20), rh=(-.10, .06, .18)), P(st, hip=(.05, .91, .08), hr=(76, 2, -30), sp=(-34, 4, 14), rf=(.02, 1.36, .62), rfr=(84, 48), rk_=(-.9, .9, .2), lf=(.08, 0, .12), lfr=(104, 14), lh=(.06, .12, .18), rh=(-.26, -.18, .0)), P(st, hip=(.05, .90, .06), hr=(112, 2, -20), sp=(-30, 4, 8), rf=(.40, 1.0, .46), rfr=(120, 46), rk_=(-.4, .9, .6), lf=(.08, 0, .12), lfr=(128, 12), rh=(-.24, -.16, .02)))
    S['head'] = (add(st, hip=(0, .02, -.08), hr=(22, -8, 0), sp=(0, -16, 0), hd=(0, -26, 0)), P(st, hip=(0, .84, .16), hr=(20, 22, 0), sp=(0, 18, 0), hd=(0, 34, 0), lk=.6, lf=(.12, 0, .22)), None)
    return S

# ------------------------------------------------------------------ clip assembly
def seq(st, items, end=.30, S=None):
    """items = (strike, contact time, windup length)"""
    S = S or strikes(st); k = [(0, st)]; last = 0
    for n, t, w in items:
        a, b, f = S[n]; k.append((max(t - w, last + .03), a)); k.append((t + .02, b)); last = t + .02
        if f: last = t + .09; k.append((last, f))
    k.append((last + end, st)); return k
def hit(t, dmg, rng=.95, react='head', fx='punch', push=.15, **k): return dict(t=t, dmg=dmg, range=rng, react=react, fx=fx, push=push, **k)

def react_pose(st, kind, a=1.0):
    if kind == 'head': return P(st, hip=(0, .86, -.07 * a), hr=(-10, -8 * a, 0), sp=(-14 * a, -14 * a, 4), hd=(-34 * a, -20 * a, 8), lk=.2, lh=(.20, -.02, .20), rh=(-.16, -.02, .16), lg=.6, rg=.6)
    if kind == 'headL': p = react_pose(st, 'head', a); return P(p, hr=(-8, p['hr'][1], 0), sp=(-p['sp'][0], p['sp'][1], -p['sp'][2]), hd=(-p['hd'][0], p['hd'][1], -p['hd'][2]))
    if kind == 'body': return P(st, hip=(0, .80, -.10 * a), hr=(-10, 26 * a, 0), sp=(0, 30 * a, 0), hd=(0, 24, 0), lk=.5, lh=(.02, -.18, .20), rh=(-.02, -.20, .20), le=(1, -.4, 0), re=(-1, -.4, 0), lg=.7, rg=.7)
    if kind == 'up': return P(st, hip=(0, .91, -.08 * a), hr=(-8, -16 * a, 0), sp=(0, -22 * a, 0), hd=(0, -46 * a, 0), lk=.3, lh=(.24, -.10, .14), rh=(-.24, -.12, .12), lg=.3, rg=.3, rfr=(-30, 30))
    if kind == 'low': return P(st, hip=(-.05, .78, -.05 * a), hr=(-20, 16, 10), sp=(0, 12, -14), hd=(0, 14, 0), lf=(.04, .0, .02), lfr=(-10, 24), lh=(.18, -.10, .18), lg=.6)
GRAV = 9.8
def mixw(a, b, t):
    """mix() that also blends hand targets given in root space (both poses must agree on the kind)"""
    out = {}
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, tuple) and x and x[0] == 'w': out[k] = ('w',) + tuple((1 - t) * np.array(x[1:], float) + t * np.array(y[1:], float)) if isinstance(y, tuple) and y[0] == 'w' else (x if t < .5 else y)
        elif isinstance(x, tuple): out[k] = tuple((1 - t) * np.array(x, float) + t * np.array(y, float))
        else: out[k] = (1 - t) * x + t * y
    return out
def fall(t, start, dist=.9, spin=0, high=0, T=.52):
    """from a pose on the feet to lying on the back, driven by physics instead of eased keys:
    the body topples faster and faster (hit impulse + gravity), the hips fly a true parabola and reach the floor at full speed,
    bounce once, and the slide bleeds off with floor friction. Sampled every frame so the bake's easing can't soften it.
    Returns keys + root keys (same timing as before: impact at t + T, clip ends at t + T + .45)."""
    a = P(LIE, hip=(0, .74 + high, -.0), hr=(0, -38, 0), sp=(0, 8, 0), hd=(0, 16, 0), lh=(.28, .06, .16), rh=(-.28, .10, .14), le=(1, -.2, 0), re=(-1, -.2, 0), lf=(.12, .16 + high, .34), rf=(-.12, .06 + high, .22), lfr=(6, -20), rfr=(-6, -10))
    b = P(LIE, hip=(0, .36 + high * .7, 0), hr=(0, -74, 0), sp=(0, 14, 0), hd=(0, 22, 0), lh=(.34, .02, .10), rh=(-.34, .06, .10), lf=(.14, .40 + high * .7, .64), rf=(-.12, .28 + high * .7, .58), lfr=(8, -50), rfr=(-8, -46))
    c = P(LIE, lf=(.14, .30, .76), rf=(-.12, .24, .70), hd=(0, -10, 0), lh=(.36, .02, -.02), rh=(-.38, .10, -.02))          # impact: the legs are still swinging up, the head whips back
    d = P(LIE, hip=(0, .125, 0), sp=(0, 6, 0), lf=(.14, .07, .80), rf=(-.12, .05, .74), hd=(4, 10, 0))
    chain = [start, a, b, c]; dt = 1 / 30.
    y0, y1 = start['hip'][1], LIE['hip'][1]; vy0 = (y1 - y0 + .5 * GRAV * T * T) / T          # launch speed that lands the hips exactly at t + T
    v = dist / T; mu = 1.1; ts = min(.30, v / (mu * GRAV)); slide = v * ts / 2                 # constant speed in the air, friction after
    n = max(6, int(round(T / dt))); keys = [(t, start)]; root = [(t, 0, 0, 0)]
    for i in range(1, n + 1):
        s = i / n; tt = s * T; u = .30 * s + .70 * s * s                                       # tilt: kicked off by the hit, then gravity takes over
        k = min(2, int(u * 3)); p = mixw(chain[k], chain[k + 1], u * 3 - k)
        y = y0 + vy0 * tt - .5 * GRAV * tt * tt; p['hip'] = (p['hip'][0], max(y, y1), p['hip'][2])
        keys.append((t + tt, p)); root.append((t + tt, 0, -v * tt, spin * s))
    hb = .035 + .025 * min(1, high / .4); tb = 2 * (2 * hb / GRAV) ** .5                         # one bounce off the floor
    m = max(3, int(round(tb / dt)))
    for i in range(1, m + 1):
        s = i / m; tt = s * tb; y = y1 + (GRAV * tb / 2) * tt - .5 * GRAV * tt * tt
        p = mixw(c, d, min(1, s * 1.4)); p['hip'] = (p['hip'][0], max(y1, y), p['hip'][2]); keys.append((t + T + tt, p))
    te = t + T + tb
    keys += [(te + .06, add(LIE, hip=(0, -.006, 0), sp=(0, -2, 0))), (max(te + .17, t + T + .32), LIE), (t + T + .45, LIE)]   # settle: a little squash, then still
    for i in range(1, 6):
        s = i / 5; root.append((t + T + ts * s, 0, -dist - slide * (1 - (1 - s) ** 2), spin))
    return keys, root
def grips(st):
    """attacker / victim poses of the clinch (0.72 m between the two roots)"""
    g = P(st, hip=(0, .83, .10), hr=(0, 10, 0), sp=(0, 8, 0), lh=W(.13, 1.40, .52), rh=W(-.13, 1.40, .52), le=(1, -.5, 0), re=(-1, -.5, 0), lg=.55, rg=.55, lt=70., rt=70., lf=(.13, 0, .18), rf=(-.13, 0, -.16), rfr=(-20, 20))
    h = P(st, hip=(0, .84, -.04), hr=(0, 8, 0), sp=(0, 14, 0), hd=(0, 12, 0), lk=.5, lh=W(.16, 1.22, .30), rh=W(-.16, 1.22, .30), le=(1, -.4, -.2), re=(-1, -.4, -.2), lt=50., rt=50., lg=.6, rg=.6, lf=(.13, 0, .10), rf=(-.13, 0, -.22), rfr=(-20, 24)); return g, h

def common(st, who):
    C = loco(st, who); S = strikes(st); g0, h0 = grips(st); Z = (0, 0, 0, 0)
    for n, kd in (('hitHead', 'head'), ('hitHeadL', 'headL'), ('hitBody', 'body'), ('hitUp', 'up'), ('hitLow', 'low')):
        a = react_pose(st, kd); C[n] = dict(keys=[(0, st), (.06, a), (.14, mix(st, a, .92)), (.40, st)], cancel=.28, jolt=1.5)
        b = react_pose(st, kd, 1.4); b = P(b, hip=tuple(np.add(b['hip'], (0, -.03, -.05)))); C[n + 'H'] = dict(keys=[(0, st), (.06, b), (.20, mix(st, b, .9)), (.36, mix(st, b, .55)), (.56, st)], cancel=.42, jolt=1.5, root=[(0, 0, 0, 0), (.08, 0, -.10, 0), (.30, 0, -.24, 0)])   # heavier hit / late in a combo
    a = react_pose(st, 'head', 1.32); s1 = P(a, hip=(-.06, .78, -.05), hr=(-28, 8, 8), sp=(8, 14, 8), hd=(12, 22, 12), lf=(.15, 0, -.03), rf=(-.18, 0, -.34), lh=(.26, -.04, .18), rh=(-.24, -.06, .14)); C['stagger'] = dict(keys=[(0, st), (.07, a), (.22, P(a, rf=(-.17, .08, -.40), lh=(.28, .02, .16))), (.40, s1), (.66, add(s1, hip=(.08, -.02, 0), hr=(8, 4, -10), lh=(-.04, -.02, .02))), (1.02, st)], root=[Z, (.08, 0, -.08, 0), (.45, 0, -.54, 0), (1.02, 0, -.62, 0)], cancel=.82)
    for n, kd, am, args in (('knockdown', 'up', 1.25, (1.18,)), ('launch', 'up', 1.3, (2.2, 0, .42, .74)), ('spinout', 'head', 1.3, (1.5, 80, .25, .66))): k, r = fall(.05, react_pose(st, kd, am), *args); C[n] = dict(keys=[(0, st)] + k, root=[Z] + r, hold=True, land=round(.05 + (args[3] if len(args) > 3 else .52), 3))
    C['lie'] = dict(keys=[(0, LIE), (.9, add(LIE, sp=(0, 3, 0), hip=(0, .004, 0))), (1.8, LIE)], loop=True)
    sit = P(LIE, hip=(0, .13, -.02), hr=(-14, -34, 0), sp=(0, 46, 0), hd=(0, 20, 0), lh=(.10, -.10, .26), rh=W(-.34, .10, -.22), re=(-.6, .3, -1), rg=0., rw=-60., lf=(.12, 0, .42), rf=(-.12, 0, .34), lfr=(8, -10), rfr=(-10, 0))
    cr = P(st, hip=(0, .42, -.02), hr=(-10, 34, 0), sp=(0, 26, 0), hd=(0, 10, 0), lh=(.16, -.16, .22), rh=W(-.28, .14, .10), re=(-1, 0, -.4), rg=0., lf=(.12, 0, .20), rf=(-.13, 0, -.12), rfr=(-14, 38))
    C['getup'] = dict(keys=[(0, LIE), (.30, sit), (.56, cr), (.80, add(st, hip=(0, -.10, 0), hr=(0, 10, 0))), (1.0, st)], cancel=.9)
    bl = P(st, hip=(0, .82, -.05), hr=(-16, 8, 0), sp=(0, 16, 0), hd=(0, 10, 0), lh=(.065, .15, .19), rh=(-.065, .15, .19), le=(.35, -1, .3), re=(-.35, -1, .3), lt=-30., rt=-30.); C['block'] = dict(keys=[(0, bl), (.5, add(bl, hip=(0, -.008, 0))), (1.0, bl)], loop=True); C['blockHit'] = dict(keys=[(0, bl), (.05, add(bl, hip=(0, -.03, -.08), hr=(0, -6, 0), lh=(0, .0, -.04), rh=(0, 0, -.04))), (.26, bl)], cancel=.16)
    # Mocap-inspired Evade & Counterattack (Hand-to-Hand Combat ref: Block & Straight Punch / Dodge_Sideways)
    C['counter'] = dict(keys=[(0, bl), (.07, P(st, hip=(.11, .79, .02), hr=(-44, 12, -12), sp=(-22, 10, -4), lh=(-.18, .12, .30), rh=(-.12, .06, .14), le=(1, .15, -.2), lg=.2)), (.17, add(S['palm'][0], hip=(.10, -.02, -.02), hr=(-18, 6, 0), rh=(-.04, -.02, -.08))), (.28, add(S['cross'][1], hip=(.02, -.02, .04), hr=(8, 4, 0), sp=(8, 4, 0))), (.40, add(S['cross'][1], hip=(.02, -.01, .02), rh=(-.02, -.02, -.08))), (.60, st)], hits=[hit(.27, 10, 1.15, 'stagger', 'heavy', .34)], root=[Z, (.18, 0, .06, 0), (.29, 0, .22, 0)], cancel=.44)
    df = P(st, hip=(0, .75, -.07), hr=(-22, -6, 0), sp=(0, -8, 0)); C['dodgeB'] = dict(keys=[(0, st), (.09, P(df, lf=(.10, .06, .04))), (.21, P(df, hip=(0, .82, -.08), rf=(-.12, .06, -.28), lh=(.14, .08, .28))), (.38, st)], root=[Z, (.26, 0, -.92, 0)], cancel=.28)
    for n, s in (('dodgeL', 1), ('dodgeR', -1)): C[n] = dict(keys=[(0, st), (.10, P(st, hip=(s * .13, .69, .02), hr=(st['hr'][0] + s * 10, 20, -s * 20), sp=(s * 6, 16, -s * 14), hd=(s * 8, 8, -s * 10), lh=(.14, .10, .24) if s < 0 else (.08, .06, .20), rh=(-.08, .06, .20) if s < 0 else (-.14, .10, .24), lf=(.17, .04 if s > 0 else 0, .14), rf=(-.19, .04 if s < 0 else 0, -.15))), (.22, P(st, hip=(s * .06, .74, .04), hr=(st['hr'][0], 12, -s * 10), sp=(0, 8, -s * 6))), (.38, st)], root=[Z, (.26, s * .84, .10, 0)], cancel=.28)
    w = P(STAND, hip=(0, .84, .0), hr=(0, -10, 0), sp=(0, -20, 0), hd=(0, -30, 0), lk=0., lh=(.34, .02, -.02), rh=(-.34, .04, -.02), le=(1, -.5, 0), re=(-1, -.5, 0), lf=(.14, 0, .14), rf=(-.14, 0, .10), lg=.1, rg=.1); w2 = P(st, hip=(0, .76, .06), hr=(0, 30, 4), sp=(0, 26, 0), hd=(0, 26, 0), lk=0., lh=(.16, -.22, .14), rh=(-.18, -.24, .12), lg=.4, rg=.4)
    C['wall'] = dict(keys=[(0, w), (.10, add(w, hip=(0, -.03, .02))), (.34, w2), (.62, add(w2, hip=(.03, 0, .03), hr=(0, 0, -6))), (1.05, st)], root=[Z, (.1, 0, 0, 0), (.62, 0, .35, 0)], cancel=.85)
    dz = P(st, hip=(.03, .80, 0), hr=(-14, 12, 7), sp=(4, 14, 5), hd=(12, 22, 12), lk=0., lh=(.16, -.26, .08), rh=(-.17, -.24, .06), le=(.8, -.2, -1), re=(-.8, -.2, -1), lg=.3, rg=.3); C['dizzy'] = dict(keys=[(0, dz), (.45, P(dz, hip=(0, .79, .03), hr=(-10, 18, 0), hd=(0, 30, 0))), (.9, P(dz, hip=(-.04, .80, 0), hr=(-18, 10, -7), hd=(-14, 20, -12))), (1.35, P(dz, hip=(0, .79, -.03), hr=(-12, 6, 0), hd=(0, 8, 0))), (1.8, dz)], loop=True)
    # ---- grapple
    C['grabTry'] = dict(keys=[(0, st), (.10, P(g0, hip=(0, .82, -.02), lh=(.22, .02, .18), rh=(-.22, .02, .18), lg=0., rg=0.)), (.20, g0), (.28, add(g0, hip=(0, -.01, .03))), (.60, st)], hits=[hit(.19, 0, 1.15, 'grab', 'grab', 0)], root=[Z, (.2, 0, .22, 0)], cancel=.5)
    C['hold'] = dict(keys=[(0, g0), (.5, add(g0, hip=(.02, -.015, -.01), hr=(4, 2, 0))), (1.0, add(g0, hip=(-.02, 0, 0), hr=(-4, 0, 0))), (1.5, g0)], loop=True); C['held'] = dict(keys=[(0, h0), (.5, add(h0, hip=(-.02, -.01, .01), hr=(5, 2, 2))), (1.0, add(h0, hip=(.02, 0, 0), hr=(-5, -2, -2))), (1.5, h0)], loop=True)
    gs = P(g0, hip=(-.03, .80, .02), hr=(-30, 10, 0), sp=(-12, 10, 0), rh=(-.14, -.24, -.06), rg=1.); C['holdHit'] = dict(keys=[(0, g0), (.11, gs), (.21, P(g0, hip=(.02, .80, .16), hr=(30, 16, 0), sp=(14, 10, 0), rh=W(.0, 1.12, .52), re=(-1, -.3, -.4), rg=1., rt=20., rfr=(0, 42))), (.50, g0)], hits=[hit(.19, 6, 2, 'heldHit', 'punch', 0)], cancel=.34)
    C['heldHit'] = dict(keys=[(0, h0), (.06, P(h0, hip=(0, .80, -.12), hr=(0, 30, 0), sp=(0, 34, 0), hd=(0, 34, 0))), (.34, h0)], cancel=.3)
    C['shove'] = dict(keys=[(0, g0), (.16, P(g0, hip=(0, .80, -.04), hr=(46, 4, 0), sp=(10, 6, 0))), (.34, P(g0, hip=(0, .84, .16), hr=(-30, 18, 0), sp=(-14, 12, 0), lh=(.12, .0, .37), rh=(-.10, .0, .37), lg=0., rg=0., lf=(.13, 0, .30), rfr=(-10, 44))), (.70, st)], hits=[hit(.28, 3, 2, 'shoved', 'grab', 0)], cancel=.5)
    cl = P(LIE, hip=(0, -.55, -.28), hr=(0, 10, 0), sp=(0, 10, 0), hd=(0, 0, 0), lk=.6, lh=W(.18, .06, .12), rh=W(-.18, .06, .12), lf=(.08, -1.1, -.26), rf=(-.08, -1.0, -.22), lfr=(0, 30), rfr=(0, 30), lg=.2, rg=.2); C['climb'] = dict(keys=[(0, cl), (.40, P(cl, hip=(0, .30, -.12), hr=(0, 40, 0), sp=(0, 20, 0), lf=(.12, -.30, -.16), rf=(-.12, .02, .10), rfr=(0, 10))), (.70, P(cr, lh=(.16, -.16, .22), rh=(-.16, -.16, .2))), (1.0, st)], cancel=.95)
    # ---- street weapons (bat, crowbar, pipe, sign, bottle) ride in the right fist; while armed the game plays these instead of light / heavy
    w1 = P(st, hip=(-.03, .85, -.03), hr=(-44, 4, 0), sp=(-36, 2, 0), rh=(-.42, .26, -.02), re=(-1, .4, -.5), rt=60., rg=1., lh=(.14, .04, .20), rfr=(-46, 10))      # forehand: cocked behind the right shoulder
    c1 = P(st, hip=(.03, .845, .12), hr=(42, 8, 0), sp=(34, 4, 0), rh=W(.06, 1.30, .58), re=(-1, .1, -.3), rt=30., rg=1., lh=(.10, .06, .12), lf=(.12, 0, .24), rfr=(12, 44))
    f1 = P(st, hip=(.04, .83, .12), hr=(64, 10, 0), sp=(46, 6, 0), rh=(.26, .02, .12), re=(-1, -.3, -.2), rt=10., rg=1., lf=(.12, 0, .24), rfr=(22, 46))
    C['wpn1'] = dict(keys=[(0, st), (.14, w1), (.24, c1), (.32, f1), (.62, st)], hits=[hit(.23, 6, 1.15, 'head', 'punch', .2, want=1.0)], cancel=.40, root=[Z, (.24, 0, .12, 0)])
    w2 = P(st, hip=(.03, .85, -.02), hr=(40, 4, 0), sp=(34, 2, 0), rh=(.22, .24, .04), re=(-.3, .6, -.9), rt=-40., rg=1., lh=(.16, 0, .16), rfr=(10, 40))           # backhand: back across from the left shoulder
    c2 = P(st, hip=(-.02, .845, .10), hr=(-30, 6, 0), sp=(-26, 4, 0), rh=W(-.08, 1.28, .58), re=(-1, .3, .3), rt=-60., rg=1., lh=(.12, .06, .16), lf=(.12, 0, .22), rfr=(-40, 20))
    f2 = P(st, hip=(-.03, .84, .08), hr=(-50, 6, 0), sp=(-38, 4, 0), rh=(-.40, .08, .10), re=(-1, 0, .2), rt=-60., rg=1., lf=(.12, 0, .22), rfr=(-46, 20))
    C['wpn2'] = dict(keys=[(0, st), (.10, w2), (.22, c2), (.30, f2), (.60, st)], hits=[hit(.21, 6, 1.15, 'headL', 'punch', .2, want=1.0)], cancel=.40, root=[Z, (.22, 0, .10, 0)])
    o0, o1, o2 = S['over']                                                       # one-hand chop down to finish the string
    C['wpn3'] = dict(keys=[(0, st), (.20, P(o0, rh=(-.16, .42, -.12), rg=1.)), (.32, P(o1, rh=W(.04, 1.25, .62), rg=1.)), (.42, P(o2, rh=(.10, -.24, .30), rg=1.)), (.80, st)], hits=[hit(.31, 9, 1.2, 'stagger', 'heavy', .4, want=1.0)], cancel=.62, root=[Z, (.32, 0, .22, 0)])
    x0, x1, x2 = S['axeh']                                                       # both hands over the head, then down through the target
    C['wpnH'] = dict(keys=[(0, st), (.30, P(x0, rg=1., lg=1.)), (.38, add(x0, hip=(0, .01, -.02))), (.50, P(x1, rh=W(-.02, 1.20, .62), lh=W(.06, 1.18, .56), rg=1.)), (.60, P(x2, rg=1.)), (1.0, st)], hits=[hit(.49, 14, 1.25, 'knockdown', 'heavy', .5, want=1.05)], cancel=.86, root=[Z, (.38, 0, 0, 0), (.50, 0, .38, 0)])
    C['wThrow'] = dict(keys=[(0, st), (.18, P(o0, rh=(-.20, .40, -.20), rg=1.)), (.30, P(o1, rh=W(0, 1.5, .6), rg=0.)), (.40, o2), (.70, st)], hits=[hit(.29, 0, .01, 'release', 'throw', 0)], cancel=.5, root=[Z, (.3, 0, .15, 0)])
    pk = P(st, hip=(0, .52, -.02), hr=(-10, 40, 0), sp=(0, 34, 0), hd=(0, 20, 0), rh=W(-.12, .10, .40), re=(-1, 0, -.4), rg=0., lh=(.16, -.10, .24), lf=(.13, 0, .26), rf=(-.13, 0, -.20), rfr=(-20, 30))   # squat, right hand to the floor
    C['pickup'] = dict(keys=[(0, st), (.22, pk), (.30, P(pk, rg=1.)), (.62, st)], hits=[hit(.27, 0, .01, 'pickup', 'grab', 0)], cancel=.5)
    return C

# ------------------------------------------------------------------ shared basic attacks (every fighter, for now)
def basics(st):
    """light string, heavy and running attack, the same for the whole cast. Authored here from scratch;
    the feel (snap kick off the lead leg, skip-in roundhouse, spinning heel kick, flying side kick) was studied from
    martial-arts reference footage, no recorded motion is used. The string the game plays: light1 -> light2 -> light4."""
    Z = (0, 0, 0, 0); C = {}
    # light1  Snap Jab: lead hand straight out on a shuffle step, snapped straight back
    b = P(st, hip=(.01, .84, .11), hr=(-46, 6, 0), sp=(-12, 5, 0), hd=(0, -4, 0), lh=W(.0, 1.40, .64), le=(.7, -.8, 0), lt=85., lg=1., rh=(-.07, .12, .18), lf=(.10, 0, .32), rfr=(-40, 22))
    C['light1'] = dict(keys=[(0, st), (.05, add(st, hip=(0, -.02, -.02), hr=(6, 0, 0), lh=(0, -.01, -.04))), (.12, b),
                             (.19, P(st, hip=(0, .85, .07), hr=(-30, 6, 0), lh=(.12, .06, .26), lf=(.10, 0, .26))), (.40, st)],
                       hits=[hit(.12, 4, 1.02, 'head', 'punch', .12)], cancel=.22, root=[Z, (.12, 0, .16, 0), (.40, 0, .20, 0)])
    # light2  Lead Snap Kick: the front knee comes up and the shin whips into the ribs, the back foot pivots
    ch2 = P(st, hip=(-.02, .88, .0), hr=(-20, 2, 0), sp=(10, 2, 0), lf=(.06, .42, .20), lfr=(-30, 40), lk_=(.8, .5, .4), rf=(-.10, 0, -.12), rfr=(-70, 10), lh=(.10, .08, .20), rh=(-.08, .12, .20))
    k2 = P(st, hip=(-.05, .88, .06), hr=(-72, 2, 28), sp=(30, 4, -14), lf=(-.02, 1.00, .66), lfr=(-84, 48), lk_=(.9, .8, .2), rf=(-.08, 0, -.10), rfr=(-104, 14), lh=(.26, -.16, .02), rh=(-.06, .12, .18))
    C['light2'] = dict(keys=[(0, st), (.10, ch2), (.18, k2), (.27, P(ch2, hip=(-.02, .87, .03), hr=(-30, 2, 8), sp=(14, 2, 0), lf=(.08, .40, .24))), (.55, st)],
                       hits=[hit(.18, 6, 1.15, 'body', 'kick', .2)], cancel=.34, root=[Z, (.18, 0, .12, 0)])
    # light3  Straight Right (spare: the game's string skips it for now)
    C['light3'] = dict(keys=[(0, st), (.07, add(st, hr=(-10, 0, 0), sp=(-6, 0, 0), rh=(-.02, -.02, -.05), hip=(0, -.015, -.02))),
                             (.15, P(st, hip=(.02, .84, .13), hr=(30, 8, 0), sp=(20, 6, -3), rh=W(.02, 1.38, .68), re=(-.7, -.8, 0), rt=85., rg=1., lh=(.08, .10, .14), lf=(.11, 0, .28), rfr=(-6, 46))),
                             (.22, P(st, hip=(.01, .85, .09), hr=(12, 6, 0), rh=(-.06, .10, .28), lf=(.11, 0, .24), rfr=(-20, 30))), (.46, st)],
                       hits=[hit(.15, 5, 1.06, 'headL', 'punch', .15)], cancel=.27, root=[Z, (.15, 0, .14, 0)])
    # light4  Skip Roundhouse: a hop forward, the back leg chambers and swings through head height, the finisher of the string
    k4 = P(st, hip=(.05, .91, .12), hr=(82, 2, -32), sp=(-36, 4, 14), hd=(0, 0, 0), lf=(.08, 0, .24), lfr=(108, 14), rf=(.04, 1.40, .74), rfr=(86, 50), rk_=(-.9, .9, .2), lh=(.08, .12, .20), rh=(-.30, -.16, .0))
    C['light4'] = dict(keys=[(0, st),
                             (.12, P(st, hip=(.02, .93, .04), hr=(10, 4, 0), sp=(-6, 4, 0), lf=(.08, .10, .24), lfr=(20, 10), rf=(-.10, .04, -.04), rfr=(-20, 30), lh=(.10, .10, .20), rh=(-.10, .12, .18))),
                             (.22, P(st, hip=(.04, .90, .06), hr=(30, 4, -8), sp=(-16, 4, 4), lf=(.08, 0, .24), lfr=(60, 10), rf=(-.20, .55, .14), rfr=(40, 44), rk_=(-.9, .6, .3), lh=(.10, .10, .20), rh=(-.12, .06, .18))),
                             (.32, k4),
                             (.42, P(k4, hr=(110, 2, -24), sp=(-40, 4, 10), lfr=(130, 14), rf=(.34, 1.10, .50), rfr=(110, 40), rk_=(-.8, .8, .2))),
                             (.58, P(st, hip=(.02, .86, .10), hr=(20, 4, 0), sp=(-8, 4, 0), lf=(.10, 0, .24), lfr=(30, 4), rf=(-.12, .30, .06), rfr=(0, 30), rk_=(-.6, .6, .4))), (.90, st)],
                       hits=[hit(.32, 11, 1.2, 'spinout', 'kick', .35)], cancel=.66, root=[Z, (.12, 0, .22, 0), (.32, 0, .32, 0)])
    # heavy  Spinning Heel Kick: the root turns a full circle (right shoulder away first), the heel sweeps through as the face comes round
    kh = P(st, hip=(.04, .91, .06), hr=(70, 2, -30), sp=(-30, 4, 14), lf=(.02, 0, .02), lfr=(100, 14), rf=(.12, 1.32, .74), rfr=(90, 30), rk_=(-.9, .9, .2), lh=(.10, .10, .18), rh=(-.30, -.10, .0))
    C['heavy'] = dict(keys=[(0, st),
                            (.14, P(st, hip=(0, .84, .0), hr=(-30, 6, 0), sp=(-20, 4, 0), lf=(.04, 0, .06), lfr=(-20, 0), rf=(-.12, 0, -.16), lh=(.12, .10, .20), rh=(-.06, .10, .18))),
                            (.30, P(st, hip=(0, .88, 0), hr=(0, 10, 0), sp=(0, 10, 0), lf=(.02, 0, .02), lfr=(0, 10), rf=(-.14, .20, -.10), rfr=(0, 30), lh=(.14, .10, .18), rh=(-.14, .10, .18))),
                            (.38, P(st, hip=(.02, .90, 0), hr=(30, 4, -10), sp=(-10, 4, 4), lf=(.02, 0, .02), lfr=(30, 14), rf=(-.10, .70, .30), rfr=(40, 44), rk_=(-.9, .6, .3))),
                            (.46, kh), (.56, P(kh, rf=(-.36, 1.05, .44), hr=(40, 2, -24))),
                            (.74, P(st, hip=(0, .84, .06), hr=(-20, 6, 0), lf=(.08, 0, .18), rf=(-.12, 0, -.16))), (1.02, st)],
                      hits=[hit(.46, 15, 1.3, 'knockdown', 'kick', .5)], cancel=.86,
                      root=[Z, (.14, 0, .02, 8), (.30, 0, .12, -180), (.38, 0, .22, -265), (.46, 0, .30, -350), (.56, 0, .34, -385), (.74, 0, .36, -360), (1.02, 0, .36, -360)])
    # runAtk  Flying Side Kick: off the run, both feet leave the floor, the right heel drives straight through
    C['runAtk'] = dict(keys=[(0, st),
                             (.12, P(st, hip=(0, .80, .04), hr=(20, 8, 0), sp=(-6, 8, 0), lf=(.08, 0, .20), rf=(-.10, .10, -.20), rfr=(-20, 30), lh=(.14, .04, .20), rh=(-.10, .08, .20))),
                             (.24, P(st, hip=(0, 1.14, .06), hr=(70, 4, 0), sp=(-20, 4, 0), lf=(.06, .62, .08), lfr=(70, 30), lk_=(.5, .6, .6), rf=(-.04, .86, .30), rfr=(80, 10), rk_=(-.6, .6, 0), lh=(.10, .10, .18), rh=(-.08, .06, .16))),
                             (.34, P(st, hip=(0, 1.14, .10), hr=(100, 2, -30), sp=(-40, 2, 16), lf=(.06, .66, .0), lfr=(100, 30), lk_=(.5, .6, .6), rf=(.0, 1.14, .92), rfr=(98, -12), rk_=(-.8, .4, 0), lh=(.06, .12, .16), rh=(-.26, -.12, .02))),
                             (.50, P(st, hip=(0, .78, .12), hr=(40, 6, 0), sp=(-10, 6, 0), lf=(.10, 0, .22), rf=(-.12, 0, -.14), lh=(.12, .06, .20), rh=(-.10, .08, .18))), (.88, st)],
                       hits=[hit(.34, 14, 1.35, 'launch', 'kick', .45)], cancel=.78, root=[Z, (.12, 0, .25, 0), (.34, 0, 1.15, 0), (.50, 0, 1.40, 0)])
    return C

# ------------------------------------------------------------------ what makes every fighter different
def uniq(who, st):
    S = strikes(st); C = {}; Z = (0, 0, 0, 0)
    def light(n, t, w, h, c, root=.14, end=.26): return dict(keys=seq(st, [(n, t, w)], end, S), hits=[h], cancel=c, root=[Z, (t, 0, root, 0)])
    if who == 'Kristin':
        C.update(light1=light('jab', .13, .09, hit(.12, 4, 1.02), .22), light2=light('cross', .15, .10, hit(.14, 5, 1.05, 'headL'), .26), light3=light('lhook', .18, .12, hit(.17, 6, .98, 'head', 'punch', .2), .32), light4=light('over', .28, .18, hit(.27, 10, 1.08, 'stagger', 'heavy', .4), .60, .26, .34),
                 heavy=dict(keys=[(0, st), (.22, S['over'][0]), (.30, add(S['over'][0], hip=(-.01, -.02, -.02), hr=(-6, 0, 0))), (.44, S['over'][1]), (.53, S['over'][2]), (.92, st)], hits=[hit(.42, 15, 1.2, 'knockdown', 'heavy', .5)], cancel=.80, root=[Z, (.28, 0, 0, 0), (.44, 0, .42, 0)]),
                 runAtk=dict(keys=[(0, st), (.16, P(S['over'][0], hip=(0, .98, .0), lf=(.08, .30, .10), rf=(-.10, .12, -.30))), (.32, P(S['over'][1], hip=(0, .96, .14), rf=(-.12, .34, -.34), lf=(.10, .12, .24))), (.48, S['over'][2]), (.90, st)], hits=[hit(.31, 14, 1.25, 'launch', 'heavy', .4)], root=[Z, (.36, 0, 1.15, 0), (.55, 0, 1.35, 0)], cancel=.80),
                 # Dirty Rush: shoulder dash, body shot, elbow
                 skill=dict(keys=[(0, st), (.14, S['shoulder'][0]), (.34, S['shoulder'][1]), (.46, S['body'][0]), (.58, S['body'][1]), (.72, S['elbow'][0]), (.86, S['elbow'][1]), (1.22, st)], hits=[hit(.32, 7, 1.15, 'body', 'heavy', .2), hit(.57, 6, 1.1, 'body'), hit(.85, 12, 1.15, 'spinout', 'heavy', .5)], root=[Z, (.12, 0, 0, 0), (.36, 0, 1.25, 0), (.58, 0, 1.40, 0), (.86, 0, 1.65, 0)], cancel=1.1))
        win = P(STAND, rh=(-.16, .30, .18), re=(-1, -.6, .2), rt=-60., rg=1., sp=(0, -6, 0), hd=(0, -8, 0)); intro = P(STAND, lh=(.02, -.04, .24), rh=(-.02, -.02, .20), lg=.2, rg=1., le=(1, -.5, 0), re=(-1, -.5, 0), hd=(0, 8, 0))
    if who == 'Sherlyn':
        C.update(light1=light('chop', .16, .11, hit(.15, 5, 1.0), .27), light2=light('palm', .17, .11, hit(.16, 6, 1.05, 'headL', 'punch', .2), .30), light3=light('elbow', .20, .13, hit(.19, 8, .98, 'head', 'heavy', .2), .38), light4=light('axeh', .34, .20, hit(.33, 12, 1.05, 'knockdown', 'heavy', .2), .70, .22, .36),
                 heavy=dict(keys=[(0, st), (.20, S['shoulder'][0]), (.42, S['shoulder'][1]), (.55, add(S['shoulder'][1], hip=(0, .02, .02))), (.95, st)], hits=[hit(.40, 15, 1.2, 'launch', 'heavy', .4)], root=[Z, (.22, 0, 0, 0), (.44, 0, .75, 0)], cancel=.84))
        la = P(st, hip=(0, .84, .12), hr=(-26, 8, 0), sp=(-24, 2, 0), rh=(-.40, .02, .04), re=(-1, -.2, -.2), rg=1., rt=40.); lb = P(st, hip=(0, .82, .22), hr=(34, 16, 0), sp=(30, 6, 0), rh=W(.02, 1.33, .52), re=(-1, .1, -.3), rt=40., lh=(.18, -.14, .02), lf=(.14, 0, .40), rf=(-.12, 0, -.20), rfr=(0, 46)); lc = P(lb, hr=(60, 24, 0), sp=(40, 14, 0), rh=(.16, -.04, .26))
        run1 = P(la, lf=(.12, .16, .34), rf=(-.12, 0, -.26), rfr=(-8, 46)); run2 = P(la, rf=(-.12, .18, .30), lf=(.12, 0, -.22), lfr=(4, 46), rfr=(-6, 0))
        # Lariat: armoured charge
        C['skill'] = dict(keys=[(0, st), (.14, add(la, hip=(0, -.06, -.14))), (.28, run1), (.42, run2), (.58, lb), (.70, lc), (1.15, st)], hits=[hit(.56, 22, 1.2, 'spinout', 'heavy', .5)], root=[Z, (.14, 0, -.10, 0), (.60, 0, 1.55, 0), (.75, 0, 1.75, 0)], cancel=1.0, armor=(.1, .6))
        C['runAtk'] = dict(keys=[(0, st), (.12, la), (.28, lb), (.40, lc), (.85, st)], hits=[hit(.26, 13, 1.2, 'launch', 'heavy', .3)], root=[Z, (.30, 0, .95, 0), (.45, 0, 1.15, 0)], cancel=.72)
        win = P(STAND, lh=(.26, .12, .10), rh=(-.26, .12, .10), le=(1, -.7, 0), re=(-1, -.7, 0), lt=-60., rt=-60., lg=1., rg=1., sp=(0, -8, 0)); intro = P(STAND, lh=(-.02, -.06, .22), rh=(.03, -.03, .26), le=(1, -.3, 0), re=(-1, -.3, 0), lg=.2, rg=1., hd=(10, 4, 8))
    if who == 'Brittany':
        C.update(light1=light('jab', .13, .09, hit(.12, 4, 1.02), .22), light2=light('low', .20, .13, hit(.18, 6, 1.10, 'low', 'kick'), .34, .10), light3=light('front', .26, .16, hit(.24, 7, 1.22, 'body', 'kick', .25), .44, .12), light4=light('round', .34, .20, hit(.32, 12, 1.14, 'spinout', 'kick', .3), .66, .16, .36),
                 heavy=dict(keys=[(0, st), (.24, S['side'][0]), (.42, S['side'][1]), (.52, add(S['side'][1], hip=(0, 0, .01))), (.68, S['side'][2]), (.98, st)], hits=[hit(.40, 15, 1.32, 'launch', 'kick', .5)], root=[Z, (.2, 0, .05, 0), (.42, 0, .40, 0)], cancel=.84))
        C['runAtk'] = dict(keys=[(0, st), (.16, P(S['side'][0], hip=(0, 1.10, .0), lf=(.06, .36, -.10))), (.34, P(S['side'][1], hip=(0, 1.16, .08), rf=(0, 1.16, .84), lf=(.04, .62, .0), lfr=(90, 40), lk_=(.2, .5, .6))), (.56, P(S['side'][2], hip=(0, .84, .04))), (.90, st)], hits=[hit(.32, 15, 1.35, 'launch', 'kick', .4)], root=[Z, (.42, 0, 1.4, 0), (.6, 0, 1.6, 0)], cancel=.80)
        # Hurricane Kick: the root itself turns, so the spin stays clean
        sp1 = P(st, hip=(0, .86, .0), hr=(10, 4, 0), sp=(30, 4, 0), lh=(.10, .02, .16), rh=(-.08, .04, .16))
        C['skill'] = dict(keys=[(0, st), (.16, sp1), (.34, P(S['round'][0], hip=(.04, .89, 0))), (.50, S['round'][1]), (.62, S['round'][2]), (.78, S['round'][0]), (.94, S['round'][1]), (1.04, S['round'][2]), (1.45, st)], hits=[hit(.48, 8, 1.2, 'headL', 'kick', .2), hit(.92, 15, 1.3, 'spinout', 'kick', .6)], root=[Z, (.30, 0, .25, 0), (.50, 0, .55, 0), (.62, 0, .62, 90), (.80, 0, .75, 290), (.94, 0, .95, 360), (1.1, 0, 1.0, 360)], cancel=1.3)
        win = P(STAND, hip=(.05, .94, 0), hr=(-14, 0, 5), lh=(.15, -.20, .04), le=(1, 0, -.6), rh=(-.10, .12, .16), re=(-1, -.5, 0), rg=.3, hd=(10, 2, -6)); intro = P(st, rf=(-.02, .55, .34), rfr=(0, 20), hip=(.04, .91, 0), lf=(.07, 0, .06), hr=(0, 0, 0))
    if who == 'Ruth':
        C.update(light1=light('jab', .11, .07, hit(.10, 3, 1.04), .17, .16, .22), light2=light('cross', .13, .08, hit(.12, 5, 1.08, 'headL'), .21, .16, .22), light3=light('body', .16, .10, hit(.15, 6, 1.0, 'body'), .25, .14, .24), light4=light('upper', .24, .15, hit(.22, 11, .98, 'launch', 'heavy', .2), .56, .18, .34),
                 heavy=dict(keys=[(0, st), (.18, S['rhook'][0]), (.34, S['rhook'][1]), (.43, S['rhook'][2]), (.80, st)], hits=[hit(.32, 14, 1.1, 'spinout', 'heavy', .4)], root=[Z, (.16, 0, 0, 0), (.34, 0, .36, 0)], cancel=.64),
                 runAtk=dict(keys=[(0, st), (.14, S['cross'][0]), (.28, S['cross'][1]), (.36, add(S['cross'][1], hip=(0, -.01, .02))), (.72, st)], hits=[hit(.26, 13, 1.25, 'knockdown', 'heavy', .4)], root=[Z, (.30, 0, 1.05, 0)], cancel=.56))
        dk = P(st, hip=(.15, .68, .04), hr=(-10, 22, -16), sp=(0, 18, -8), hd=(0, 0, -6), lf=(.18, 0, .16), rf=(-.10, 0, -.18)); dk2 = P(st, hip=(-.13, .68, .08), hr=(-30, 22, 16), sp=(0, 18, 8), hd=(0, 0, 6), lf=(.10, 0, .18), rf=(-.20, 0, -.16))
        # Ghost Step: weaves under anything, then liver shot + hook that leaves the opponent dizzy
        C['skill'] = dict(keys=[(0, st), (.14, dk), (.30, dk2), (.42, S['body'][0]), (.54, S['body'][1]), (.68, S['rhook'][0]), (.80, S['rhook'][1]), (.88, S['rhook'][2]), (1.22, st)], hits=[hit(.53, 9, 1.1, 'body', 'heavy', .05), hit(.79, 14, 1.12, 'dizzy', 'heavy', .2)], root=[Z, (.15, .22, .25, 0), (.32, -.10, .60, 0), (.54, 0, .80, 0), (.80, 0, .95, 0)], cancel=1.05, iframes=(0, .42))
        win = P(STAND, lh=(.17, .34, .10), rh=(-.17, .34, .10), le=(1, -.3, 0), re=(-1, -.3, 0), sp=(0, -10, 0), hd=(0, -10, 0), lg=1., rg=1.); intro = P(STAND, hip=(0, .93, 0), lh=(.05, .02, .22), rh=(-.05, .02, .22), le=(1, -.6, 0), re=(-1, -.6, 0), lg=1., rg=1., lt=0., rt=0., hd=(0, 10, 0))
    if who == 'Jini':
        pf = puff(st); bk = P(pf, hd=(0, -16, 0), lk=.5, sp=(2, -6, 0)); ex = lambda p: P(p, rh=(-.15, -.02, .14), re=(-1, -.4, -.3), rt=40., rw=0.)          # drag, then breathe out with the head back
        burn = (add(st, hr=(-14, 0, 0), sp=(-10, 0, 0), rh=(.04, .10, -.04)), P(st, hip=(.02, .86, .11), hr=(22, 6, 0), sp=(18, 4, -3), rh=W(.0, 1.42, .60), re=(-.7, -.8, 0), rt=85., rw=-10., lh=(.10, .08, .17), lf=(.10, 0, .24), rfr=(-12, 40)), None)
        push = (P(st, hip=(.03, .90, .02), sp=(0, 6, 0), rf=(-.05, .42, .20), rfr=(0, 20), lf=(.08, 0, .12), lfr=(22, 0), rh=(-.18, -.04, .06)), P(st, hip=(.05, .89, .12), hr=(10, -16, 0), sp=(-4, 16, 0), rf=(.0, .72, .80), rfr=(4, -40), lf=(.08, 0, .12), lfr=(30, 0), lh=(.12, .04, .20), rh=(-.22, -.06, .04)), P(st, hip=(.04, .89, .08), sp=(0, 10, 0), rf=(-.04, .40, .34), rfr=(0, 10), lf=(.08, 0, .12), lfr=(22, 0)))
        S.update(burn=burn, push=push)
        C.update(light1=light('jab', .13, .09, hit(.12, 4, 1.02), .22), light2=light('low', .19, .12, hit(.18, 5, 1.10, 'low', 'kick'), .32, .10), light3=light('burn', .17, .11, hit(.16, 6, 1.02, 'headL', 'burn', .2, ember=1), .32), light4=light('push', .30, .18, hit(.29, 11, 1.24, 'knockdown', 'kick', .45), .64, .14, .36),
                 # Smoke Kick: a quick drag, smoke in the face, then the boot
                 heavy=dict(keys=[(0, st), (.14, pf), (.27, add(pf, hip=(0, .004, 0))), (.36, P(push[0], hd=(0, 8, 0), lk=.6, rh=(-.10, .02, .12), rt=60.)), (.50, push[1]), (.60, push[2]), (.98, st)], hits=[hit(.49, 15, 1.26, 'launch', 'kick', .5)], smoke=[.35], cancel=.86, root=[Z, (.30, 0, 0, 0), (.50, 0, .40, 0)]),
                 runAtk=dict(keys=[(0, st), (.14, P(st, hip=(0, .98, .0), lf=(.08, .25, .05), rf=(-.10, .10, -.28))), (.30, P(st, hip=(0, 1.08, .10), hr=(0, -8, 0), sp=(0, -6, 0), rf=(-.06, .78, .24), rfr=(0, 40), rk_=(0, .6, 1), lf=(.08, .30, -.10), lh=(.16, .10, .20))), (.48, P(st, hip=(0, .86, .08))), (.85, st)], hits=[hit(.29, 13, 1.22, 'launch', 'heavy', .35)], root=[Z, (.32, 0, 1.15, 0), (.5, 0, 1.3, 0)], cancel=.74))
        # Ash Flick: snaps the burning ash into the eyes from a step away; the opponent is left blind and dizzy
        ck = P(st, hr=(-42, 4, 0), sp=(-8, 2, 0), rh=(-.10, .10, .10), re=(-1, -.3, -.3), rw=55., rt=60.); fl = P(st, hip=(.02, .88, .06), hr=(12, 4, 0), sp=(12, 2, 0), hd=(0, -8, 0), rh=W(-.02, 1.38, .50), re=(-.9, -.5, 0), rw=-45., rt=80., lh=(.12, .02, .22))
        C['skill'] = dict(keys=[(0, st), (.12, pf), (.22, pf), (.34, ck), (.44, fl), (.52, P(fl, rw=-62.)), (.95, st)], hits=[hit(.43, 9, 2.35, 'dizzy', 'burn', .05, ember=2, want=1.75)], smoke=[.30], cancel=.80, root=[Z, (.30, 0, 0, 0), (.44, 0, .12, 0)])
        C['idle'] = dict(keys=[(0, st), (.8, add(st, hip=(0, -.008, 0), lh=(0, -.01, 0))), (1.5, pf), (2.2, add(pf, hip=(0, -.006, 0))), (2.55, ex(bk)), (3.1, add(st, hip=(0, -.008, 0))), (3.8, st)], loop=True, smoke=[2.5])
        sp = puff(STAND); win = P(ex(sp), hd=(0, -18, 0), lk=.4, lh=(.10, -.30, .10), le=(1, -.2, -.6), lg=.5); intro = sp
        C['win'] = dict(keys=[(0, st), (.35, STAND), (.75, sp), (1.3, add(sp, hip=(0, -.004, 0))), (1.65, win), (2.4, add(win, hip=(0, -.01, 0), sp=(0, 2, 0))), (2.9, sp), (3.4, sp), (3.8, win), (4.4, win)], hold=True, smoke=[1.6, 3.75])
        C['intro'] = dict(keys=[(0, STAND), (.35, STAND), (.70, intro), (1.10, add(intro, hip=(0, -.004, 0))), (1.35, P(ex(intro), hd=(0, -14, 0))), (1.9, st)], smoke=[1.3])
    if who == 'Tifa':
        kw = P(st, hip=(.03, .88, .0), hr=(-10, 0, 0), sp=(-6, -6, 0), lh=(.12, .16, .30), rh=(-.12, .16, .30), le=(1, -.4, 0), re=(-1, -.4, 0), lg=.6, rg=.6, rf=(-.08, .10, -.10))
        ks = P(st, hip=(.04, .90, .14), hr=(12, -6, 0), sp=(0, 12, 0), hd=(0, 8, 0), lh=(.12, .06, .34), rh=(-.12, .06, .34), le=(1, -.4, 0), re=(-1, -.4, 0), lg=.6, rg=.6, rf=(-.03, .62, .36), rfr=(0, 45), rk_=(0, .6, 1), lf=(.09, 0, .10), lfr=(16, 6))
        S.update(knee=(kw, ks, None))
        C.update(light1=light('jab', .13, .09, hit(.12, 4, 1.02), .22), light2=light('cross', .15, .10, hit(.14, 5, 1.05, 'headL'), .26), light3=light('low', .19, .12, hit(.18, 6, 1.10, 'low', 'kick'), .32, .10), light4=light('front', .28, .17, hit(.27, 11, 1.22, 'knockdown', 'kick', .45), .62, .14, .36),
                 # Clinch Knee: grabs the collar and drives the knee up
                 heavy=dict(keys=[(0, st), (.20, kw), (.38, ks), (.48, add(ks, hip=(0, 0, .01))), (.85, st)], hits=[hit(.36, 15, 1.05, 'launch', 'heavy', .45)], root=[Z, (.18, 0, 0, 0), (.38, 0, .40, 0)], cancel=.78),
                 runAtk=dict(keys=[(0, st), (.14, P(st, hip=(0, .98, .0), lf=(.08, .25, .05), rf=(-.10, .10, -.28))), (.30, P(st, hip=(0, 1.08, .10), hr=(0, -8, 0), sp=(0, -6, 0), rf=(-.06, .78, .24), rfr=(0, 40), rk_=(0, .6, 1), lf=(.08, .30, -.10), lh=(.16, .10, .20))), (.48, P(st, hip=(0, .86, .08))), (.85, st)], hits=[hit(.29, 13, 1.22, 'launch', 'kick', .35)], root=[Z, (.32, 0, 1.15, 0), (.5, 0, 1.3, 0)], cancel=.74),
                 # Black Boot: elbow on the way in, knee, then the boot to the chest
                 skill=dict(keys=[(0, st), (.14, S['elbow'][0]), (.30, S['elbow'][1]), (.44, kw), (.58, ks), (.72, S['front'][0]), (.88, S['front'][1]), (.98, S['front'][2]), (1.3, st)], hits=[hit(.29, 7, 1.15, 'head', 'heavy', .15), hit(.57, 7, 1.1, 'body', 'kick', .1), hit(.87, 13, 1.25, 'knockdown', 'kick', .5)], root=[Z, (.12, 0, 0, 0), (.30, 0, 1.1, 0), (.58, 0, 1.3, 0), (.88, 0, 1.55, 0)], cancel=1.15))
        win = P(STAND, hip=(.04, .945, 0), lh=(.20, -.12, .02), le=(1, -.2, -.4), rh=(-.13, .19, .03), re=(-1, .5, .1), rg=.4, lg=.6, hd=(-8, -6, 6)); intro = P(STAND, lh=(-.07, -.05, .17), rh=(.07, -.03, .19), le=(1, -.6, 0), re=(-1, -.6, 0), lg=.3, rg=.3, hd=(0, -6, 0))
    if who == 'Nina':
        cr = P(st, hip=(0, .54, -.06), hr=(-30, 30, 0), sp=(0, 24, 0), hd=(0, -10, 0), lh=(.22, -.30, .12), rh=(-.20, -.30, .14), lg=.2, rg=.2, lf=(.17, 0, .10), lfr=(30, 0), rf=(-.22, 0, -.12))
        swA = P(cr, rf=(-.46, .04, .12), rfr=(-80, 0)); swB = P(cr, hr=(26, 30, 0), sp=(10, 24, 0), rf=(.06, .04, .62), rfr=(12, 0))
        S.update(sweep=(cr, swB, None))
        C.update(light1=light('palm', .16, .11, hit(.15, 4, 1.04), .26), light2=light('low', .19, .12, hit(.18, 6, 1.10, 'low', 'kick'), .32, .10), light3=light('front', .25, .15, hit(.24, 8, 1.22, 'body', 'kick', .25), .42, .12), light4=light('side', .34, .20, hit(.33, 12, 1.30, 'knockdown', 'kick', .45), .66, .14, .36),
                 # Rasteira: drops into a crouch and sweeps the legs out
                 heavy=dict(keys=[(0, st), (.16, cr), (.28, swA), (.42, swB), (.50, add(swB, hip=(0, 0, .01))), (.88, st)], hits=[hit(.40, 15, 1.28, 'knockdown', 'kick', .3)], root=[Z, (.16, 0, .05, 0), (.42, 0, .35, 0)], cancel=.76),
                 runAtk=dict(keys=[(0, st), (.16, P(S['side'][0], hip=(0, 1.10, .0), lf=(.06, .36, -.10))), (.34, P(S['side'][1], hip=(0, 1.16, .08), rf=(0, 1.16, .84), lf=(.04, .62, .0), lfr=(90, 40), lk_=(.2, .5, .6))), (.56, P(S['side'][2], hip=(0, .84, .04))), (.90, st)], hits=[hit(.32, 14, 1.35, 'launch', 'kick', .4)], root=[Z, (.42, 0, 1.4, 0), (.6, 0, 1.6, 0)], cancel=.80),
                 # Meia Lua: sweep low, then rise into a full spinning kick (the root turns, the spin stays clean)
                 skill=dict(keys=[(0, st), (.16, cr), (.28, swA), (.42, swB), (.62, P(S['round'][0], hip=(.04, .86, 0))), (.80, S['round'][0]), (.94, S['round'][1]), (1.04, S['round'][2]), (1.45, st)], hits=[hit(.40, 7, 1.15, 'low', 'kick', .1), hit(.92, 14, 1.3, 'spinout', 'kick', .6)], root=[Z, (.16, 0, .05, 0), (.42, 0, .25, 0), (.62, 0, .40, 0), (.80, 0, .55, 200), (.94, 0, .75, 360), (1.1, 0, .8, 360)], cancel=1.3))
        win = P(STAND, hip=(.04, .93, 0), lh=(.18, .30, .12), rh=(-.12, -.28, .08), le=(1, -.3, 0), re=(-1, -.2, -.6), hd=(0, -8, 0), lg=.5, rg=.5); intro = P(st, hip=(.05, .82, -.02), hr=(-10, 12, 0), lh=(.20, .10, .22), rh=(-.16, -.02, .16))
    if who == 'Cindy':
        kw = P(st, hip=(.03, .87, .0), hr=(-10, 0, 0), sp=(-6, -6, 0), lh=(.12, .16, .30), rh=(-.12, .16, .30), le=(1, -.4, 0), re=(-1, -.4, 0), lg=.6, rg=.6, rf=(-.08, .10, -.10))
        ks = P(st, hip=(.04, .89, .14), hr=(12, -6, 0), sp=(0, 12, 0), hd=(0, 8, 0), lh=(.12, .06, .34), rh=(-.12, .06, .34), le=(1, -.4, 0), re=(-1, -.4, 0), lg=.6, rg=.6, rf=(-.03, .62, .36), rfr=(0, 45), rk_=(0, .6, 1), lf=(.09, 0, .10), lfr=(16, 6))
        S.update(knee=(kw, ks, None))
        C.update(light1=light('jab', .13, .09, hit(.12, 4, 1.02), .22), light2=light('palm', .16, .10, hit(.15, 5, 1.05, 'headL', 'punch', .2), .27), light3=light('elbow', .19, .12, hit(.18, 7, .98, 'head', 'heavy', .2), .34), light4=light('front', .28, .17, hit(.27, 11, 1.22, 'knockdown', 'kick', .45), .62, .14, .36),
                 # Spinning Elbow: turns her back for a beat, the elbow comes round with the whole body (the root spins)
                 heavy=dict(keys=[(0, st), (.16, S['elbow'][0]), (.30, P(S['elbow'][0], hip=(.02, .84, .06), hr=(-70, 4, 0))), (.44, S['elbow'][1]), (.54, add(S['elbow'][1], hip=(0, 0, .01))), (.90, st)], hits=[hit(.42, 15, 1.12, 'spinout', 'heavy', .45)], root=[Z, (.16, 0, 0, 0), (.30, 0, .15, 180), (.44, 0, .40, 360)], cancel=.80),
                 runAtk=dict(keys=[(0, st), (.14, P(st, hip=(0, .98, .0), lf=(.08, .25, .05), rf=(-.10, .10, -.28))), (.30, P(st, hip=(0, 1.08, .10), hr=(0, -8, 0), sp=(0, -6, 0), rf=(-.06, .78, .24), rfr=(0, 40), rk_=(0, .6, 1), lf=(.08, .30, -.10), lh=(.16, .10, .20))), (.48, P(st, hip=(0, .86, .08))), (.85, st)], hits=[hit(.29, 13, 1.22, 'launch', 'heavy', .35)], root=[Z, (.32, 0, 1.15, 0), (.5, 0, 1.3, 0)], cancel=.74),
                 # Red Line: palm to the nose, elbow, knee to the body, then the boot drives her through
                 skill=dict(keys=[(0, st), (.12, S['palm'][0]), (.24, S['palm'][1]), (.36, S['elbow'][0]), (.48, S['elbow'][1]), (.60, kw), (.72, ks), (.86, S['front'][0]), (1.00, S['front'][1]), (1.10, S['front'][2]), (1.42, st)], hits=[hit(.23, 5, 1.1, 'headL', 'punch', .1), hit(.47, 6, 1.1, 'head', 'heavy', .1), hit(.71, 6, 1.05, 'body', 'kick', .1), hit(.99, 12, 1.25, 'knockdown', 'kick', .5)], root=[Z, (.12, 0, 0, 0), (.24, 0, .55, 0), (.48, 0, .75, 0), (.72, 0, .95, 0), (1.00, 0, 1.2, 0)], cancel=1.25))
        win = P(STAND, hip=(.04, .945, 0), lh=(.14, -.10, .00), le=(1, .3, -.6), lg=.5, rh=(-.16, .28, .16), re=(-1, -.6, .2), rt=-60., rg=1., hd=(-6, -6, 4)); intro = P(STAND, lh=(.07, .0, .15), rh=(-.07, .0, .15), le=(1, -.7, 0), re=(-1, -.7, 0), lg=.9, rg=.9, hd=(0, 6, 0))      # intro: both hands on the jacket collar
    if who == 'Roxxane':
        kw = P(st, hip=(.03, .87, .0), hr=(-10, 0, 0), sp=(-6, -6, 0), lh=(.12, .20, .32), rh=(-.12, .20, .32), le=(1, -.3, 0), re=(-1, -.3, 0), lg=.6, rg=.6, rf=(-.08, .10, -.10))       # clinch: hands behind the neck
        ks = P(st, hip=(.04, .89, .14), hr=(12, -6, 0), sp=(0, 12, 0), hd=(0, 8, 0), lh=(.12, .12, .36), rh=(-.12, .12, .36), le=(1, -.3, 0), re=(-1, -.3, 0), lg=.6, rg=.6, rf=(-.03, .62, .36), rfr=(0, 45), rk_=(0, .6, 1), lf=(.09, 0, .10), lfr=(16, 6))
        S.update(knee=(kw, ks, None))
        C.update(light1=light('jab', .13, .09, hit(.12, 4, 1.02), .22), light2=light('cross', .16, .10, hit(.15, 5, 1.05), .27), light3=light('elbow', .19, .12, hit(.18, 7, .98, 'head', 'heavy', .2), .34), light4=light('round', .30, .18, hit(.29, 11, 1.28, 'knockdown', 'kick', .45), .64, .14, .36),
                 # Khao Loi: a step, a hop, the knee flies up into the chin
                 heavy=dict(keys=[(0, st), (.16, add(st, hip=(0, -.08, 0), hr=(0, 6, 0))), (.32, P(ks, hip=(.04, 1.00, .16), lf=(.08, .18, .0), lfr=(16, 6))), (.44, P(ks, hip=(.04, 1.04, .20), lf=(.08, .24, .02), lfr=(16, 6))), (.58, P(st, hip=(0, .84, .10))), (.92, st)], hits=[hit(.43, 15, 1.15, 'launch', 'heavy', .4)], root=[Z, (.16, 0, 0, 0), (.44, 0, .55, 0)], cancel=.80),
                 runAtk=dict(keys=[(0, st), (.14, P(st, hip=(0, .98, .0), lf=(.08, .25, .05), rf=(-.10, .10, -.28))), (.30, P(st, hip=(0, 1.08, .10), hr=(0, -8, 0), sp=(0, -6, 0), rf=(-.06, .78, .24), rfr=(0, 40), rk_=(0, .6, 1), lf=(.08, .30, -.10), lh=(.16, .10, .20))), (.48, P(st, hip=(0, .86, .08))), (.85, st)], hits=[hit(.29, 13, 1.22, 'launch', 'heavy', .35)], root=[Z, (.32, 0, 1.15, 0), (.5, 0, 1.3, 0)], cancel=.74),
                 # Eight Limbs: jab, cross, elbow, clinch knee, then the shin round kick
                 skill=dict(keys=[(0, st), (.12, S['jab'][0]), (.22, S['jab'][1]), (.32, S['cross'][0]), (.42, S['cross'][1]), (.54, S['elbow'][0]), (.66, S['elbow'][1]), (.78, kw), (.90, ks), (1.04, S['round'][0]), (1.18, S['round'][1]), (1.28, S['round'][2]), (1.62, st)],
                            hits=[hit(.21, 4, 1.05, 'head', 'punch', .1), hit(.41, 5, 1.08, 'headL', 'punch', .1), hit(.65, 6, 1.0, 'head', 'heavy', .1), hit(.89, 6, 1.05, 'body', 'kick', .1), hit(1.17, 12, 1.3, 'knockdown', 'kick', .5)], root=[Z, (.12, 0, 0, 0), (.22, 0, .4, 0), (.42, 0, .6, 0), (.66, 0, .8, 0), (.90, 0, .95, 0), (1.18, 0, 1.1, 0)], cancel=1.45))
        win = P(STAND, hip=(.04, .945, 0), lh=(.18, .34, .10), rh=(-.16, -.30, .06), le=(1, -.2, .2), re=(-1, -.2, -.6), lg=.9, rg=.4, hd=(0, -8, 0)); intro = P(STAND, lh=(.03, .10, .20), rh=(-.03, .10, .20), lg=0., rg=0., le=(1, -.7, 0), re=(-1, -.7, 0), hd=(0, 14, 0), sp=(0, 6, 0))      # intro: the wai, palms together, a small bow
    if who == 'Lee':
        C.update(light1=light('jab', .12, .08, hit(.11, 4, 1.02), .20), light2=light('cross', .15, .10, hit(.14, 6, 1.05, 'headL'), .27), light3=light('body', .19, .12, hit(.18, 7, .95, 'body', 'punch', .2), .34), light4=light('side', .30, .18, hit(.29, 11, 1.28, 'knockdown', 'kick', .45), .62, .14, .36),
                 # Mae Geri: a straight front kick through the middle
                 heavy=dict(keys=[(0, st), (.20, S['front'][0]), (.36, S['front'][1]), (.48, S['front'][2]), (.88, st)], hits=[hit(.35, 15, 1.3, 'knockdown', 'kick', .45)], root=[Z, (.20, 0, 0, 0), (.36, 0, .4, 0)], cancel=.80),
                 runAtk=dict(keys=[(0, st), (.16, P(S['shoulder'][0], hip=(0, .98, 0))), (.32, S['shoulder'][1]), (.50, add(S['shoulder'][1], hip=(0, 0, .01))), (.88, st)], hits=[hit(.31, 13, 1.2, 'launch', 'heavy', .4)], root=[Z, (.34, 0, 1.2, 0), (.55, 0, 1.4, 0)], cancel=.78),
                 # Tetsu Ken: straight punch, rising elbow, then the uppercut
                 skill=dict(keys=[(0, st), (.12, S['cross'][0]), (.24, S['cross'][1]), (.38, S['elbow'][0]), (.50, S['elbow'][1]), (.64, S['upper'][0]), (.78, S['upper'][1]), (.88, S['upper'][2]), (1.24, st)],
                            hits=[hit(.23, 6, 1.05, 'head', 'punch', .1), hit(.49, 7, 1.0, 'headL', 'heavy', .1), hit(.77, 12, 1.1, 'launch', 'heavy', .5)], root=[Z, (.12, 0, 0, 0), (.24, 0, .45, 0), (.50, 0, .7, 0), (.78, 0, .95, 0)], cancel=1.08))
        win = P(STAND, hip=(0, .945, 0), lh=(.17, -.36, .06), rh=(-.17, -.36, .06), le=(1, -.2, -.6), re=(-1, -.2, -.6), lg=1., rg=1., hd=(0, -8, 4), sp=(0, -6, 0))   # fists down, chest out, chin up: the banchou looks down on you
        intro = P(STAND, lh=(.03, -.02, .20), rh=(-.03, -.02, .20), le=(1, -.7, 0), re=(-1, -.7, 0), lg=.2, rg=1., hd=(0, 6, 0), sp=(0, 4, 0))                    # intro: fist into the open palm, glaring
    if who == 'Louisa':
        dp0 = add(st, hip=(0, -.03, -.04), hr=(4, 0, 0), lh=(.02, -.05, -.10), rh=(.02, -.05, -.06))
        dp1 = P(st, hip=(0, .84, .13), hr=(-4, 4, 0), sp=(-4, 12, 0), lh=W(.09, 1.27, .62), rh=W(-.07, 1.24, .62), le=(1, -.6, 0), re=(-1, -.6, 0), lt=80., rt=80., lg=0., rg=0., lf=(.10, 0, .30), rfr=(-20, 30))
        S.update(dpalm=(dp0, dp1, None))
        C.update(light1=light('jab', .12, .08, hit(.11, 4, 1.02), .20), light2=light('cross', .14, .09, hit(.13, 5, 1.05), .24), light3=light('palm', .17, .11, hit(.16, 6, 1.05, 'headL', 'punch', .2), .30), light4=light('side', .32, .19, hit(.31, 11, 1.28, 'knockdown', 'kick', .45), .64, .14, .36),
                 # Iron Palms: sinks, then both palms drive into the chest
                 heavy=dict(keys=[(0, st), (.18, dp0), (.36, dp1), (.46, add(dp1, hip=(0, 0, .01))), (.85, st)], hits=[hit(.35, 15, 1.12, 'launch', 'heavy', .5)], root=[Z, (.18, 0, 0, 0), (.36, 0, .45, 0)], cancel=.78),
                 runAtk=dict(keys=[(0, st), (.16, P(S['side'][0], hip=(0, 1.10, .0), lf=(.06, .36, -.10))), (.34, P(S['side'][1], hip=(0, 1.16, .08), rf=(0, 1.16, .84), lf=(.04, .62, .0), lfr=(90, 40), lk_=(.2, .5, .6))), (.56, P(S['side'][2], hip=(0, .84, .04))), (.90, st)], hits=[hit(.32, 14, 1.35, 'launch', 'kick', .4)], root=[Z, (.42, 0, 1.4, 0), (.6, 0, 1.6, 0)], cancel=.80),
                 # Thorn Chain: chain punches straight down the centre line, then the double palm
                 skill=dict(keys=[(0, st), (.10, S['jab'][0]), (.18, S['jab'][1]), (.26, S['cross'][1]), (.34, S['jab'][1]), (.42, S['cross'][1]), (.56, dp0), (.70, dp1), (.80, add(dp1, hip=(0, 0, .01))), (1.15, st)],
                            hits=[hit(.17, 3, 1.05), hit(.25, 3, 1.05, 'headL'), hit(.33, 3, 1.05), hit(.41, 4, 1.08, 'headL'), hit(.69, 11, 1.2, 'knockdown', 'heavy', .5)], root=[Z, (.10, 0, 0, 0), (.42, 0, .7, 0), (.70, 0, 1.0, 0)], cancel=1.0))
        win = P(STAND, hip=(.04, .945, 0), lh=(.18, -.12, .02), le=(1, -.2, -.4), lg=.6, rh=(-.14, .34, .12), re=(-1, -.4, .2), rg=0., hd=(-4, -4, 8))       # hand on the hip, a little wave, head tilted like her photo
        intro = P(STAND, lh=(.02, -.06, .22), rh=(-.02, -.06, .21), le=(1, -.7, 0), re=(-1, -.7, 0), lg=0., rg=1., hd=(0, 10, 0), sp=(0, 4, 0))            # intro: the wing chun salute, palm over fist, a small bow
    if who == 'Lucius':
        C.update(light1=light('jab', .13, .09, hit(.12, 4, 1.02), .22), light2=light('rhook', .17, .11, hit(.16, 6, 1.0, 'headL', 'punch', .2), .30), light3=light('head', .20, .13, hit(.19, 7, .92, 'head', 'heavy', .25), .36), light4=light('over', .28, .18, hit(.27, 11, 1.08, 'knockdown', 'heavy', .45), .62, .14, .36),
                 # Coffin Lid: both fists locked together, brought down on the head
                 heavy=dict(keys=[(0, st), (.22, S['axeh'][0]), (.32, add(S['axeh'][0], hip=(0, .01, -.01))), (.44, S['axeh'][1]), (.54, S['axeh'][2]), (.92, st)], hits=[hit(.42, 15, 1.1, 'knockdown', 'heavy', .4)], root=[Z, (.28, 0, 0, 0), (.44, 0, .35, 0)], cancel=.80),
                 runAtk=dict(keys=[(0, st), (.16, P(S['shoulder'][0], hip=(0, .98, 0))), (.32, S['shoulder'][1]), (.50, add(S['shoulder'][1], hip=(0, 0, .01))), (.88, st)], hits=[hit(.31, 13, 1.2, 'launch', 'heavy', .4)], root=[Z, (.34, 0, 1.2, 0), (.55, 0, 1.4, 0)], cancel=.78),
                 # Grave Kiss: headbutt, uppercut, then the overhand that puts you in the ground
                 skill=dict(keys=[(0, st), (.12, S['head'][0]), (.26, S['head'][1]), (.40, S['upper'][0]), (.52, S['upper'][1]), (.60, S['upper'][2]), (.74, S['over'][0]), (.90, S['over'][1]), (1.00, S['over'][2]), (1.34, st)],
                            hits=[hit(.25, 6, 1.0, 'head', 'heavy', .1), hit(.51, 7, 1.1, 'up', 'heavy', .1), hit(.89, 12, 1.2, 'knockdown', 'heavy', .5)], root=[Z, (.12, 0, 0, 0), (.26, 0, .5, 0), (.52, 0, .75, 0), (.90, 0, 1.05, 0)], cancel=1.15))
        win = P(STAND, hip=(0, .945, 0), lh=(.24, -.30, .10), rh=(-.24, -.30, .10), le=(1, -.2, -.6), re=(-1, -.2, -.6), lg=.9, rg=.9, hd=(0, 22, 0))           # arms a little away from the body, head hung low (his third close-up)
        intro = P(STAND, lh=(.03, -.02, .20), rh=(-.03, -.02, .20), le=(1, -.7, 0), re=(-1, -.7, 0), lg=.9, rg=.4, hd=(0, -10, 6), sp=(0, -4, 0))          # intro: cracks his knuckles, chin up
    if who == 'Steve':
        C.update(light1=light('jab', .11, .07, hit(.10, 4, 1.04), .19), light2=light('cross', .14, .09, hit(.13, 5, 1.06, 'headL'), .25), light3=light('low', .19, .12, hit(.18, 7, 1.18, 'body', 'kick', .2), .34), light4=light('side', .29, .17, hit(.28, 11, 1.32, 'knockdown', 'kick', .45), .60, .14, .36),
                 # Fouette: the savate round kick, the boot's toe whipped into the head
                 heavy=dict(keys=[(0, st), (.19, S['round'][0]), (.38, S['round'][1]), (.50, S['round'][2]), (.88, st)], hits=[hit(.37, 15, 1.35, 'knockdown', 'kick', .45)], root=[Z, (.19, 0, 0, 0), (.38, 0, .4, 0)], cancel=.78),
                 runAtk=dict(keys=[(0, st), (.16, P(S['front'][0], hip=(0, 1.0, 0))), (.32, S['front'][1]), (.44, S['front'][2]), (.85, st)], hits=[hit(.31, 13, 1.35, 'launch', 'kick', .4)], root=[Z, (.34, 0, 1.2, 0), (.55, 0, 1.4, 0)], cancel=.76),
                 # Chasse Noir: jab, cross, then the side kick that drives you across the floor
                 skill=dict(keys=[(0, st), (.12, S['jab'][0]), (.22, S['jab'][1]), (.32, S['cross'][0]), (.44, S['cross'][1]), (.60, S['side'][0]), (.76, S['side'][1]), (.88, S['side'][2]), (1.24, st)],
                            hits=[hit(.21, 4, 1.05, 'head', 'punch', .1), hit(.43, 6, 1.08, 'headL', 'punch', .1), hit(.75, 12, 1.35, 'knockdown', 'kick', .5)], root=[Z, (.12, 0, 0, 0), (.22, 0, .4, 0), (.44, 0, .65, 0), (.76, 0, .9, 0)], cancel=1.08))
        win = P(STAND, hip=(.03, .945, 0), lh=(.16, -.30, .10), le=(1, -.2, -.3), lg=.6, rh=(-.08, .30, .08), re=(-1, -.4, .2), rg=.4, hd=(-4, -6, -6))         # one hand in the jacket pocket, the other turning up his collar
        intro = P(STAND, lh=(.14, -.30, .10), rh=(-.14, -.30, .10), le=(1, -.2, -.5), re=(-1, -.2, -.5), lg=1., rg=1., hd=(0, -6, 10), sp=(0, -2, 0))           # intro: rolls his neck, fists hanging, unimpressed
    if who == 'Kirana':
        C.update(light1=light('jab', .11, .07, hit(.10, 4, 1.03), .19), light2=light('cross', .14, .09, hit(.13, 5, 1.05, 'headL'), .25), light3=light('low', .18, .12, hit(.17, 6, 1.15, 'body', 'kick', .2), .33), light4=light('round', .29, .17, hit(.28, 11, 1.32, 'knockdown', 'kick', .45), .60, .14, .36),
                 # Yeop Chagi: the side kick, heel first through the ribs
                 heavy=dict(keys=[(0, st), (.18, S['side'][0]), (.36, S['side'][1]), (.48, S['side'][2]), (.86, st)], hits=[hit(.35, 15, 1.38, 'knockdown', 'kick', .45)], root=[Z, (.18, 0, 0, 0), (.36, 0, .4, 0)], cancel=.78),
                 runAtk=dict(keys=[(0, st), (.16, P(S['front'][0], hip=(0, 1.0, 0))), (.32, S['front'][1]), (.44, S['front'][2]), (.85, st)], hits=[hit(.31, 13, 1.35, 'launch', 'kick', .4)], root=[Z, (.34, 0, 1.2, 0), (.55, 0, 1.4, 0)], cancel=.76),
                 # Night Lotus: front kick, round kick, side kick, never putting the leg down
                 skill=dict(keys=[(0, st), (.12, S['front'][0]), (.24, S['front'][1]), (.34, S['round'][0]), (.48, S['round'][1]), (.58, S['round'][2]), (.70, S['side'][0]), (.84, S['side'][1]), (.94, S['side'][2]), (1.28, st)],
                            hits=[hit(.23, 5, 1.2, 'body', 'kick', .1), hit(.47, 6, 1.3, 'headL', 'kick', .1), hit(.83, 12, 1.38, 'knockdown', 'kick', .5)], root=[Z, (.12, 0, 0, 0), (.24, 0, .4, 0), (.48, 0, .7, 0), (.84, 0, 1.0, 0)], cancel=1.12))
        win = P(STAND, hip=(.03, .945, 0), lh=(.10, .30, .10), le=(1, -.4, .2), lg=.5, rh=(-.18, -.32, .06), re=(-1, -.2, -.6), rg=.7, hd=(-4, -6, 6))        # tucks her hair behind her ear, small smile, head tilted
        intro = P(STAND, lh=(.03, -.04, .20), rh=(-.03, -.04, .20), le=(1, -.7, 0), re=(-1, -.7, 0), lg=1., rg=1., hd=(0, 14, 0), sp=(0, 6, 0))                # intro: the taekwondo bow, fists together
    if who == 'Jacob':
        C.update(light1=light('jab', .11, .07, hit(.10, 4, 1.03), .19), light2=light('cross', .14, .09, hit(.13, 5, 1.05, 'headL'), .25), light3=light('lhook', .18, .12, hit(.17, 7, .98, 'head', 'punch', .2), .32), light4=light('rhook', .27, .17, hit(.26, 11, 1.0, 'knockdown', 'heavy', .45), .60, .14, .36),
                 # Uppercut: dips under, then the right hand comes up through the chin
                 heavy=dict(keys=[(0, st), (.22, S['upper'][0]), (.30, add(S['upper'][0], hip=(0, -.01, -.01))), (.42, S['upper'][1]), (.52, S['upper'][2]), (.90, st)], hits=[hit(.41, 15, 1.1, 'launch', 'heavy', .45)], root=[Z, (.24, 0, 0, 0), (.42, 0, .38, 0)], cancel=.80),
                 runAtk=dict(keys=[(0, st), (.16, P(S['shoulder'][0], hip=(0, .98, 0))), (.32, S['shoulder'][1]), (.50, add(S['shoulder'][1], hip=(0, 0, .01))), (.88, st)], hits=[hit(.31, 13, 1.2, 'launch', 'heavy', .4)], root=[Z, (.34, 0, 1.2, 0), (.55, 0, 1.4, 0)], cancel=.78),
                 # Gold Rush: a dig to the liver, the left hook, then the overhand right
                 skill=dict(keys=[(0, st), (.12, S['body'][0]), (.24, S['body'][1]), (.36, S['lhook'][0]), (.48, S['lhook'][1]), (.56, S['lhook'][2]), (.70, S['over'][0]), (.86, S['over'][1]), (.96, S['over'][2]), (1.30, st)],
                            hits=[hit(.23, 6, 1.0, 'body', 'punch', .1), hit(.47, 7, 1.0, 'headL', 'heavy', .1), hit(.85, 12, 1.15, 'knockdown', 'heavy', .5)], root=[Z, (.12, 0, 0, 0), (.24, 0, .45, 0), (.48, 0, .7, 0), (.86, 0, 1.0, 0)], cancel=1.12))
        win = P(STAND, hip=(.02, .945, 0), lh=(.04, .20, .12), le=(1, -.6, 0), lg=.9, rh=(-.10, .32, .14), re=(-1, -.5, .2), rg=1., hd=(0, -8, 4))          # kisses his gold chain, right fist up
        intro = P(STAND, lh=(.04, .08, .24), rh=(-.04, .08, .24), le=(1, -.7, 0), re=(-1, -.7, 0), lg=1., rg=1., hd=(0, 6, 0), sp=(0, 4, 0))                # intro: knocks his fists together, glaring through the fringe
    if who == 'Mikell':
        C.update(light1=light('jab', .12, .08, hit(.11, 4, 1.02), .20), light2=light('palm', .15, .10, hit(.14, 5, 1.05, 'headL'), .26), light3=light('low', .20, .13, hit(.19, 7, 1.15, 'body', 'kick', .2), .36), light4=light('side', .30, .18, hit(.29, 11, 1.28, 'knockdown', 'kick', .45), .62, .14, .36),
                 # Tendangan Sabit: a crescent round kick from the low stance
                 heavy=dict(keys=[(0, st), (.20, S['round'][0]), (.40, S['round'][1]), (.52, S['round'][2]), (.90, st)], hits=[hit(.39, 15, 1.3, 'knockdown', 'kick', .45)], root=[Z, (.20, 0, 0, 0), (.40, 0, .4, 0)], cancel=.80),
                 runAtk=dict(keys=[(0, st), (.16, P(S['front'][0], hip=(0, 1.0, 0))), (.32, S['front'][1]), (.44, S['front'][2]), (.85, st)], hits=[hit(.31, 13, 1.3, 'launch', 'kick', .4)], root=[Z, (.34, 0, 1.2, 0), (.55, 0, 1.4, 0)], cancel=.76),
                 # Harimau Lapar: palm to the face, elbow, then the round kick
                 skill=dict(keys=[(0, st), (.12, S['palm'][0]), (.24, S['palm'][1]), (.38, S['elbow'][0]), (.50, S['elbow'][1]), (.66, S['round'][0]), (.84, S['round'][1]), (.96, S['round'][2]), (1.30, st)],
                            hits=[hit(.23, 5, 1.05, 'head', 'punch', .1), hit(.49, 7, 1.0, 'headL', 'heavy', .1), hit(.83, 12, 1.3, 'knockdown', 'kick', .5)], root=[Z, (.12, 0, 0, 0), (.24, 0, .45, 0), (.50, 0, .7, 0), (.84, 0, 1.0, 0)], cancel=1.12))
        win = P(STAND, hip=(0, .945, 0), lh=(-.09, -.03, .14), rh=(.09, -.01, .13), le=(1, -.5, .3), re=(-1, -.5, .3), lg=.6, rg=.6, hd=(0, -6, 0))           # arms folded, chin up, still scowling
        intro = P(STAND, lh=(.12, .06, .11), rh=(-.05, -.02, .17), le=(1, -.7, 0), re=(-1, -.7, 0), lg=1., rg=.9, hd=(0, 8, 0))                              # intro: hand on the bag strap, glares up from under his curls
    C.update(basics(st))                                                         # one shared set of basic attacks for the whole cast (for now)
    C['win'] = C.get('win') or dict(keys=[(0, st), (.35, STAND), (.75, win), (1.2, add(win, hip=(0, -.012, 0), sp=(0, 2, 0))), (1.65, add(win, hip=(.01, 0, 0))), (2.1, add(win, hip=(0, -.012, 0), sp=(0, 2, 0))), (2.6, win)], hold=True)
    C['intro'] = C.get('intro') or dict(keys=[(0, STAND), (.45, STAND), (.85, intro), (1.15, add(intro, lh=(.0, .02, .02), rh=(.0, -.02, -.02))), (1.35, intro), (1.9, st)])
    C['cheer'] = dict(keys=[(0, P(win, hip=(0, .92, 0))), (.18, P(win, hip=(0, .965, 0), lfr=(6, 16), rfr=(-10, 16))), (.36, P(win, hip=(0, .92, 0))), (.58, P(win, hip=(.02, .95, 0), sp=(6, 0, 0))), (.8, P(win, hip=(0, .92, 0)))], loop=True)
    C['watch'] = dict(keys=[(0, STAND), (.9, add(STAND, hip=(.03, -.008, 0), hr=(3, 0, 2), hd=(8, 0, 0))), (1.8, add(STAND, hip=(-.02, 0, 0), hr=(-3, 0, -1), hd=(-6, 2, 0))), (2.7, STAND)], loop=True)
    return C

# ------------------------------------------------------------------ paired moves. Victim clips live in the victim's own space (facing the attacker, 0.72 m away)
def vic(st, hits, fall_t, dist=1.2, spin=0, high=0, T=.6, base=None):
    base = base or P(st, hr=(-8, 2, 0), sp=(0, 4, 0), lh=(.18, -.12, .16), rh=(-.18, -.14, .14), lg=.5, rg=.5); k = [(0, base)]; r = base
    nw = lambda p: {a: v for a, v in p.items()}
    for i, (t, kd, a) in enumerate(hits): k.append((t - .02, P(base, hip=tuple(np.add(base['hip'], (0, -.01, -.02))), hd=r['hd'] if i else base['hd']))); r = react_pose(st, kd, a); k += [(t + .06, r), (t + .17, P(r, hip=tuple(np.add(r['hip'], (0, -.02, .02)))))]
    k.append((fall_t - .02, P(base, hd=(0, 18, 0), lk=.2))); f, ro = fall(fall_t + .05, react_pose(st, 'up', 1.3), dist, spin, high, T); return k + f, [(0, 0, 0, 0), (fall_t, 0, 0, 0)] + ro
def hang(y): return P(LIE, hip=(0, y, 0), sp=(0, -18, 0), hd=(0, -14, 0), lh=(.30, .04, -.16), rh=(-.30, .06, -.16), le=(1, 0, .3), re=(-1, 0, .3), lf=(.12, y - .36, .62), rf=(-.12, y - .30, .60), lfr=(6, -30), rfr=(-6, -30))

def pair_attacks(who, st):
    """attacker side of throw and ultimate, with the hit list"""
    S = strikes(st); C = {}; g0, _ = grips(st); col = lambda p: P(p, lh=W(.05, 1.36, .52), le=(1, -.5, 0), lg=.8, lt=70.); far = lambda t, d, fx='punch', **k: hit(t, d, 9, 'x', fx, 0, **k)
    if who == 'Kristin':
        C['throw'] = dict(keys=[(0, g0), (.24, P(g0, hip=(0, .86, .0), hr=(0, -10, 0), sp=(0, -16, 0), hd=(0, -20, 0), lk=0.)), (.40, P(g0, hip=(0, .84, .20), hr=(0, 24, 0), sp=(0, 22, 0), hd=(0, 34, 0), lk=.4)), (.58, g0), (.80, S['over'][0]), (1.0, S['over'][1]), (1.1, S['over'][2]), (1.5, st)], hits=[far(.38, 8, 'heavy'), far(.99, 12, 'heavy', end=True)])
        b1, b2 = col(S['cross'][0]), col(P(S['cross'][1], rh=W(.02, 1.39, .60))); big = P(S['over'][0], hip=(-.05, .76, -.14), hr=(-52, 6, 0), sp=(-34, 4, 8), rh=(-.22, -.04, -.22), re=(-1, .2, -.8))
        C['ulti'] = dict(keys=[(0, st), (.28, col(P(g0, rh=(-.16, -.1, .06)))), (.55, b1), (.70, b2), (.92, b1), (1.06, b2), (1.26, b1), (1.40, b2), (1.66, P(g0, hip=(0, .88, -.02), hr=(0, -14, 0), sp=(0, -18, 0), hd=(0, -24, 0), lk=0.)), (1.82, P(g0, hip=(0, .83, .20), hr=(0, 26, 0), sp=(0, 22, 0), hd=(0, 36, 0), lk=.4)), (2.10, g0), (2.50, big), (2.86, add(big, hip=(-.01, -.02, -.02), hr=(-6, 0, 0))), (3.04, P(S['over'][1], hip=(.04, .88, .30), lf=(.13, 0, .46), rh=W(.07, 1.41, .74))), (3.16, P(S['over'][2], lf=(.13, 0, .46), hip=(.05, .76, .32))), (3.60, P(S['over'][2], lf=(.13, 0, .46), hip=(.05, .77, .30))), (4.1, st)],
                         hits=[far(.69, 4), far(1.05, 4), far(1.39, 4), far(1.80, 7, 'heavy'), far(3.02, 21, 'ulti', end=True)], slow=(2.5, 3.1))
    if who == 'Sherlyn':
        lift = P(st, hip=(0, .92, .02), hr=(0, -6, 0), sp=(0, -8, 0), lh=(.17, -.14, .24), rh=(-.17, -.14, .24), le=(1, -.8, -.3), re=(-1, -.8, -.3), lt=-60., rt=-60., lg=.2, rg=.2, lf=(.17, 0, .10), rf=(-.17, 0, -.08), rfr=(-14, 0), lfr=(12, 0)); scoop = P(st, hip=(0, .62, .10), hr=(0, 28, 0), sp=(0, 26, 0), lh=(.17, -.16, .28), rh=(-.17, -.20, .28), lt=-60., rt=-60., lg=.2, rg=.2, le=(1, -.4, 0), re=(-1, -.4, 0), lf=(.17, 0, .16), rf=(-.17, 0, -.10)); slam = P(st, hip=(0, .52, .12), hr=(0, 40, 0), sp=(0, 38, 0), hd=(0, 30, 0), lh=(.17, -.28, .26), rh=(-.17, -.30, .26), lg=.2, rg=.2, le=(1, 0, 0), re=(-1, 0, 0), lf=(.18, 0, .20), rf=(-.18, 0, -.14), rfr=(-10, 34))
        C['throw'] = dict(keys=[(0, g0), (.28, scoop), (.64, lift), (.86, add(lift, hip=(0, .01, -.02), hr=(0, -3, 0))), (1.06, slam), (1.24, slam), (1.65, st)], hits=[far(1.05, 21, 'slam', end=True)])
        up = P(st, hip=(0, .90, .0), hr=(0, 6, 0), sp=(0, 8, 0), hd=(0, 4, 0), lh=(.28, .16, .02), rh=(-.28, .16, .02), le=(1, -.6, 0), re=(-1, -.6, 0), lt=-40., rt=-40., lg=.5, rg=.5, lf=(.17, 0, .08), rf=(-.17, 0, -.08), lfr=(12, 0), rfr=(-14, 0)); stp = lambda s: P(up, lf=(.17, .06 if s > 0 else 0, .08), rf=(-.17, .06 if s < 0 else 0, -.08), hip=(s * .02, .89, 0)); press = P(up, hip=(0, .94, 0), hr=(0, -6, 0), sp=(0, -8, 0), lh=(.20, .33, .02), rh=(-.20, .33, .02), le=(1, 0, .3), re=(-1, 0, .3))
        # the finish is a powerbomb: lean back with her overhead, then drop to one knee and drive her flat into the floor
        wind = P(press, hip=(0, .97, -.03), hr=(0, -14, 0), sp=(0, -16, 0), hd=(0, -6, 0), lh=(.20, .40, -.04), rh=(-.20, .40, -.04))
        kneel = P(st, hip=(0, .48, .10), hr=(0, 50, 0), sp=(0, 36, 0), hd=(0, 26, 0), lh=(.20, -.30, .36), rh=(-.20, -.32, .36), le=(1, 0, 0), re=(-1, 0, 0), lg=.2, rg=.2, lt=-60., rt=-60., lf=(.18, 0, .34), rf=(-.16, .04, -.42), lfr=(12, 0), rfr=(-10, 70))
        C['ulti'] = dict(keys=[(0, st), (.26, scoop), (.50, scoop), (.95, up)] + [(1.15 + i * .18, stp(1 if i % 2 else -1)) for i in range(8)] + [(2.62, up), (2.95, press), (3.20, press), (3.31, wind), (3.47, kneel), (3.62, add(kneel, hip=(0, -.02, 0), sp=(0, 4, 0))), (3.95, kneel), (4.2, add(st, hip=(0, -.12, 0), hr=(0, 16, 0))), (4.5, st)], root=[(0, 0, 0, 0), (1.05, 0, 0, 0), (1.5, 0, 0, 200), (2.2, 0, 0, 860), (2.62, 0, 0, 1080), (4.5, 0, 0, 1080)],
                         hits=[far(.42, 5, 'heavy'), far(3.46, 37, 'ulti', end=True)], slow=(2.95, 3.28), lock=(0, 3.46))
    if who == 'Brittany':
        knee = P(g0, hip=(.04, .90, .10), hr=(12, -6, 0), sp=(0, 10, 0), rf=(-.03, .50, .26), rfr=(0, 45), rk_=(0, .6, 1), lf=(.09, 0, .10), lfr=(16, 6))
        C['throw'] = dict(keys=[(0, g0), (.18, P(g0, rf=(-.13, .03, -.26), hip=(0, .84, .04))), (.36, knee), (.56, g0), (.74, S['round'][0]), (.94, S['round'][1]), (1.06, S['round'][2]), (1.48, st)], hits=[far(.35, 8, 'kick'), far(.92, 13, 'kick', end=True)])
        air = lambda b, y: P(b, hip=(b['hip'][0], b['hip'][1] + y, b['hip'][2]), lf=(b['lf'][0], y * 1.3, b['lf'][2] - .05), lfr=(b['lfr'][0], 40)); crou = add(st, hip=(0, -.16, 0), hr=(20, 10, 0), sp=(20, 10, 0))
        C['ulti'] = dict(keys=[(0, st), (.22, S['low'][0]), (.36, S['low'][1]), (.46, S['low'][2]), (.64, S['front'][0]), (.80, S['front'][1]), (.94, S['front'][2]), (1.12, S['round'][0]), (1.28, S['round'][1]), (1.38, S['round'][2]), (1.62, st), (1.92, S['side'][0]), (2.08, S['side'][1]), (2.26, S['side'][2]), (2.50, st), (2.78, crou), (2.98, air(S['round'][0], .26)), (3.18, air(P(S['round'][1], rf=(.02, 1.40, .64)), .34)), (3.30, air(S['round'][2], .20)), (3.48, add(st, hip=(0, -.14, 0))), (3.75, add(st, hip=(0, -.10, 0))), (4.2, st)], root=[(0, 0, 0, 0), (1.38, 0, 0, 0), (1.50, 0, 0, 120), (1.72, 0, 0, 360), (2.80, 0, -.05, 360), (3.02, 0, .0, 600), (3.18, 0, .10, 720), (4.2, 0, .10, 720)],
                         hits=[far(.34, 4, 'kick'), far(.78, 5, 'kick'), far(1.26, 6, 'kick'), far(2.06, 6, 'kick'), far(3.16, 20, 'ulti', end=True)], slow=(2.95, 3.22))
    if who == 'Ruth':
        C['throw'] = dict(keys=[(0, g0), (.16, S['body'][0]), (.30, S['body'][1]), (.46, S['rhook'][0]), (.60, P(S['rhook'][1], rh=W(.04, 1.14, .52), hip=(.03, .78, .13))), (.80, S['upper'][0]), (1.00, S['upper'][1]), (1.10, S['upper'][2]), (1.5, st)], hits=[far(.29, 5), far(.59, 5), far(.98, 11, 'heavy', end=True)])
        wv = P(st, hip=(.14, .70, .02), hr=(-6, 20, -14), sp=(0, 16, -8)); wv2 = P(st, hip=(-.14, .70, .02), hr=(-34, 20, 14), sp=(0, 16, 8)); deep = add(S['upper'][0], hip=(-.02, -.12, -.02), hr=(-10, 6, 0))
        C['ulti'] = dict(keys=[(0, st), (.20, add(st, hip=(0, -.04, 0))), (.34, S['jab'][1]), (.46, S['cross'][0]), (.58, S['cross'][1]), (.72, S['body'][0]), (.84, S['body'][1]), (.98, S['rhook'][0]), (1.10, S['rhook'][1]), (1.16, S['rhook'][2]), (1.28, S['lhook'][0]), (1.40, S['lhook'][1]), (1.46, S['lhook'][2]), (1.72, wv), (2.02, wv2), (2.30, deep), (2.62, add(deep, hip=(0, -.01, 0))), (2.80, P(S['upper'][1], hip=(.03, 1.02, .18), lf=(.12, .06, .22), rf=(-.12, .04, -.12))), (2.92, P(S['upper'][2], hip=(.03, 1.06, .18), lf=(.12, .12, .20), rf=(-.12, .12, -.12))), (3.12, add(st, hip=(0, -.06, .04))), (3.6, add(st, hip=(0, .02, 0))), (3.9, st)],
                         hits=[far(.33, 3), far(.57, 4), far(.83, 5), far(1.09, 5), far(1.39, 6, 'heavy'), far(2.78, 19, 'ulti', end=True)], slow=(2.3, 2.9))
    if who == 'Jini':
        pf = P(puff(g0), lh=W(.13, 1.40, .52)); blow = P(g0, hip=(0, .85, .12), hd=(0, 12, 0), lk=.5, rh=(-.16, .0, .14), re=(-1, -.4, -.3), rt=40.); kn = P(g0, hip=(.04, .90, .10), hr=(12, -6, 0), sp=(0, 10, 0), rf=(-.03, .50, .26), rfr=(0, 45), rk_=(0, .6, 1), lf=(.09, 0, .10), lfr=(16, 6), rh=(-.16, .0, .14))
        S2 = uniq('Jini', st); kick = [k for _, k in S2['light4']['keys'][1:4]]
        C['throw'] = dict(keys=[(0, g0), (.20, pf), (.36, add(pf, hip=(0, .004, 0))), (.50, blow), (.66, g0), (.86, kn), (1.00, kick[0]), (1.20, kick[1]), (1.32, kick[2]), (1.70, st)], hits=[far(.49, 3, 'smoke'), far(.85, 7, 'kick'), far(1.19, 11, 'heavy', end=True)], smoke=[.48])
        deep = P(puff(st), hd=(0, -12, 0), sp=(0, -8, 0), hip=(0, .91, -.03)); big = P(st, hip=(0, .86, .10), hr=(-10, 14, 0), sp=(0, 16, 0), hd=(0, 14, 0), lk=.5, rh=(-.16, -.04, .16), re=(-1, -.4, -.3), rt=40.)
        Sx = strikes(st); Sx.update(burn=[k for _, k in S2['light3']['keys'][1:3]] + [None])
        C['ulti'] = dict(keys=[(0, st), (.30, deep), (.95, add(deep, hip=(0, .01, 0), sp=(0, -3, 0))), (1.18, big), (1.34, Sx['jab'][0]), (1.46, Sx['jab'][1]), (1.54, Sx['burn'][0]), (1.64, Sx['burn'][1]), (1.76, Sx['low'][0]), (1.87, Sx['low'][1]), (1.95, Sx['low'][2]), (2.03, Sx['elbow'][0]), (2.13, Sx['elbow'][1]), (2.40, st), (2.62, P(st, hr=(-42, 4, 0), sp=(-8, 2, 0), rh=(-.10, .10, .10), re=(-1, -.3, -.3), rw=55., rt=60.)), (2.80, kick[0]), (3.00, kick[1]), (3.12, kick[2]), (3.60, st)],
                         hits=[far(1.20, 4, 'smoke'), far(1.46, 4), far(1.63, 5, 'burn', ember=1), far(1.86, 5, 'kick'), far(2.12, 6, 'heavy'), far(2.99, 17, 'ulti', end=True, ember=3)], smoke=[1.17], slow=(2.85, 3.1))
    if who == 'Tifa':
        S2 = uniq('Tifa', st); kw, ks = [k for _, k in S2['heavy']['keys'][1:3]]; knee = P(g0, hip=(.04, .90, .10), hr=(12, -6, 0), sp=(0, 10, 0), rf=(-.03, .50, .26), rfr=(0, 45), rk_=(0, .6, 1), lf=(.09, 0, .10), lfr=(16, 6))
        C['throw'] = dict(keys=[(0, g0), (.18, P(g0, rf=(-.13, .03, -.26), hip=(0, .84, .04))), (.34, knee), (.50, g0), (.64, knee), (.80, g0), (.96, S['front'][0]), (1.14, S['front'][1]), (1.24, S['front'][2]), (1.6, st)], hits=[far(.33, 6, 'kick'), far(.63, 6, 'kick'), far(1.12, 12, 'heavy', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['jab'][0]), (.32, S['jab'][1]), (.42, S['cross'][0]), (.54, S['cross'][1]), (.70, S['low'][0]), (.84, S['low'][1]), (.94, S['low'][2]), (1.10, kw), (1.24, ks), (1.38, kw), (1.52, ks), (1.70, S['elbow'][0]), (1.84, S['elbow'][1]), (2.10, st), (2.40, S['front'][0]), (2.70, S['front'][1]), (2.82, S['front'][2]), (3.3, st)],
                         hits=[far(.31, 4), far(.53, 4), far(.83, 5, 'kick'), far(1.23, 5, 'kick'), far(1.51, 6, 'kick'), far(1.83, 7, 'heavy'), far(2.68, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    if who == 'Nina':
        S2 = uniq('Nina', st); cr, swA, swB = [k for _, k in S2['heavy']['keys'][1:4]]; sw = P(g0, hip=(.04, .80, .10), rf=(.10, .06, .45), rfr=(20, 0))
        C['throw'] = dict(keys=[(0, g0), (.20, P(g0, rf=(-.13, .03, -.26), hip=(0, .84, .04))), (.38, sw), (.56, g0), (.74, S['round'][0]), (.92, S['round'][1]), (1.04, S['round'][2]), (1.45, st)], hits=[far(.37, 7, 'kick'), far(.90, 12, 'kick', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['palm'][0]), (.32, S['palm'][1]), (.46, S['low'][0]), (.60, S['low'][1]), (.70, S['low'][2]), (.88, S['round'][0]), (1.04, S['round'][1]), (1.14, S['round'][2]), (1.32, cr), (1.46, swA), (1.60, swB), (1.85, st), (2.20, S['side'][0]), (2.62, S['side'][1]), (2.76, S['side'][2]), (3.2, st)],
                         hits=[far(.31, 4), far(.59, 5, 'kick'), far(1.03, 6, 'kick'), far(1.59, 7, 'kick'), far(2.60, 19, 'ulti', end=True)], slow=(2.4, 2.75))
    if who == 'Cindy':
        S2 = uniq('Cindy', st); kw, ks = [k for _, k in S2['skill']['keys'][5:7]]; knee = P(g0, hip=(.04, .90, .10), hr=(12, -6, 0), sp=(0, 10, 0), rf=(-.03, .50, .26), rfr=(0, 45), rk_=(0, .6, 1), lf=(.09, 0, .10), lfr=(16, 6))
        C['throw'] = dict(keys=[(0, g0), (.18, P(g0, rf=(-.13, .03, -.26), hip=(0, .84, .04))), (.34, knee), (.50, g0), (.68, S['elbow'][0]), (.84, S['elbow'][1]), (.98, S['front'][0]), (1.14, S['front'][1]), (1.24, S['front'][2]), (1.6, st)], hits=[far(.33, 6, 'kick'), far(.83, 6, 'heavy'), far(1.12, 12, 'kick', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['jab'][0]), (.32, S['jab'][1]), (.44, S['palm'][0]), (.56, S['palm'][1]), (.70, S['elbow'][0]), (.84, S['elbow'][1]), (1.00, kw), (1.14, ks), (1.28, kw), (1.42, ks), (1.60, S['upper'][0]), (1.74, S['upper'][1]), (1.84, S['upper'][2]), (2.10, st), (2.40, S['front'][0]), (2.70, S['front'][1]), (2.82, S['front'][2]), (3.3, st)],
                         hits=[far(.31, 4), far(.55, 4), far(.83, 5, 'heavy'), far(1.13, 5, 'kick'), far(1.41, 6, 'kick'), far(1.73, 7, 'heavy'), far(2.68, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    if who == 'Roxxane':
        S2 = uniq('Roxxane', st); kw, ks = [k for _, k in S2['skill']['keys'][7:9]]; knee = P(g0, hip=(.04, .90, .10), hr=(12, -6, 0), sp=(0, 10, 0), rf=(-.03, .50, .26), rfr=(0, 45), rk_=(0, .6, 1), lf=(.09, 0, .10), lfr=(16, 6))
        C['throw'] = dict(keys=[(0, g0), (.18, P(g0, rf=(-.13, .03, -.26), hip=(0, .84, .04))), (.34, knee), (.50, g0), (.64, knee), (.80, g0), (.96, S['elbow'][0]), (1.10, S['elbow'][1]), (1.5, st)], hits=[far(.33, 6, 'kick'), far(.63, 6, 'kick'), far(1.09, 12, 'heavy', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['jab'][0]), (.32, S['jab'][1]), (.42, S['cross'][0]), (.54, S['cross'][1]), (.70, S['elbow'][0]), (.84, S['elbow'][1]), (1.00, kw), (1.14, ks), (1.28, kw), (1.42, ks), (1.60, S['upper'][0]), (1.74, S['upper'][1]), (1.84, S['upper'][2]), (2.10, st), (2.40, S['round'][0]), (2.70, S['round'][1]), (2.82, S['round'][2]), (3.3, st)],
                         hits=[far(.31, 4), far(.53, 4), far(.83, 5, 'heavy'), far(1.13, 5, 'kick'), far(1.41, 6, 'kick'), far(1.73, 7, 'heavy'), far(2.68, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    if who == 'Louisa':
        S2 = uniq('Louisa', st); dp0, dp1 = [k for _, k in S2['heavy']['keys'][1:3]]
        C['throw'] = dict(keys=[(0, g0), (.18, S['palm'][0]), (.30, S['palm'][1]), (.46, S['elbow'][0]), (.60, S['elbow'][1]), (.78, S['side'][0]), (.96, S['side'][1]), (1.08, S['side'][2]), (1.5, st)], hits=[far(.29, 6), far(.59, 6, 'heavy'), far(.95, 12, 'kick', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['jab'][0])] + [(.32 + i * .10, S['cross'][1] if i % 2 else S['jab'][1]) for i in range(10)] + [(1.36, st), (1.60, S['side'][0]), (1.78, S['side'][1]), (1.90, S['side'][2]), (2.10, st), (2.40, dp0), (2.70, dp1), (2.84, add(dp1, hip=(0, 0, .01))), (3.3, st)],
                         hits=[far(.42, 3), far(.62, 3), far(.82, 3), far(1.02, 4), far(1.22, 4), far(1.77, 7, 'kick'), far(2.68, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    if who == 'Lucius':
        bw = P(g0, hip=(0, .86, .0), hr=(0, -10, 0), sp=(0, -16, 0), hd=(0, -20, 0), lk=0.); bh = P(g0, hip=(0, .84, .14), hr=(0, 20, 0), sp=(0, 18, 0), hd=(0, 30, 0), lk=.4)
        C['throw'] = dict(keys=[(0, g0), (.20, bw), (.34, bh), (.52, g0), (.66, bw), (.80, bh), (.98, S['upper'][0]), (1.12, S['upper'][1]), (1.22, S['upper'][2]), (1.6, st)], hits=[far(.33, 6, 'heavy'), far(.79, 6, 'heavy'), far(1.11, 12, 'heavy', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['lhook'][0]), (.34, S['lhook'][1]), (.46, S['rhook'][0]), (.58, S['rhook'][1]), (.72, S['body'][0]), (.84, S['body'][1]), (1.00, S['head'][0]), (1.14, S['head'][1]), (1.40, st), (1.60, S['upper'][0]), (1.74, S['upper'][1]), (1.84, S['upper'][2]), (2.10, st), (2.40, S['over'][0]), (2.70, S['over'][1]), (2.82, S['over'][2]), (3.3, st)],
                         hits=[far(.33, 4), far(.57, 4), far(.83, 5, 'heavy'), far(1.13, 6, 'heavy'), far(1.73, 7, 'heavy'), far(2.68, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    if who == 'Lee':
        C['throw'] = dict(keys=[(0, g0), (.20, S['head'][0]), (.34, S['head'][1]), (.52, g0), (.68, S['body'][0]), (.82, S['body'][1]), (1.00, S['upper'][0]), (1.14, S['upper'][1]), (1.24, S['upper'][2]), (1.6, st)], hits=[far(.33, 7, 'heavy'), far(.81, 6), far(1.13, 12, 'heavy', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['jab'][0]), (.32, S['jab'][1]), (.42, S['cross'][0]), (.54, S['cross'][1]), (.66, S['jab'][0]), (.76, S['jab'][1]), (.86, S['cross'][0]), (.98, S['cross'][1]), (1.12, S['body'][0]), (1.24, S['body'][1]), (1.40, S['head'][0]), (1.54, S['head'][1]), (1.70, st), (1.92, S['front'][0]), (2.08, S['front'][1]), (2.18, S['front'][2]), (2.40, S['upper'][0]), (2.68, S['upper'][1]), (2.80, S['upper'][2]), (3.3, st)],
                         hits=[far(.31, 4), far(.53, 4), far(.75, 4), far(.97, 4), far(1.23, 5, 'heavy'), far(1.53, 6, 'heavy'), far(2.07, 7, 'kick'), far(2.67, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    if who == 'Steve':
        C['throw'] = dict(keys=[(0, g0), (.18, S['cross'][0]), (.30, S['cross'][1]), (.46, S['low'][0]), (.58, S['low'][1]), (.66, S['low'][2]), (.80, S['round'][0]), (.98, S['round'][1]), (1.10, S['round'][2]), (1.52, st)], hits=[far(.29, 6), far(.57, 6, 'kick'), far(.97, 12, 'kick', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['jab'][0]), (.32, S['jab'][1]), (.42, S['cross'][0]), (.54, S['cross'][1]), (.66, S['jab'][0]), (.76, S['jab'][1]), (.86, S['cross'][0]), (.98, S['cross'][1]), (1.12, S['low'][0]), (1.26, S['low'][1]), (1.34, S['low'][2]), (1.50, S['round'][0]), (1.70, S['round'][1]), (1.80, S['round'][2]), (2.10, st), (2.40, S['side'][0]), (2.70, S['side'][1]), (2.82, S['side'][2]), (3.3, st)],
                         hits=[far(.31, 4), far(.53, 4), far(.75, 4), far(.97, 4), far(1.25, 5, 'kick'), far(1.69, 7, 'kick'), far(2.68, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    if who == 'Kirana':
        C['throw'] = dict(keys=[(0, g0), (.18, S['cross'][0]), (.30, S['cross'][1]), (.46, S['round'][0]), (.60, S['round'][1]), (.68, S['round'][2]), (.80, S['side'][0]), (.98, S['side'][1]), (1.10, S['side'][2]), (1.52, st)], hits=[far(.29, 6), far(.59, 6, 'kick'), far(.97, 12, 'kick', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['jab'][0]), (.32, S['jab'][1]), (.42, S['cross'][0]), (.54, S['cross'][1]), (.68, S['low'][0]), (.80, S['low'][1]), (.88, S['low'][2]), (1.00, S['front'][0]), (1.14, S['front'][1]), (1.22, S['front'][2]), (1.36, S['round'][0]), (1.54, S['round'][1]), (1.64, S['round'][2]), (2.10, st), (2.40, S['side'][0]), (2.70, S['side'][1]), (2.82, S['side'][2]), (3.3, st)],
                         hits=[far(.31, 4), far(.53, 4), far(.79, 5, 'kick'), far(1.13, 6, 'kick'), far(1.53, 7, 'kick'), far(2.68, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    if who == 'Jacob':
        C['throw'] = dict(keys=[(0, g0), (.18, S['body'][0]), (.30, S['body'][1]), (.46, S['body'][0]), (.58, S['body'][1]), (.78, S['upper'][0]), (.92, S['upper'][1]), (1.02, S['upper'][2]), (1.45, st)], hits=[far(.29, 6), far(.57, 6), far(.91, 12, 'heavy', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['jab'][0]), (.32, S['jab'][1]), (.42, S['cross'][0]), (.54, S['cross'][1]), (.66, S['lhook'][0]), (.78, S['lhook'][1]), (.84, S['lhook'][2]), (.96, S['rhook'][0]), (1.08, S['rhook'][1]), (1.14, S['rhook'][2]), (1.26, S['body'][0]), (1.38, S['body'][1]), (1.60, S['upper'][0]), (1.74, S['upper'][1]), (1.84, S['upper'][2]), (2.10, st), (2.40, S['over'][0]), (2.70, S['over'][1]), (2.82, S['over'][2]), (3.3, st)],
                         hits=[far(.31, 4), far(.53, 4), far(.77, 5), far(1.07, 5, 'heavy'), far(1.37, 5), far(1.73, 7, 'heavy'), far(2.69, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    if who == 'Mikell':
        C['throw'] = dict(keys=[(0, g0), (.18, S['palm'][0]), (.30, S['palm'][1]), (.46, S['elbow'][0]), (.60, S['elbow'][1]), (.78, S['round'][0]), (.96, S['round'][1]), (1.08, S['round'][2]), (1.5, st)], hits=[far(.29, 6), far(.59, 6, 'heavy'), far(.95, 12, 'kick', end=True)])
        C['ulti'] = dict(keys=[(0, st), (.22, S['jab'][0]), (.32, S['jab'][1]), (.42, S['cross'][0]), (.54, S['cross'][1]), (.70, S['palm'][0]), (.84, S['palm'][1]), (1.00, S['elbow'][0]), (1.14, S['elbow'][1]), (1.28, S['low'][0]), (1.40, S['low'][1]), (1.48, S['low'][2]), (1.60, S['upper'][0]), (1.74, S['upper'][1]), (1.84, S['upper'][2]), (2.10, st), (2.40, S['side'][0]), (2.70, S['side'][1]), (2.82, S['side'][2]), (3.3, st)],
                         hits=[far(.31, 4), far(.53, 4), far(.83, 5, 'heavy'), far(1.13, 5, 'heavy'), far(1.39, 5, 'kick'), far(1.73, 7, 'heavy'), far(2.68, 19, 'ulti', end=True)], slow=(2.45, 2.8))
    return C
def pair_victims(st):
    """how any fighter receives each of the four throws / ultimates"""
    C = {}; _, held = grips(st)
    def mk(n, *a, **k): ks, r = vic(st, *a, **k); C[n] = dict(keys=ks, root=r, hold=True)
    mk('v_throw_Louisa', [(.29, 'headL', 1.0), (.59, 'head', 1.1)], .95, 1.3, 0, .15, .55, base=held); mk('v_ulti_Louisa', [(.42, 'head', .8), (.62, 'headL', .8), (.82, 'head', .9), (1.02, 'headL', .9), (1.22, 'body', 1), (1.77, 'body', 1.1)], 2.68, 2.6, 0, .45, .9)
    mk('v_throw_Mikell', [(.29, 'headL', 1.0), (.59, 'head', 1.1)], .95, 1.3, 0, .15, .55, base=held); mk('v_ulti_Mikell', [(.31, 'head', .8), (.53, 'headL', .9), (.83, 'head', 1), (1.13, 'body', 1), (1.39, 'body', 1.0), (1.73, 'up', 1.2)], 2.68, 2.6, 0, .45, .9)
    mk('v_throw_Steve', [(.29, 'headL', 1.0), (.57, 'low', 1.0)], .97, 1.3, 0, .15, .55, base=held); mk('v_ulti_Steve', [(.31, 'head', .8), (.53, 'headL', .8), (.75, 'head', .8), (.97, 'headL', .9), (1.25, 'low', 1), (1.69, 'head', 1.2)], 2.68, 2.6, 0, .45, .9)
    mk('v_throw_Jacob', [(.29, 'body', 1.0), (.57, 'body', 1.0), (.91, 'up', 1.1)], .91, 1.3, 0, .30, .6, base=held); mk('v_ulti_Jacob', [(.31, 'head', .8), (.53, 'headL', .8), (.77, 'head', .9), (1.07, 'headL', 1.0), (1.37, 'body', 1), (1.73, 'up', 1.2)], 2.69, 2.6, 0, .45, .9)
    mk('v_throw_Kirana', [(.29, 'headL', 1.0), (.59, 'headL', 1.0)], .97, 1.3, 0, .15, .55, base=held); mk('v_ulti_Kirana', [(.31, 'head', .8), (.53, 'headL', .8), (.79, 'low', 1), (1.13, 'body', 1), (1.53, 'headL', 1.2)], 2.68, 2.6, 0, .45, .9)
    mk('v_throw_Lee', [(.33, 'head', 1.0), (.81, 'body', 1.0), (1.13, 'up', 1.1)], 1.13, 1.3, 0, .30, .6, base=held); mk('v_ulti_Lee', [(.31, 'head', .8), (.53, 'headL', .8), (.75, 'head', .8), (.97, 'headL', .9), (1.23, 'body', 1), (1.53, 'head', 1.1), (2.07, 'body', 1.1)], 2.67, 2.6, 0, .45, .9)
    mk('v_throw_Lucius', [(.33, 'head', 1.0), (.79, 'head', 1.1)], 1.11, 1.3, 0, .30, .6, base=held); mk('v_ulti_Lucius', [(.33, 'headL', .8), (.57, 'head', .9), (.83, 'body', 1), (1.13, 'head', 1.1), (1.73, 'up', 1.2)], 2.68, 2.6, 0, .45, .9)
    mk('v_throw_Roxxane', [(.33, 'body', 1.0), (.63, 'body', 1.1)], 1.09, 1.3, 0, .15, .55, base=held); mk('v_ulti_Roxxane', [(.31, 'head', .8), (.53, 'headL', .9), (.83, 'head', 1), (1.13, 'body', 1), (1.41, 'body', 1.1), (1.73, 'up', 1.2)], 2.68, 2.6, 0, .45, .9)
    mk('v_throw_Cindy', [(.33, 'body', 1.0), (.83, 'head', 1.0)], 1.12, 1.3, 0, .15, .55, base=held); mk('v_ulti_Cindy', [(.31, 'head', .8), (.55, 'headL', .9), (.83, 'head', 1), (1.13, 'body', 1), (1.41, 'body', 1.1), (1.73, 'up', 1.2)], 2.68, 2.6, 0, .45, .9)
    mk('v_throw_Nina', [(.37, 'low', 1.0), (.90, 'head', 1.2)], 1.00, 1.3, 0, .15, .55, base=held); mk('v_ulti_Nina', [(.31, 'head', .8), (.59, 'low', 1), (1.03, 'headL', 1.1), (1.59, 'low', 1.1)], 2.60, 2.6, 0, .45, .9)
    mk('v_throw_Tifa', [(.33, 'body', 1.0), (.63, 'body', 1.1)], 1.12, 1.3, 0, .15, .55, base=held); mk('v_ulti_Tifa', [(.31, 'head', .8), (.53, 'headL', .9), (.83, 'low', 1), (1.23, 'body', 1), (1.51, 'body', 1.1), (1.83, 'head', 1.2)], 2.68, 2.6, 0, .45, .9)
    mk('v_throw_Jini', [(.49, 'head', .8), (.85, 'body', 1.1)], 1.20, 1.4, 0, .15, .55, base=held); mk('v_ulti_Jini', [(1.20, 'head', .9), (1.46, 'head', 1), (1.63, 'headL', 1.1), (1.86, 'low', 1.1), (2.12, 'body', 1.2)], 3.00, 2.6, 0, .45, .9)
    mk('v_throw_Kristin', [(.40, 'head', 1.2)], .99, 1.1, 0, 0, .5, base=held); mk('v_throw_Brittany', [(.36, 'body', 1.2)], .93, 1.1, 360, .12, .6, base=held); mk('v_throw_Ruth', [(.30, 'body', 1.1), (.60, 'body', 1.2)], .99, 1.0, 0, .30, .62, base=held)
    mk('v_ulti_Kristin', [(.70, 'head', 1), (1.06, 'head', 1), (1.40, 'head', 1.2), (1.82, 'head', 1.3)], 3.03, 3.0, 360, .50, .9); mk('v_ulti_Brittany', [(.35, 'low', 1), (.79, 'body', 1.1), (1.27, 'headL', 1.2), (2.07, 'body', 1.3)], 3.17, 2.4, -720, .55, .9); mk('v_ulti_Ruth', [(.34, 'head', .8), (.58, 'headL', .9), (.84, 'body', 1), (1.10, 'headL', 1.1), (1.40, 'head', 1.3)], 2.79, 1.5, 0, .85, 1.0)
    # slams: root yaw -90 turns the canonical "lying" pose across the attacker's arms
    tip = P(LIE, hip=(0, .86, 0), hr=(0, -34, 0), sp=(0, 10, 0), hd=(0, 14, 0), lf=(.12, .22, .36), rf=(-.12, .28, .34), lfr=(6, -10), rfr=(-6, -10)); C['v_throw_Sherlyn'] = dict(keys=[(0, held), (.28, P(held, hip=(0, .86, -.02))), (.46, tip), (.66, hang(1.16)), (.88, hang(1.19)), (1.06, P(LIE, lf=(.14, .18, .78), rf=(-.12, .14, .72))), (1.18, P(LIE, hip=(0, .165, 0), lf=(.14, .06, .8), rf=(-.12, .05, .74))), (1.34, LIE), (1.7, LIE)], root=[(0, 0, 0, 0), (.28, 0, .04, 0), (.66, 0, .33, -90), (.90, 0, .33, -90), (1.06, 0, .16, -90)], hold=True)
    def shoulder(y): return P(LIE, hip=(0, y, 0), sp=(0, -26, 0), hd=(0, -20, 0), lh=(.28, .12, -.16), rh=(-.28, .14, -.16), le=(1, 0, .3), re=(-1, 0, .3), lf=(.12, y - .46, .56), rf=(-.12, y - .40, .55), lfr=(6, -20), rfr=(-6, -20))
    imp = P(LIE, lf=(.14, .50, .66), rf=(-.12, .44, .62), hd=(0, -16, 0), lh=(.36, .04, -.04), rh=(-.38, .10, -.04))   # back hits the floor, the legs whip over
    bomb = []
    for i in range(1, 6):                                                          # driven down: faster every frame, flat on the back at 3.47
        s = i / 5; p = mixw(hang(1.99), imp, min(1, s * 1.25)); p['hip'] = (0, 1.99 - (1.99 - LIE['hip'][1]) * s * s, 0); bomb.append((3.31 + .16 * s, p))
    C['v_ulti_Sherlyn'] = dict(keys=[(0, st), (.40, st), (.48, react_pose(st, 'body', 1.2)), (.70, P(tip, hip=(0, 1.05, 0), lf=(.12, .45, .36), rf=(-.12, .5, .34))), (.96, shoulder(1.63)), (1.6, add(shoulder(1.64), lh=(.06, 0, -.02), rh=(-.06, 0, -.02))), (2.3, add(shoulder(1.64), lh=(.08, .03, -.02), rh=(-.08, .03, -.02))), (2.64, shoulder(1.63)), (2.95, hang(1.90)), (3.20, hang(1.91)), (3.31, hang(1.99))] + bomb + [(3.59, P(LIE, hip=(0, .25, 0), lf=(.14, .34, .74), rf=(-.12, .28, .70), hd=(0, 6, 0))), (3.71, P(LIE, lf=(.14, .02, .80), rf=(-.12, .02, .74))), (3.78, add(LIE, hip=(0, -.008, 0), sp=(0, -3, 0))), (3.95, LIE), (4.5, LIE)], root=[(0, 0, 0, 0), (.48, 0, .03, 0), (.96, 0, .70, -90), (3.20, 0, .70, -90), (3.31, 0, .72, -90), (3.40, 0, .36, -90), (3.47, 0, .05, -90)], hold=True)
    return C
def clips(who):
    import wrestle
    st = ST[who]; C = common(st, who); C.update(uniq(who, st)); C.update(pair_attacks(who, st)); C.update(pair_victims(st)); C.update(wrestle.attacks(who, st)); C.update(wrestle.victims(st))   # SmackDown-style grapples, ground game, pin
    # interrogation room: both fists hold the name board in front of the chest, a slow breath
    mug = P(STAND, lh=(.17, -.07, .26), rh=(-.17, -.07, .26), le=(1, -.8, -.1), re=(-1, -.8, -.1), lt=10., rt=10., lg=.9, rg=.9, hd=(0, -3, 0))
    C['mugshot'] = dict(keys=[(0, mug), (1.6, add(mug, hip=(0, -.005, 0), sp=(0, 1.5, 0), lh=(0, .006, 0), rh=(0, .006, 0))), (3.2, mug)], loop=True)
    C.update(mocap(who, C, st))                                                      # recorded moves: ../mocap_pipeline/clips/*.json
    if who == 'Jini':                                                            # the cigarette sits between the fingers: never close that fist
        for n, c in C.items():
            if n[:3] not in ('wpn', 'wTh', 'pic'): c['keys'] = [(t, P(p, rg=min(p['rg'], .3))) for t, p in c['keys']]   # a weapon needs the fist
    return C

def lead(p):
    """which foot is in front: 'l' or 'r' (feet in root space, z = toward the opponent)"""
    z = lambda f: f[-1]
    return 'l' if z(p['lf']) > z(p['rf']) else 'r'
def mirror(m):
    """a recorded clip seen in a mirror: left and right swap, x and the turns about the vertical change sign"""
    SW = dict(lh='rh', rh='lh', le='re', re='le', lt='rt', rt='lt', lw='rw', rw='lw', lg='rg', rg='lg', lf='rf', rf='lf', lfr='rfr', rfr='lfr', lk_='rk_', rk_='lk_')
    def flipv(k, v):
        if k in ('hr', 'sp', 'hd'): return [-v[0], v[1], -v[2]]                 # yaw, pitch, roll
        if k in ('lfr', 'rfr'): return [-v[0], v[1]]
        if isinstance(v, list) and v and isinstance(v[0], str): return [v[0], -v[1]] + list(v[2:])
        if isinstance(v, list) and len(v) == 3: return [-v[0]] + list(v[1:])
        return v
    m = dict(m); m['keys'] = [[t, {SW.get(k, k): flipv(k, v) for k, v in p.items()}] for t, p in m['keys']]
    m['root'] = [[r[0], -r[1], r[2], -r[3]] for r in m['root']]
    m['contacts'] = [dict(c, limb={'l': 'r', 'r': 'l'}[c['limb'][0]] + c['limb'][1:]) for c in m.get('contacts', [])]
    return m
def mocap(who, C, st=None):
    """clips recorded from video by mocap_pipeline/video2clip.py. Same name as an authored clip: the motion is replaced, its hit frames and cancel time stay."""
    import glob, json, os
    out = {}
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mocap_pipeline', 'clips', '*.json'))):
        n = os.path.splitext(os.path.basename(f))[0].split('@')[0]; m = json.load(open(f))   # heavy@Jacob.json = clip "heavy", so each fighter can have its own
        if m.get('who') and who not in m['who']: continue
        tup = lambda v: tuple(v) if isinstance(v, list) else v
        if st is not None and m.get('stance', 'auto') == 'auto' and lead(st) != lead(m['keys'][0][1]): m = mirror(m)   # southpaw recording, orthodox fighter (or the reverse)
        c = dict(keys=[(t, {k: tup(v) for k, v in p.items()}) for t, p in m['keys']], root=[tuple(r) for r in (sorted({r[0]: r for r in m['root']}.values()))], mocap=True, loop=m.get('loop', False))
        if st is not None and any(m.get('blend', [0, 0])): c['stance'], c['blend'] = st, list(m['blend'])   # build.bake eases the ends into this fighter's stance
        old = C.get(n, {}); dur = m['keys'][-1][0]
        for k, v in old.items():
            if k not in ('keys', 'root', 'jolt'): c.setdefault(k, v)
        if 'hits' in m: c['hits'] = m['hits']
        elif old.get('hits') and m.get('contacts'):                              # the old blows, moved to where the recording's fists and feet land
            H = sorted(old['hits'], key=lambda h: h['t']); K = [x['t'] for x in m['contacts']]
            if len(K) >= len(H):
                K = K[:len(H)]; c['hits'] = [dict(h, t=round(k, 3)) for h, k in zip(H, K)]
                odur = max(t for t, _ in old['keys']); want = odur - H[-1]['t']; got = dur - K[-1]
                if got < want - .02:                                             # the recording recovers faster than the game's move: slow its recovery, keep the balance
                    f = min(want / got, 1.5); tw = lambda t: t if t <= K[-1] else K[-1] + (t - K[-1]) * f - (f - 1) * .06 * (1 - np.exp(-(t - K[-1]) / .06))   # eases into the slower rate
                    c['keys'] = [(tw(t), p) for t, p in c['keys']]; c['root'] = [(tw(r[0]),) + tuple(r[1:]) for r in c['root']]; dur = c['keys'][-1][0]
                if 'cancel' in old: c['cancel'] = round(min(dur, max(K[-1] + .06, old['cancel'] + K[-1] - H[-1]['t'])), 3)
            else: print(f'  mocap {n}: {len(K)} strikes found in the recording, {len(H)} needed: kept the old hit times, give --hits', flush=True)
        c.setdefault('hits', []); c['cancel'] = min(c.get('cancel', dur), dur)
        if old and old.get('hits') and 'hits' not in m and max(h['t'] for h in c['hits']) > dur: print(f'  mocap {n}: the recording ({dur:.2f}s) is shorter than its last hit frame ({old["hits"][-1]["t"]}s): give --hits', flush=True)
        out[n] = c
    return out
