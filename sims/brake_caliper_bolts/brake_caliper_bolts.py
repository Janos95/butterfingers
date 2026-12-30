"""Source: https://tube-enseignement-professionnel.apps.education.fr/videos/watch/ab619561-108e-41d1-b6bd-ab1c8f5d3405 | 210–222 s | Licence: CC BY-NC 4.0

chain. Put the brake caliper over the pads on the disc and start both of its bolts in the guide pins.

Recording: "Tp 2E1 - Plaquette Et Disque De Frein", tube-enseignement-professionnel.apps.education.fr, 210 to 222 s (CC BY-NC 4.0). A mechanic lays the caliper over both pads, holds it with one hand and turns the upper bolt into its
guide pin with the fingers of the other, then the lower one. World: on the bench, x along the axle (outwards), y towards the axle, the pins' axes in the plane y = 0.
Sizes: disc 280 x 24 (usual for this car), all else from the picture with the disc's thickness as the measure, +-10 %. Bolt M8 x 1.25, 22 long, the last 12 threaded, holes of the ears 8.4 mm, pads .7 mm free on either side, caliper 2.2 kg: assumed.
Laid down, the caliper rests on the lower tube of the carrier, 1.5 mm too low for its bolts: it has to be held up while the first one is started, and nothing shows the pin's thread behind the ear.
STAND-INS: the disc, its carrier and pads stand on a bench stand instead of in the car; the guide pins are fixed (in the car they slide in their boots); the brake hose is left out; the bolts wait in a holder. The film goes on with a ratchet, which is left out.
THE PATH IS OURS, two Franka arms.
"""
import numpy as np
from engine.materials import loose

UP, HIGH = .260, .100                                    # the axle over the bench, the pins over and under it
PIN = -.0365                                             # x of the pins' faces
D, PITCH, LONG = .008, .00125, .022
GRIP = np.array([-.032, -.0245, 0.])                     # where the right hand holds the caliper, by the rib over its cylinder
START = np.array([-.005, -.150, UP+.020])
HOLDER = np.array([-.270, -.060])
X = [0., .70710678, 0., .70710678]                       # z of the bolts and pins laid along +x

scene = dict(title='Put the brake caliper that the right hand holds over both brake pads on the disc, take the two bolts from the holder and start them by hand in the guide pins, through the holes in the two ears of the caliper: the upper and the lower bolt each at least two turns in. Then let go with both hands',
    task='brake_caliper_bolts', hands=2, holding=.062, exposure=1.3, metric_contacts=True, objects=[
    dict(name='caliper', model='brake_caliper', at=START.tolist(), **loose('metal', 2.2)),
    dict(name='bolt_a', model='m8_bolt', at=[HOLDER[0], HOLDER[1]-.030, .0361], quat=[1, 0, 0, 0], thread_mu=.15, **loose('metal', .016)),
    dict(name='bolt_b', model='m8_bolt', at=[HOLDER[0], HOLDER[1]+.030, .0361], quat=[1, 0, 0, 0], thread_mu=.15, **loose('metal', .016)),
    *[dict(name=n, model=('metric_nut', dict(d=D, pitch=PITCH, height=.012, flats=.015, play=.00018)), at=[PIN, 0, UP+s*HIGH], quat=X, thread_fixed=True) for n, s in (('pin_upper', 1), ('pin_lower', -1))],
    dict(name='brake', model='brake_disc', at=[0, 0, UP]),
    dict(name='holder', model='bolt_stand', at=[*HOLDER, 0]),
    dict(name='table', model='table', at=[0, -.19, 0]),
    dict(name='room', model='room', at=[0, 0, 0])],
    views=[dict(eye=(-.36, -.70, .56), target=(-.12, -.02, .21), fov=46), dict(eye=(-.42, -.20, .46), target=(-.05, 0, .26), fov=40)])


def success(r):
    R, p = r.frame('caliper')
    out = dict(caliper_seated=bool(np.linalg.norm(p-[0, 0, UP]) < .0025 and np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))) < 1.5))
    deep = {}
    for n, s in (('upper', 1), ('lower', -1)):           # either bolt may go into either pin
        best = -1.
        for b in ('bolt_a', 'bolt_b'):
            Q, q = r.frame(b); tip = q+LONG*Q[:, 2]; off = np.hypot(tip[1], tip[2]-UP-s*HIGH)
            if off < .0008 and Q[0, 2] > .9975: best = max(best, tip[0]-PIN)
        deep[n] = best
        out[n+'_started'] = bool(best > .0030)           # the first thread catches at about .5 mm, two turns are 2.5 mm
    return dict(**out, released=r.released('caliper', 'bolt_a', 'bolt_b', clearance=.010), still=bool(max(r.speed(b) for b in ('caliper', 'bolt_a', 'bolt_b')) < .01),
                upper_mm=1e3*float(deep['upper']), lower_mm=1e3*float(deep['lower']), off_mm=1e3*float(np.linalg.norm(p-[0, 0, UP])))
