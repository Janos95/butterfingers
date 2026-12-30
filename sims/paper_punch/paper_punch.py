"""Source: https://tube-enseignement-professionnel.apps.education.fr/w/23299026-fc11-4165-b656-c8af057108d9 | 0–53 s | Licence: CC BY-NC 4.0

chain. Put a small machined paper punch together, upside down in its press block: pin, spring, bush, base plate, screw.

Recording: "DT - Assemblage Perforatrice - TP Micro", tube-enseignement-professionnel.apps.education.fr, 0 to 53 s (CC BY-NC 4.0): the exploded drawing and the order of the steps, seen as pictures of the parts lying on the table and as
film at the press, where the body lies upside down in an aluminium block. Letters: a pin with its long thin end down in the body's bore, b spring round it on its collar, c bush over the pin into the bore, its flange flush,
d base plate on the body with its oval boss in the oval recess, e screw through the plate at least three turns into the body.
Sizes: proportions from the drawing and the pictures, the fingers in the film as the measure (+-15 %): body 70 x 34 x 32 mm, pin 6 and 8 mm thick with a collar of 13, M6 screw. Room: pin .25 and .5 mm a side, bush .2 (its hole .4), boss .2, screw .55 (all assumed).
Hidden: spring and pin once the bush is on, all of it once the plate is on; a spring left out shows nowhere then.
STAND-INS: the spring is stiff and has .3 mm of room at rest (it is only pressed in use); the bush slides in and is held by the plate, in the film a press forces it in; the body is fixed in the block; the thin end of the pin has no thread and the knob that
goes on it is left out; the screw is turned by its knurled head and need not be tight.
THE PATH IS OURS, one Franka hand.
"""
import numpy as np

from engine.materials import loose

H, PUNCH, SCREW = .072, -.014, .019                      # the body's face over the table, the axes of pin and screw along it
Q = .70710678
FREE = ('pin', 'spring', 'bush', 'base', 'screw')

scene = dict(
    title='Put the paper punch together in the body that lies upside down in the metal block: the pin with its long thin end down in the round bore, the spring around the pin, the brass bush over both with its flange flush, then the base plate flat on the body with its boss in the oval recess, and the screw through the plate, turned in by at least three turns',
    task='paper_punch', exposure=.8, metric_contacts=True, physics=dict(rigid_margin=.0002, iterations=8, fixed_steps=1), objects=[
        dict(name='pin', model='punch_pin', at=[-.0892, -.110, .00678], quat=[0, .74905, 0, .66252], **loose('metal', .016)),
        dict(name='spring', model='punch_spring', at=[-.090, -.160, .00602], quat=[0, Q, 0, Q], **loose('metal', .002)),
        dict(name='bush', model='punch_bush', at=[-.030, -.150, .0040], **loose('metal', .005)),
        dict(name='base', model='punch_base', at=[.060, -.150, .0170], quat=[-Q, 0, 0, Q], **loose('metal', .19)),
        dict(name='screw', model='punch_screw', at=[.1142, -.095, .0054], quat=[0, -.75436, 0, .65646], thread_mu=.15, **loose('metal', .010)),
        dict(name='thread', model=('metric_nut', dict(d=.006, pitch=.001, height=.008, flats=.0094, play=.00015)), at=[SCREW, 0, H-.0112], thread_fixed=True),
        dict(name='body', model='punch_body', at=[0, 0, H]),
        dict(name='table', model='punch_table', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.6, floor='grey', back='white', left='white')), at=[0, 0, -.70]),
    ],
    views=[dict(eye=(.24, -.36, .34), target=(0, -.05, .05), fov=45), dict(eye=(-.20, -.25, .30), target=(0, -.02, .06), fov=40)],
)


def success(r):
    out, more = {}, {}
    at = {n: r.frame(n) for n in FREE}
    lean = {n: float(np.degrees(np.arccos(np.clip(R[2, 2]*(-1 if n == 'screw' else 1), -1, 1)))) for n, (R, _) in at.items()}
    side = {n: float(np.hypot(p[0]-(PUNCH if n in FREE[:3] else SCREW), p[1])) for n, (_, p) in at.items() if n != 'base'}
    z = {n: float(p[2]-H) for n, (_, p) in at.items()}
    c = at['spring'][1]+at['spring'][0][:, 2]*.007       # the spring's middle; either end may be up
    out['pin_in'] = side['pin'] < .0010 and lean['pin'] < 4 and abs(z['pin']+.026) < .0010
    out['spring_round_it'] = bool(np.hypot(c[0]-PUNCH, c[1]) < .0020 and abs(c[2]-H+.016) < .0010)
    out['bush_flush'] = side['bush'] < .0010 and lean['bush'] < 2 and abs(z['bush']+.0045) < .0006
    out['plate_flat'] = lean['base'] < 1 and abs(z['base']) < .0005 and abs(at['base'][1][0]) < .0010 and at['base'][0][0, 0] > .999
    out['screw_in'] = side['screw'] < .0008 and lean['screw'] < 3 and z['screw'] < .0130
    out['still'] = max(r.speed(n) for n in FREE) < .01
    out['released'] = r.released(*FREE, clearance=.010)
    return {k: bool(v) for k, v in out.items()} | dict(pin_mm=1e3*z['pin'], spring_mm=1e3*float(c[2]-H), bush_mm=1e3*z['bush'], plate_mm=1e3*z['base'], screw_mm=1e3*z['screw'], screw_lean=lean['screw'])
