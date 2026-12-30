"""Source: https://hd-epic.github.io/ (dataset) | 1475–1480.3 s | Licence: CC BY-NC 4.0

HD-EPIC P02-20240211-111822, 1475–1480.3 s (CC BY-NC 4.0, non-commercial).
At 1408 px the dark rim is ~385 px against ~440 for the outer pan,
handle ~52. Assume 240/210 mm rims, 28 mm grip and 160 mm small pan.
Estimated profiles, weights, and folded thickness. Rigid folded mitts.
Pans staged on the worktop instead of held and retrieved from the cupboard.
"""
import numpy as np
from scipy.spatial import cKDTree
from engine.materials import loose

density=dict(nonstick=2.7,porcelain=2.7,ceramic=2.7,arcade_steel=2.7,arcade_gold=2.7,arcade_black=.75)
scene=dict(task='nested_skillets',hands=2,physics=dict(iterations=12,relax=4),exposure=.38,head=[0,-.68,.81],
    title=('Nest the frying pans upright and level on the counter, largest on the bottom and smallest on top. '
           'Leave the blue mitt flat under the dark pan and the cream mitt flat under the small white pan, '
           'both centred inside the pans they protect. Leave both hands clear.'),
    objects=[dict(name='large',model='copper_skillet',at=[0,0,0],yaw=135,dense=density,**loose('metal',.59)),
             dict(name='middle',model='graphite_skillet',at=[0,-.242,0],dense=density,**loose('metal',.43)),
             dict(name='small',model='egg_skillet',at=[0,.221,0],yaw=180,dense=density,**loose('metal',.31)),
             dict(name='blue',model='navy_mitt',at=[.204,-.154,0],**loose('cloth',.052)),
             dict(name='cream',model='oatmeal_mitt',at=[-.20,.122,0],**loose('cloth',.044)),
             dict(name='counter',model='nesting_kitchen',at=[0,0,0])],
    views=[dict(eye=(.08,-.62,.99),target=(0,-.02,.035),fov=51),
           dict(eye=(-.33,-.67,.48),target=(0,0,.04),fov=60)])


def hands_clear(r):
    work=np.vstack([r.points(o['name']) for o in scene['objects'] if 'mass' in o])
    hands=np.vstack([r.points(part+suffix) for suffix in ('', '2')
                     for part in ('hand','jaw_left','jaw_right')])
    return cKDTree(work).query(hands,distance_upper_bound=.025)[0].min()>.025


def success(r):
    checks={}
    for outer,mitt,inner in [('large','blue','middle'),('middle','cream','small')]:
        a=r.local(r.frame(mitt)[1],outer)
        b=r.local(r.frame(inner)[1],outer)
        checks[mitt]=(np.linalg.norm(a[:2])<.018 and abs(a[2]-.004)<.002 and r.tilt(mitt)<3)
        checks[inner]=(np.linalg.norm(b[:2])<.015 and abs(b[2]-.020)<.002 and r.tilt(inner)<2.5)
    return dict(**checks,level=r.tilt('large')<2 and abs(r.frame('large')[1][2])<.002,
                still=max(r.speed(o['name']) for o in scene['objects'][:-1])<.015,
                clear=hands_clear(r))
