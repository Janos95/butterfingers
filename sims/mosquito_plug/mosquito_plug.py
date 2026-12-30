"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Replace_Mosquito_Liquid/resolve/main/videos/observation.images.head_stereo_left/chunk-000/file-000.mp4 | 46–122 s | Licence: Apache-2.0

chain, two arms. Change the refill of a mosquito plug: cap off, bottle into the heater, heater into the hanging power strip. Video: Unitree G1_Dex1_Replace_Mosquito_Liquid, episode 0, 46 to 122 s, Apache-2.0.

As in the film the full bottle stands left, the heater upright on the table at the right, the strip hangs from a hook on the wall; the used bottle stands at the wall, right of the strip (in the film nearer to the middle, where our arm would knock it over). The steps build on each other: hold the bottle, turn its cap off and lift it over the long wick;
lead the wick (7 mm) into the heating ring (8.2 mm) while the neck goes into its hole, set the thread, turn the heater down to the bottle's shoulder with new grips; take the whole out of the other hand and push its two blades into the slots (.3 mm of air a side) of a strip that swings on its hook.
A bottle set on askew or not screwed home hangs askew and drops off. Hidden: ring and thread inside the heater; the slots behind the heater while it goes in.
Sizes from the wrist films, scale from the blades (standard), +- 5 %. Guesses: pitch 3 mm and 1 turn of thread overlap, slots 6.9 x 2.1 mm, contact springs (four leaves of .8 mm bronze, by calculation about 5 N each), weights .066, .006, .055 and .36 kg.
STAND-IN: threads by their true shape, but computed for neck and hole only (engine/threads.py); wick rigid, liquid a solid; the strip's power lead is left out, its strain relief moves with the strip; contact springs only in the two lowest outlets; the used bottle has already been taken out (in the film this is the piece before).
Appearance from the head and both wrists. Fine print, adjacent bench, room and lighting are estimates.
Path: our own, 57 s with both arms; the strokes that turn the heater are 180 degrees and more, for the way back it is lifted off. Seen in the end: the plug sits 1 mm off the strip and hangs 2 degrees; the bottle still turns tighter by .3 degrees a second.
"""
import numpy as np

from engine import threads
from engine.spring_contacts import contact_bank
from engine.materials import loose, MU

SHOULDER = .0485                                             # as in library/mosquito_heater.py
ROWS, COLUMN, DEPTH, BLADE = (.050, .088, .126, .164), .0115, .030, .00635
WALL, STRIP = .220, np.array([.050, .2185, .050])
BOTTLE, HEATER, USED = np.array([-.070, .010]), np.array([.120, -.060]), np.array([.140, .120])
TIGHT = 122.                                                # turn at which ridge lies under ridge when the edge is on the shoulder
bronze = dict(young=110e9, density=8800, nu=.34, mu=MU['metal'], radius=.00025)
springs = [leaf for s in (-1, 1) for leaf in contact_bank(f'outlet{(s+1)//2}', [STRIP+[s*COLUMN, -DEPTH+.0080, ROWS[0]+k*BLADE] for k in (-1, 1)], [0, 1, 0], [0, 0, 1], gap=.0011, length=.015, width=.006,
                                                           thickness=.0008, material=bronze, parent='strip', across_cells=1)]
scene = dict(
    title='Change the refill of the white mosquito plug: the full green bottle, without its cap, is screwed all the way into the plug from below, and the plug is pushed fully into the lowest row of the power strip on the wall, bottle hanging down', task='mosquito_plug', hands=2, exposure=1., metric_contacts=True, physics=dict(iterations=16),     # with 4 rounds the plug crept out of its springs, .04 mm a second
    objects=[
        dict(name='bottle', model='mosquito_refill', at=[*BOTTLE, .0002], **loose('plastic', .066), **threads.seat(.0135, 1e5)),
        dict(name='cap', model='mosquito_refill_cap', at=[*BOTTLE, .0002+SHOULDER+.00005], yaw=TIGHT+4, thread_mu=.18, **loose('plastic', .006)),
        dict(name='heater', model='mosquito_heater', at=[*HEATER, .0002], yaw=12, thread_mu=.18, **loose('plastic', .055)),
        dict(name='strip', model='mosquito_strip', at=STRIP.tolist(), **loose('plastic', .36)),
        dict(name='used', model='spent_refill', at=[*USED, .0002], yaw=40, **loose('plastic', .035)),
        dict(name='wall', model=('hook_wall', dict(z=.050+.211+.0045-.0024)), at=[STRIP[0], WALL, 0]),
        dict(name='desk', model=('heater_desk', dict()), at=[0, WALL-.001, 0]),
        dict(name='room', model='plug_room', at=[0, 0, -.74]),
    ],
    sheets=springs,
    views=[dict(eye=(.10, -.55, .42), target=(.02, .05, .10), fov=48), dict(eye=(.50, -.15, .30), target=(.03, .08, .10), fov=48)],
)


def success(r):
    (B, b), (H, h), (S, s) = r.frame('bottle'), r.frame('heater'), r.frame('strip')
    sits = B.T @ (h-b)-[0, 0, SHOULDER]
    lean = lambda A, C: np.degrees(np.arccos(min(1, (A.T @ C)[2, 2])))
    tips = np.array([S.T @ (h+H @ np.array([0, .056, .020+k*BLADE])-s) for k in (-1, 1)])
    off = min(np.abs(tips[:, [0, 2]]-[[c*COLUMN, ROWS[0]+k*BLADE] for k in (-1, 1)]).max() for c in (-1, 1))
    free = min(np.linalg.norm(r.points(q, g), axis=1).min() for q in ('heater', 'bottle') for g in ('hand', 'hand2'))
    return dict(screwed_home=-.0008 < sits[2] < .0005 and np.hypot(*sits[:2]) < .001 and lean(B, H) < 1, in_slots=off < .0012, pushed_in=tips[:, 1].min() > .016-DEPTH-.0022, hangs=H[2, 2] > .98,
                still=max(r.speed(q) for q in ('bottle', 'heater', 'strip')) < .03, let_go=free > .01,
                open_mm=1e3*sits[2], depth_mm=1e3*(tips[:, 1].min()+DEPTH), off_mm=1e3*off)
