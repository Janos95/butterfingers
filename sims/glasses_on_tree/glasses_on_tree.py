"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val (dataset) | 3–113.4 s | Licence: Apache-2.0

Hang six wine glasses upside down on a wire tree with six arms, one on each.

Film: lerobot/abc_130k_v3_val, episode 1397 (Apache-2.0): two YAM arms do it, the right one hangs all six. Measured from the arms' joint angles and the camera: arms' curls 100 to 112 mm from the hub, glasses about 180 mm tall, foot
72 mm (64 to 85), order and places of the glasses on the table. The stem has 7 to 8 mm on each side in the curl; the bowls of neighbours nearly touch, so the last glass pushes its neighbour aside by up to 26 mm.
Guesses: weights (glass 65 g, tree 620 g), friction, height of the hub (+-40 mm), the bend of the trunk. STAND-IN: one Franka hand instead of two YAM arms; the path is ours.
"""
import numpy as np

from engine.materials import loose

RACK, TURN = (.08, .06), 36.                              # under the hub; the board's long side
HOOKS = np.radians(TURN+np.array([-80, -25, 24, 87, 138, 204]))         # the six arms seen from above, as in models/glass_tree.py
HUB = .345                                                # height of the wires
TEAL, GREEN, ORANGE, PINK, RED = (.06, .46, .56), (.36, .72, .16), (.86, .50, .04), (.80, .06, .36), (.80, .05, .04)
START = dict(blue=(-.132, -.088, TEAL), green=(-.171, -.211, GREEN), orange=(-.154, -.296, ORANGE), green2=(-.252, -.334, GREEN), pink=(-.272, -.134, PINK), red=(-.370, -.173, RED))      # from the middle of the board
GLASSES = tuple(START)

scene = dict(
    title='Hang all six wine glasses upside down on the gold wire tree: one on each of its six arms, with the stem inside the curl at the end of the arm and the foot lying on top of the wire. Then let go and take the hand away', task='abc130k_1397',
    exposure=.8, clearance=8.,
    objects=[
        *[dict(name=n, model=('tinted_glass', dict(rgb=c)), at=[RACK[0]+x, RACK[1]+y, .0002], **loose('plastic', .065)) for n, (x, y, c) in START.items()],
        dict(name='tree', model='scroll_stand', at=[*RACK, .0002], yaw=TURN, **loose('wood', .62)),
        dict(name='booth', model='assembly_bay', at=[0, 0, 0]),
        dict(name='room', model='stemware_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.10, -.75, .75), target=(-.02, -.02, .12), fov=52), dict(eye=(.60, -.45, .55), target=(.02, .0, .15), fov=50)],
)


CURL = np.array([(.065, -.027), (.100, -.035), (.121, -.027), (.129, -.005), (.123, .013), (.108, .022), (.093, .019), (.0865, .008)])      # the loop of an arm, seen from above; the stem must be inside


def _inside(p, loop):
    x, y, c = *p, False
    for (a, b), (d, e) in zip(loop, np.roll(loop, -1, 0)):
        if (b > y) != (e > y) and x < (d-a)*(y-b)/(e-b)+a:
            c = not c
    return c


def success(r):
    arm = {}
    for n in GLASSES:
        R, p = r.frame(n)
        up = -R[:, 2]                                    # from the bowl to the foot
        at = r.local(p+R[:, 2]*.004, 'tree')             # the stem just under the foot, seen from the tree
        if up[2] > .85 and -.006 < at[2]-HUB < .014:     # the foot lies on the wire: upright, 4 mm of foot and 2 of wire above the wire's middle
            for k, a in enumerate(HOOKS-np.radians(TURN)):
                c, s = np.cos(a), np.sin(a)
                if _inside((c*at[0]+s*at[1], -s*at[0]+c*at[1]), CURL):
                    arm[n] = k
    return dict(all_hang=len(arm) == 6, one_on_each_arm=len(set(arm.values())) == 6, tree_stands=r.tilt('tree') < 8, still=max(r.speed(n) for n in GLASSES) < .10,
                released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in GLASSES) > .03, hanging=len(set(arm.values())))
