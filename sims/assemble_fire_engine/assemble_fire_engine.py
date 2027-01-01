"""Source: https://huggingface.co/datasets/pablovela5620/assembly101-720p/resolve/main/videos/av1-720-new/nusar-2021_action_both_9076-a20_9076_user_id_2021-02-12_110652/C10115_rgb_low.mp4#t=264,375 | 264–375 s | Licence: CC BY-NC 4.0

Sener et al., Assembly101 a20, overhead camera C10115. Build the rear body before adding the cab and wheels.
Estimated against a 45 mm wheel: 190 x 96 mm chassis, 104 mm sides, 36 mm door leaves.
Heights, underside, locating ribs, hinge drag and hollow plastic weights estimated.
The right hand steadies the loose chassis at the cab while the left shuts the doors.
Assume 135 g of hollow plastic. Dry fit without screws or flipping the chassis.
Loose sides and partition staged upright, doors open, parts spaced for the gripper.
"""
import numpy as np

from engine.materials import hinge, loose
from tools.run import path

# name, start XY, fitted XYZ relative to chassis, mass (g)
PARTS = {
    'seat': ((117, 92), (-55, 11, 20), 9),
    'bench': ((162, 4), (-46, -14, 20), 13),
    'partition': ((155, -82), (4, 0, 20), 8),
    'near': ((-44, -149), (-27, -38, 20), 34),
    'far': ((-44, 149), (-27, 38, 20), 34),
    'roof': ((82, -172), (-27, 0, 72), 42),
}


def part(name, start, mass):
    obj = dict(name=name, model='fire_'+name, at=[start[0]/1000, start[1]/1000, .0002],
               **loose('plastic', mass/1000))
    if name in ('near', 'far'):
        obj.update(model=('fire_side', dict(s=1 if name == 'far' else -1)),
                   joints=dict(door=hinge(.007, .036, 'fold', angle=68., mu=.25)))
    return obj


scene = dict(
    task='assemble_fire_engine', hands=2, exposure=.12,
    title=('Build the toy fire engine on the grey chassis. Leave the end with four round sockets clear. '
           'In the rear pockets seat the small yellow block with its boss toward the cab, the long yellow '
           'bench beside it and the window divider upright across the chassis in front of both. Fit the red '
           'walls in the side channels with white stripes out and doors at the back. Lower the ribbed roof '
           'flat onto both walls with the yellow strip at the back. Swing both doors shut and leave both hands clear.'),
    objects=[dict(name='chassis', model='fire_chassis', at=[0, 0, .0001], **loose('plastic', .135)),
             *[part(n, p, m) for n, (p, _, m) in PARTS.items()],
             dict(name='table', model='ambulance_table', at=[0, 0, 0])],
    views=[dict(eye=(-.41, -.50, .53), target=(.01, -.02, .025), fov=43),
           dict(eye=(-.15, .12, .72), target=(0, 0, .02), fov=43)],
)


def success(r):
    result = {}
    frame, origin = r.frame('chassis')
    for n, (_, xyz, _) in PARTS.items():
        a, p = r.frame(n)
        d = p*1000-xyz
        relative = frame.T @ (p-origin)*1000-xyz
        result[n] = bool(max(abs(d[:2])) < 4 and abs(d[2]) < 2 and a[2, 2] > .995 and a[0, 0] > .99
                         and max(abs(relative[:2])) < 4 and abs(relative[2]) < 2)
        result[n+'_mm'] = float(np.linalg.norm(d))
    for side in ('near', 'far'):
        angle = r.angle(side+'/door')
        result[side+'_closed'] = abs(angle) < 8
        result[side+'_degrees'] = angle
    names = ('chassis', *PARTS)
    return dict(result, released=r.released(*names), still=max(r.speed(n) for n in names) < .02)


def demo():
    across = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    keys = []

    def move(dt, x, y, z, gap, rot=across):
        keys.append(((keys[-1][0] if keys else 0)+dt, np.array([x, y, z])*.001, rot, gap*.001))

    def carry(name, width, height, offset=0, rot=across):
        (x, y), (a, b, z), _ = PARTS[name]
        x, a = x+offset, a+offset
        wide, shut = width+14, width-5
        move(.92 if keys else 0, x, y, 155, wide, rot)
        move(.53, x, y, height+23, wide, rot)
        move(.24, x, y, height, wide, rot)
        move(.30, x, y, height, shut, rot)
        move(.16, x, y, height, shut, rot)
        move(.60, x, y, height+100, shut, rot)
        move(.83, a, b, height+100, shut, rot)
        move(.45, a, b, height+z+10, shut, rot)
        move(.25, a, b, height+z+1, shut, rot)
        move(.12, a, b, height+z+1, shut, rot)
        move(.30, a, b, height+z+1, wide, rot)
        move(.56, a, b, 155, wide, rot)

    carry('seat', 36, 13, rot=np.eye(3))
    carry('bench', 60, 17, rot=np.eye(3))
    carry('partition', 38, 22)
    carry('near', 12, 39, -12)
    carry('far', 12, 39, -12)
    carry('roof', 46, 24)
    # Brace the exposed end while the other hand folds the rear doors.
    start = keys[-1][0]
    move(.65, 90, 0, 132, 34)
    move(.60, 63, 0, 45, 22)
    move(.36, 63, 0, 26.5, 22)
    move(2.5, 63, 0, 26.5, 22)
    move(.70, 161, 0, 155, 50)
    right = path(keys)

    keys = []
    move(0, -200, 0, 173, 80)
    move(start, -200, 0, 173, 80)
    move(.75, -110, 0, 145, 80)
    move(.80, -110, 0, 58, 80)
    move(.58, -114, 0, 58, 31)
    move(.46, -106, 0, 58, 21)
    move(.45, -95.5, 0, 58, 21)
    move(.20, -95.5, 0, 58, 21)
    move(.34, -147, 0, 58, 21)
    move(1.23, -147, 0, 165, 60)
    return np.concatenate([right, path(keys)], axis=1)
