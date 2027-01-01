"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val/resolve/main/videos/observation.images.top/chunk-000/file-017.mp4#t=1158.233,1253.233 | 1158.233–1253.233 s | Licence: Apache-2.0

XDOF ABC-130k validation episode 339, 3–98 s. Empty the red tray onto the cake stand.
The right gripper acts as the tongs. Scripted from the overhead and right wrist views.
Estimated from a 31 cm tray: roughly 5 cm toy doughnuts, 13 cm shelf spacing.
The light plastic cakes are simplified, including the small shaped biscuit as a wafer.
Masses estimated for hollow toys. Pieces spaced for the Franka fingers.
"""
import numpy as np

from engine.materials import loose
from tools.run import path

# Name, shape, colour, centre on the tray (mm), mass (g), grip width (mm).
pieces = [
    ('berry', 'slice', (.99, .43, .54), 103, 14, 18, 38),
    ('lemon', 'ring', (1., .81, .09), 74, 79, 19, 47.4),
    ('vanilla', 'ring', (.99, .96, .88), 0, 79, 19, 47.4),
    ('blue', 'ring', (.1, .69, .95), -74, 79, 19, 47.4),
    ('rose', 'slice', (.93, .23, .34), -103, 14, 18, 38),
    ('matcha', 'slice', (.47, .78, .22), -74, -51, 18, 38),
    ('grape', 'slice', (.63, .42, .88), 0, -51, 18, 38),
    ('orange', 'bun', (.99, .51, .09), 74, -51, 20, 46),
    ('cracker', 'cookie', (.99, .77, .32), 34, 14, 11, 36),
    ('butter', 'wafer', (.97, .64, .17), -34, 14, 10, 28),
    ('honey', 'wafer', (.99, .76, .28), 0, -109, 10, 28),
]
TRAY = .19
STAND = .509
TIERS = (.010, .137, .264)
RADII = (.140, .116, .090)

scene = dict(
    title='Move all eleven pastries from the red tray onto the cake stand with the gripper. Use all three tiers and let go.',
    task='fill_cake_stand', exposure=1.,
    objects=[
        dict(name=name, model=('play_pastry', dict(kind=kind, rgb=rgb)),
             at=[x/1000, TRAY+y/1000, .0065], **loose('plastic', mass/1000))
        for name, kind, rgb, x, y, mass, width in pieces
    ] + [
        dict(name='stand', model='cake_stand', at=[0, STAND, .0002], **loose('plastic', .59)),
        dict(name='tray', model='pastry_tray', at=[0, TRAY, .0002], **loose('lacquer', .30)),
        dict(name='table', model='table', at=[0, .12, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.42, -.43, .63), target=(0, .346, .108), fov=42),
           dict(eye=(-.48, -.13, .49), target=(0, .36, .106), fov=53)],
)


def success(r):
    occupied = set()
    result = {}
    for name, *_ in pieces:
        p = r.points(name, 'stand')
        xy = (p[:, :2].min(0)+p[:, :2].max(0))/2
        z = p[:, 2].min()
        tier = int(np.argmin(abs(np.asarray(TIERS)-z)))
        on = abs(z-TIERS[tier]) < .009 and np.linalg.norm(xy) < RADII[tier]-.005
        result[name] = on and r.speed(name) < .04 and r.released(name)
        if on:
            occupied.add(tier)
    return dict(**result, all_tiers=len(occupied) == 3, upright=r.tilt('stand') < 10)


def demo():
    from scipy.spatial.transform import Rotation

    keys = []

    def go(dt, p, rot, gap):
        keys.append((keys[-1][0]+dt if keys else 0., p, rot, gap))

    for i, (_, kind, _, x, y, _, width) in enumerate(pieces):
        tier = i//4
        yaw = [66, 22, -22, -66, -69, -23, 23, 69, 63, -63, 0][i]
        angle = np.deg2rad(yaw)
        radial = np.array([np.sin(angle), -np.cos(angle), 0])
        grasp = Rotation.from_euler('x', 34 if tier < 2 else 0, degrees=True).as_matrix() @ np.diag([-1., -1., 1.])
        place = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ grasp
        h = .015 if tier < 2 else .011
        pick = np.array([x/1000, TRAY+y/1000, .006+h])
        target = np.array([0, STAND, TIERS[tier]+h+.004]) + radial*(.104, .081, .055)[tier]
        above = pick+[0, 0, .092]
        via = np.array([np.sign(yaw)*(.181 if abs(yaw) > 45 else .080), .301, TIERS[tier]+h+.055])
        outside = target+radial*(.082 if tier < 2 else .053)+[0, 0, .035]
        opened, closed = (width+11)/1000, (width-5)/1000
        if not keys:
            go(0, above+[0, 0, .065], grasp, opened)
        go(.85, above, grasp, opened)
        go(.58, pick, grasp, opened)
        go(.20, pick, grasp, opened)
        go(.32, pick, grasp, closed)
        go(.22, pick, grasp, closed)
        go(.54, above, grasp, closed)
        go(.92, via, place, closed)
        go(.52, outside, place, closed)
        go(.40, target+[0, 0, .021], place, closed)
        go(.24, target, place, closed)
        go(.18, target, place, closed)
        go(.31, target, place, opened)
        go(.18, target, place, opened)
        go(.26, target+radial*.009+[0, 0, .031], place, opened)
        go(.36, outside, place, opened)
        go(.52, via, place, opened)
    go(.8, (0, .22, .27), grasp, opened)
    return path([(t*.68, p, rot, gap) for t, p, rot, gap in keys], soft=.08)
