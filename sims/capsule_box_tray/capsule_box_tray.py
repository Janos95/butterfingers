"""Source: https://holoassist.github.io/ (dataset) | 109.5–115.5 s, 188–194 s | Licence: CDLA-Permissive-2.0

Set the clear box for used capsules onto the back of the drip tray and slide both together into the coffee machine.

Recording: HoloAssist (CDLA-Permissive-2.0), z177-sep-05-22-nespresso, 109.5 to 115.5 s; the parts are seen better in z056-june-28-22-nespresso, 188 to 194 s. The person comes with the box in the hand, holds it by a side wall,
stands it in the tray before the machine, slides both in with the hand still on the box and pushes the last part at the tray's front.

Sizes: the machine is a Pixie, 111 x 326 x 235 mm (maker); all else in proportion to its width in three pictures (+-5 %): tray 100 mm wide, grid 92 mm long, box 93 x 96 mm, 70 to 88 mm high. Guesses: the play of the box in the
tray's rim (1.2 mm on each side) and of the tray between the machine's walls (1.5 mm), height of the rim (18 mm), weights, friction; nothing holds the box in the tray but the rim (hooks, if there are any, are not seen).
The path is ours (the source has no gripper).
"""
import numpy as np

from engine.materials import loose
from engine.compile import mat_quat

TRAY, YAW = (.035, -.134), 20.                           # where the tray stands at the start: its back 25 to 55 mm before the machine and askew, as in the video (+-15 mm, +-10 degrees)
LEAN = 30.                                               # how far the fingers lean from straight down, towards the machine
START = (.165, -.250, .200)                              # the finger tips at the start


def hand(lean=LEAN, yaw=0.):
    a, b = np.radians(lean), np.radians(yaw)
    x, z = np.array([np.cos(b), np.sin(b), 0]), np.array([np.sin(b)*np.sin(a), -np.cos(b)*np.sin(a), np.cos(a)])
    return np.column_stack([x, np.cross(z, x), z])


HOLD = np.array([.0455, .034, .060])                     # what of the box is between the finger tips: its right wall, before the middle
scene = dict(
    title='Stand the clear box flat in the back of the black drip tray. Seat the tray all the way in the coffee machine and let go.', task='capsule_box_tray', exposure=1.7, holding=.0021, clearance=1.2,
    objects=[
        dict(name='bin', model='clear_bin', at=(np.array(START)-HOLD).tolist(), **loose('plastic', .095)),
        dict(name='tray', model='black_tray', at=[*TRAY, 0], yaw=YAW, **loose('plastic', .21)),
        dict(name='machine', model='narrow_machine', at=[0, 0, 0], **loose('rubber', 2.9)),
        dict(name='cup', model='white_cup', at=[-.135, -.105, .0001], yaw=30., **loose('glaze', .33)),
        dict(name='bottle', model='detergent', at=[-.115, .36, 0], yaw=20.),
        dict(name='worktop', model='steel_worktop', at=[0, 0, 0]),
        dict(name='room', model='coffee_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.45, -.55, .55), target=(0, -.08, .05), fov=45), dict(eye=(-.35, -.50, .45), target=(0, -.05, .05), fov=45)],
)


def success(r):
    x, y, z = r.local(r.track('tray')[-1][:3], 'machine')
    u, v, w = r.local(r.track('bin')[-1][:3], 'tray')
    a, b = r.frame('bin')[0], r.frame('tray')[0]
    hand = min(np.linalg.norm(r.points('bin', 'hand'), axis=1).min(), np.linalg.norm(r.points('tray', 'hand'), axis=1).min())
    # The machine's stop is at 3 mm; the box stands in the rim when its floor lies on the tray's (3 mm), on the rim it would stand 18 mm high.
    return dict(tray_in=-.003 < y < .006 and abs(x) < .004 and abs(z) < .004, box_in_tray=.0015 < w < .0045 and abs(u) < .004 and -.002 < v < .005, box_flat=np.degrees(np.arccos(np.clip(a[:, 2] @ b[:, 2], -1, 1))) < 1.5,
                machine_stands=r.tilt('machine') < 2, cup_stands=r.tilt('cup') < 10, still=r.speed('tray') < .02 and r.speed('bin') < .02, let_go=hand > .02, tray_mm=1e3*y, box_mm=1e3*w)
