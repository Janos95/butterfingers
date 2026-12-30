"""Source: https://rh20t.github.io/ (dataset) | 0.1–41.7 s | Licence: CC BY-SA 4.0

Hang a clear glass mug that lies on its side mouth down over a prong of a wire cup rack.

Recording: RH20T, setup 2, episode 109 of its LeRobot copy (CC BY-SA 4.0). A robot takes the lying mug near its bottom, turns it mouth down and lowers it over the prong at the near right corner.
Measured by one fit of four of its cameras to the recorded places of the gripper (half a pixel): rack 218 x 121 mm, rod at 175 mm, six capped prongs, caps 52 mm to each side of the rod, 73 mm apart, tops 157 mm
over the board; mug 120 mm high, 85 mm wide at the rim, 68 at the bottom, handle reaching 72 mm from its axis; places and turns of both. The rim passes the rod with 3.7 mm when the mug hangs centred.
Guesses: glass 3 mm thick with a 8.5 mm bottom, weights (.33 and .42 kg), the wire's thickness, friction, room, which way the handle leans on the board. The path is ours.
"""
import numpy as np
from engine.materials import loose
from engine.compile import mat_quat
TABLE = -.0114
RACK, ALONG = np.array([.5195, .1704]), -31.05
rim, foot, high = .0425, .0350, .120
yaw, lay, turn = 1.195, np.array([.6333, -.0958]), 25.
lean = np.arctan2(.0410-.0350, .107-.010)
ax = np.array([np.cos(yaw)*np.cos(lean), np.sin(yaw)*np.cos(lean), np.sin(lean)])
side = np.array([-np.sin(yaw), np.cos(yaw), 0.]); up = np.cross(ax, side); up *= np.sign(up[2])
t = np.radians(turn); X = side*np.cos(t)-up*np.sin(t); M = np.column_stack([X, np.cross(ax, X), ax])
scene = dict(title='Hang the glass mug from the wooden board upside down over one of the six white prongs of the cup rack. Set it in place without dropping it.', task='glass_mug_on_cup_rack', objects=[
    dict(name='mug', model='mug_glass', at=[*lay, TABLE+.0365], quat=mat_quat(M).tolist(), **loose('glass', .33)),
    dict(name='rack', model='cup_rack', at=[*RACK, TABLE+.0001], yaw=ALONG, **loose('metal', .42)),
    dict(name='table', model='dark_board', at=[.55, .05, TABLE], yaw=90.+20),
    dict(name='room', model=('loft', dict(x0=-2.6, x1=2.4, y0=-2.4, y1=2.4, floor='planks', back='white', left='white')), at=[0, 0, TABLE-.74])],
    views=[dict(eye=(.95, .55, .55), target=(.57, .05, .05), fov=42)])

PRONGS = np.array([(x, y, .154) for x in (-.073, 0., .073) for y in (-.053, .053)])          # a point in each cap, in the rack's own frame


def success(r):
    R, o = r.frame('rack')
    p = r.local(PRONGS @ R.T+o, 'mug')                       # the caps as the mug sees them: z from its bottom to its mouth
    over = (np.hypot(p[:, 0], p[:, 1]) < foot) & (p[:, 2] > .005) & (p[:, 2] < .060)
    return dict(over_a_prong=bool(over.any()), mouth_down=r.tilt('mug') > 135, off_the_board=float(r.points('mug')[:, 2].min()-TABLE) > .010, rack_stands=r.tilt('rack') < 5,
                still=max(r.speed('mug'), r.speed('rack')) < .03, released=np.linalg.norm(r.points('mug', 'hand'), axis=1).min() > .03, not_dropped=r.falls('mug') < 1.4)
