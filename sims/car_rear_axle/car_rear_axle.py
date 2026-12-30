"""Source: https://data.4tu.nl/datasets/b008dd74-020d-4ea4-a8ba-7bb60769d224 (dataset) | 139–184 s | Licence: Apache-2.0

Build the rear axle of a printed construction-set car. IndustReal, 01_assy_0_1.mp4, 139 to 184 s of 184 (Apache-2.0; Schoonbeek et al., WACV 2024; data.4tu.nl b008dd74).

One hand holds the axle by its head, the other puts wheel and washer on; then the spool goes between the two long bars of the chassis and the axle through bar, spool and bar; washer, wheel, notched washer, and the nut that is locked by a turn.
Sizes: the set's own part files (STEMFIE parts, grid 12.5 mm; pin 6.6 x 4.0), drawn anew, holes and slots .3 mm wider all round (1 mm of play, files .4 to .5). Weights: printed, .7 full, 1.24 g/cm3 (guess); axle 15 g and small parts 4 g instead of about 1.5 and .3, or the engine cannot hold them.
STAND-IN: the front axle with its two wheels and the pink front piece are not on yet (in the film they go on before the rear axle), the parts nobody needs are left out, the chassis lies on its side, the axle stands upright in the left gripper and starts there.
What looks right and is not: the axle in the third hole instead of the second; both round washers on the same side of the chassis, or one left out; the nut on the end but not turned. All of it is covered by the parts that come after. The path is ours.
"""
import numpy as np

from engine.materials import loose

AXLE, H = (-.100, .070), .180                                                          # where the axle stands, height of the shoulder of its head
WHEELS, ROUND, NOTCHED, NUT, SPOOL, CAR = [((-.045, -.150), 14., 1), ((-.110, -.205), -25., 1)], [(.005, -.225), (.040, -.250)], ((.075, -.225), 33.), ((.110, -.250), -20.), ((-.020, -.095), 70.), ((.055, -.085), 0.)
_turned = lambda y, over: [np.cos(np.radians(y/2)), np.sin(np.radians(y/2)), 0, 0] if over else [0, 0, np.sin(np.radians(y/2)), np.cos(np.radians(y/2))]   # hollow side down, or up
W = lambda cm3, least=.004: loose('plastic', round(max(least, .0007*cm3*1.24), 5))
scene = dict(
    title='The left gripper holds the grey axle by its head. Finish the rear axle of the toy car on it, in this order from the head up: a black wheel, a round pink washer, the white chassis with the pink spool between its two long bars, the other round washer, '
          'the other wheel, the washer with four hollows and last the nut. The axle goes through the second hole from the free end of both long bars and through the spool between them, and the nut is turned on the end of the axle so that it cannot come off. Then let go of the nut',
    task='car_rear_axle', hands=2, holding=.0040, head=[0, -.62, .55], exposure=.95, physics=dict(fixed_steps=1, substeps=20),        # with 10 the jaws squeeze the light washers out; the ten times finer steps for close fits are not needed at 1 mm of play
    objects=[
        dict(name='axle', model='rear_axle', at=[*AXLE, H], **W(1.55, .015)),
        *[dict(name=f'wheel_{i}', model='car_wheel', at=[*p, .0001+.0125*o], quat=_turned(y, o), **W(8.2)) for i, (p, y, o) in enumerate(WHEELS)],
        *[dict(name=f'washer_{i}', model='axle_washer', at=[*p, .0001], **W(.26)) for i, p in enumerate(ROUND)],
        dict(name='notched_washer', model='notched_washer', at=[*NOTCHED[0], .0001], yaw=NOTCHED[1], **W(.23)),
        dict(name='nut', model='axle_nut', at=[*NUT[0], .0001], yaw=NUT[1], **W(.33)),
        dict(name='spool', model='flat_spool', at=[*SPOOL[0], .0001], yaw=SPOOL[1], **W(1.13)),
        dict(name='chassis', model='rear_axle_chassis', at=[*CAR[0], .0188], yaw=CAR[1], **W(24.)),
        dict(name='table', model='axle_table', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.2, y0=-2.2, y1=1.8, floor='grey', back='white', left='white')), at=[0, 0, -.75]),
    ],
    views=[dict(eye=(-.01, -.66, .42), target=(-.025, -.03, .105), fov=42), dict(eye=(.12, -.40, .30), target=(-.06, .05, .19), fov=36)],
)


def success(r):
    """All places in the axle's own frame, in mm from the shoulder of its head."""
    R, _ = r.frame('axle'); on = lambda n, z=0.: 1e3*r.local(np.array([r.frame(n)[1]+r.frame(n)[0] @ [0, 0, z]]), 'axle')[0]
    rows = [on('wheel_0', .00625), on('washer_0', .00156), on('chassis'), on('spool', .00605), on('washer_1', .00156), on('wheel_1', .00625), on('notched_washer', .00156), on('nut', .0025)]
    off = [float(np.hypot(*q[:2])) for q in rows]; wheels, rings = sorted([rows[0][2], rows[5][2]]), sorted([rows[1][2], rows[4][2]]); car, last, nut = rows[2][2], rows[6][2], rows[7][2]
    a = R.T @ r.frame('nut')[0][:, 0]; turn = float(np.degrees(np.arctan2(abs(a[1]), abs(a[0]))))
    return dict(on_axle=max(off) < 1.2, spool_inside=abs(rows[3][2]-car) < 1., order=0 < wheels[0] < rings[0] < car-9 and car+9 < rings[1] < wheels[1] < last < nut, nut_on=nut < 55., nut_locked=turn > 45, let_go=np.linalg.norm(r.points('nut', 'hand'), axis=1).min() > .01,
                nut_deg=turn, nut_mm=nut, spool_mm=off[3])
