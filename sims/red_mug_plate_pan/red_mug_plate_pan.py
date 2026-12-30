"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-06-01/Thu_Jun__1_19%3A12%3A27_2023/recordings/MP4/20540549.mp4 | 0–5.05 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the red mug between the red plate and the black pan. Recording: DROID REAL+de601749+2023-06-01-19h-12m-27s (a person teleoperates a Franka, CC-BY 4.0).

Round white table. One jaw goes into the mug, the other stays outside (shut from 6.3 s, 6 mm of wall between them); the hand lifts it over the towel, across the table and sets it down between plate and pan (open at 15.8 s).
Measured: rims of pan, plate, bowl and mug as circles in both room cameras (about 1 px off), the edge of the table likewise (1.5 px); the height of the table from the feet of pan and bowl. The camera poses were
fitted to the arm for the first recording of this table and copied to the later ones of the same hour; the drawn scene lies on their pictures too.
Guesses: masses (mug 150 g, plate 550 g, pan 1.1 kg, bowl 220 g); what lies on the floor and the shelves behind is left out, the towel is one stiff lump, a small steel thing beside the bowl is missing.
Rule: the mug's middle lies between the two rims, at most 8 cm beside the line from pan to plate; it stands, let go, and the others stay.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose
from engine.success import settled

TOP = -.1060
MID = np.array([.7063, .0194])                            # of the round table, .4595 in radius
PAN, PLATE, BOWL = (.4684, .2100), (.9548, .1670), (.9278, -.2096)
MUG = (.6530, -.1850)

scene = dict(
    title='Put the red mug between the red plate and the black pan',
    task='red_mug_plate_pan', exposure=.7, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.006, full=True, points=.005))),
    objects=[
        dict(name='mug', model='folding_red_mug', at=[*MUG, TOP+.0002], yaw=185, **loose('glaze', .15)),
        dict(name='plate', model='folding_deep_plate', at=[*PLATE, TOP+.0002], **loose('glaze', .55)),
        dict(name='pan', model=('wide_frying_pan', dict(r=.1585, height=.0525)), at=[*PAN, TOP+.0002], yaw=112, **loose('metal', 1.1)),
        dict(name='bowl', model=('cafe_red_bowl', dict(r=.0826, height=.065, beans=False)), at=[*BOWL, TOP+.0002], **loose('glaze', .22)),
        dict(name='towel', model=('white_towel', dict(size=(.144, .148), low=.020, high=.050)), at=[.540, -.305, TOP], yaw=-62),
        dict(name='table', model=('cafe_table', dict(r=.4595, ground=-.744)), at=[*MID, TOP]),
        dict(name='chair', model=('white_folding_chair', dict(ground=-.85)), at=[1.02, -.93, 0], yaw=205),
        dict(name='stand', model=('cafe_stand', dict(ground=-.85, x_front=.195)), at=[0, 0, 0]),
        dict(name='room', model=('cafe_room', dict(ground=-.85, x1=2.65)), at=[0, 0, 0]),
    ],
    views=views('red_mug_plate_pan'),
)


def success(r):
    c, p = r.frame('mug')[1], r.points('mug')
    a0 = r.frame('pan')[1]
    a, b = a0[:2], r.frame('plate')[1][:2]
    u = (b-a)/np.linalg.norm(b-a)
    along, aside = float((c[:2]-a) @ u), float(abs(u[0]*(c-a0)[1]-u[1]*(c-a0)[0]))
    return dict(between=.17 < along < np.linalg.norm(b-a)-.145 and aside < .08,
                on_table=abs(p[:, 2].min()-TOP) < .004 and settled(r, 'mug'), put_down=r.falls('mug') < 1.3, still=r.speed('mug') < .03,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                others_stay=all(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) < .06 and r.tilt(n) < 30 for n in ('plate', 'pan', 'bowl')),
                along_mm=1e3*along, aside_mm=1e3*aside)
