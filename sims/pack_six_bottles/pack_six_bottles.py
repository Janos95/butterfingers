"""Source: https://huggingface.co/datasets/Xense/pack_6_cosmetic_bottles_into_carton (dataset) | 0–78 s | Licence: Apache-2.0

Pack six bottles upright into a carton that is only as big as six bottles. Recording: Xense/pack_6_cosmetic_bottles_into_carton (Hugging Face, Apache-2.0), episode 0, 0 to 78 s; two arms take turns there, each bottle is carried by one.

The carton leans towards the arm by 30 degrees on a fixed stand, so what is in it leans on its low wall.
Measured: distance of the rows in the carton 56 mm (hand poses at letting go), everything else in pictures against it: bottles 53 mm square at the shoulder, 40 at the foot, 128 high, cap 25; carton 109 x 165 inside (+- 3).
So the play is 3 mm across two bottles and 6 along three. Guesses: depth of the carton (140), stiffness of the flaps' creases, weight .22 kg, friction.
STAND-IN: the walls of the carton do not bulge; the water does not move.
Hidden: the bottle in the hand covers its free place in the wrist picture, walls and flaps cover it from outside; the foot goes in easily, the shoulders decide in the last 5 cm. Fingers (14 mm thick) fit beside a cap only along the diagonal.
How exact: with a random error of up to 5 mm at each bottle all six went in in 7 of 8 tries, with up to 12 mm in 2 of 8 (tried before the flaps stood open as they do now). Up to 20 degrees of leaning count as standing: in the room to spare a bottle leans by up to 17.
"""
import numpy as np

from engine.materials import loose

TABLE, W_IN, L_IN, LEAN = .74, .109, .165, 30.
CARTON = np.array([0, .27, TABLE+.165])                   # middle of its inner floor
PLACES = [(-.15, .00, 20), (-.05, .02, -10), (.035, -.03, 35), (.145, .01, 5), (-.10, -.10, -25), (.16, -.09, 15)]
c, s = np.cos(np.radians(LEAN)), np.sin(np.radians(LEAN))
R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])         # its opening looks up and to -y
crease = dict(mass=.012, friction=.008, damping=.002, stiffness=.03, rest=1.01, mu=.4)
scene = dict(
    title='Pack all six blue bottles upright into the carton, so that every one of them stands on its floor', task='pack_six_bottles', exposure=.6, floor=0.,
    objects=[
        *[dict(name=f'bottle_{i+1}', model='square_bottle', at=[x, y, TABLE+.0003], yaw=a, **loose('plastic', .22)) for i, (x, y, a) in enumerate(PLACES)],
        dict(name='carton', model='brown_carton', at=CARTON.tolist(), quat=[np.sin(np.radians(LEAN/2)), 0, 0, np.cos(np.radians(LEAN/2))], joints={k: crease for k in ('flap_right', 'flap_back', 'flap_left', 'flap_front')}),
        dict(name='stand', model='aluminium_stand', at=[CARTON[0], CARTON[1], TABLE+.0003]),
        dict(name='desk', model=('white_leg_table', dict(width=1.0)), at=[0, -.28, TABLE]),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.6, y0=-2.6, y1=1.6)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.45, -.45, 1.45), target=(0, .12, .85), fov=50), dict(eye=(0, -.02, 1.75), target=(0, .16, .80), fov=45)],
)
BOTTLES = [f'bottle_{i}' for i in range(1, 7)]


def success(r):
    inside, upright, slow, free = 0, 0, True, True
    for b in BOTTLES:
        Q, p = r.frame(b)
        q = (p-CARTON) @ R
        ok = abs(q[0]) < W_IN/2 and abs(q[1]) < L_IN/2 and -.003 < q[2] < .012
        inside += bool(ok); upright += bool(ok and (R.T @ Q)[2, 2] > np.cos(np.radians(20)))
        slow &= bool(r.speed(b) < .05); free &= bool(np.linalg.norm(r.points(b, 'hand'), axis=1).min() > .03 or r.released(b, hands=('hand',), clearance=.002))
    return dict(all_six_on_the_floor=inside == 6, all_six_upright=upright == 6, still=slow, let_go=free, inside=inside)
