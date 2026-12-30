"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-18/Wed_Oct_18_13%3A48%3A19_2023/recordings/MP4/28451778.mp4 | 0–4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the small black remote control from the sofa into the basket. Recording: DROID TRI+52ca9b6a+2023-10-18-13h-48m-19s (a person teleoperates a Franka, CC-BY 4.0).

Four remote controls lie side by side on the sofa's arm. The jaws take the one at the end (46 mm wide, 20 thick) by its long sides at 11.5 s, lift it 5 cm, carry it 32 cm to the wooden basket on the side table and let it drop in
from the height of its rim at 16.5 s.

Measured: table, basket, air conditioner and remotes from points in both room pictures and the wrist picture (the sofa's piping fits within 6 mm); arm level. The remote's height after its fall follows from its length in the wrist
picture: it lies on a plastic sleeve 3 cm above the table.
The recording ends .5 s after the jaws open; the last 1.4 s, in which the hand rises 10 cm, are not in it.
Guesses: weights (small remote 90 g, basket with contents 1.3 kg), friction, the sofa's back, the far room.
Not as in the video: the sofa is firm; what lies in the basket is one piece with it and simplified (wooden pieces, brush, crayon, sleeve, card; no tape measure); no golden screw bit on the table, no writing on the basket, no picture
and door on the far wall; an orange pillow of half an hour before still stands on the sofa behind the arm.
"""
import numpy as np

from models.scenes.robot_views import TRI, arm, views
from engine.materials import MU, loose

SOFA, S = -69.3, (.0370, -.1441, .0625)                    # the sofa in the arm's frame: turn, place
TOP, BASKET = -.187, (.4520, -.1350)
REMOTES = 'sony_remote', 'blue_remote', 'white_remote', 'grey_remote'
c, s = np.cos(np.radians(SOFA)), np.sin(np.radians(SOFA))


def on_arm(x, y, z=-.1055):
    """A place on the sofa's arm: x along it from its front, y across it."""
    return [float(S[0]+c*x-s*y), float(S[1]+s*x+c*y), S[2]+z+.063*(y-.345)+.0004]


def lying(yaw, rise=np.radians(-3.6)):
    """Lengthwise along yaw (degrees), the far end higher as the arm's top is."""
    a, b = np.radians(yaw)/2, rise/2
    return [-np.sin(a)*np.sin(b), np.cos(a)*np.sin(b), np.sin(a)*np.cos(b), np.cos(a)*np.cos(b)]


scene = dict(
    title='Put the small black remote control into the basket', task='remote_to_basket', exposure=.3, arm=dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=.045, full=True))),
    objects=[
        dict(name='sony_remote', model='sony_remote', at=on_arm(.462, .344), quat=lying(SOFA+80.7), **loose('plastic', .09)),
        dict(name='blue_remote', model='blue_remote', at=on_arm(.524, .349), quat=lying(SOFA+97.5), **loose('plastic', .12)),
        dict(name='white_remote', model='silver_white_remote', at=on_arm(.622, .338), quat=lying(SOFA+87.), **loose('plastic', .12)),
        dict(name='grey_remote', model='dark_grey_remote', at=on_arm(.730, .330), quat=lying(SOFA-88., np.radians(3.6)), **loose('plastic', .15)),
        dict(name='basket', model='wooden_basket', at=[*BASKET, TOP+.0003], yaw=-2.2, **loose('wood', 1.3)),
        dict(name='sofa', model=('brown_sofa', dict(dip=.06, flat=True)), at=list(S), yaw=SOFA, friction=MU['cloth']),
        dict(name='side_table', model=('dark_side_table', dict(along=.400, deep=.66, legs=True, high=.5545)), at=[.257, -.328, TOP], yaw=5.6),
        dict(name='air_conditioner', model=('air_conditioner', dict(w=.437, vent=True)), at=[.6575, -.3437, .0580], yaw=-36.1),
        dict(name='hose', model='ac_hose', at=[S[0], S[1], .058], yaw=SOFA),
        dict(name='room', model=('round_living_room', dict(later=True)), at=[S[0], S[1], .058], yaw=SOFA),
        dict(name='stand', model=('locking_bench', dict(ground=-.742)), at=[0, 0, 0]),
    ],
    views=views('remote_to_basket'), then=dict(seconds=1.4, move=[0, 0, .10]),
    work=[[.548, -.440, -.02], [.599, -.592, -.02], [.505, -.115, -.02]],         # all sims of this scene wait at the same place
)


def into_basket(r, name):
    """This remote lies in the basket and is let go; the basket stands where it stood, the other remotes stay on the sofa."""
    p, (R, o) = r.points(name), r.frame('basket')
    q, way = (p-o)@R, lambda n: np.linalg.norm(r.track(n)[-1]-r.track(n)[0])                   # q: in the basket's frame
    return dict(in_basket=np.abs(q[:, 0]).max() < .146 and np.abs(q[:, 1]).max() < .092 and q[:, 2].max() < .115, basket_stands=r.tilt('basket') < 30 and way('basket') < .06, others_stay=all(way(n) < .06 for n in REMOTES if n != name),
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, still=r.speed(name) < .03, x=r.track(name)[-1][0], y=r.track(name)[-1][1])


def success(r):
    return into_basket(r, 'sony_remote')
