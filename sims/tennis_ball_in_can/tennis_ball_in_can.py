"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-12-18/Mon_Dec_18_22%3A04%3A40_2023/recordings/MP4/27432424.mp4 | 0–3.917 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the tennis ball into its can. Recording: DROID IPRL+edf28ef3+2023-12-18-22h-04m-40s (a person teleoperates a Franka, CC-BY 4.0).

A tennis ball lies free on a round black table beside a clear can with a black and red label, in which two balls lie already. The open hand comes down over the ball and rolls it 2 cm, the jaws take it across its
middle (8.6 s, 59 mm by the recording), lift it 22 cm, bring it over the can and open (14.6 s): it falls the last 4 cm between rim and ball below and ends just under the rim.
Measured in both room cameras (rays within 1 mm): ball before, during and after, the can's rim, the table from its edge.
Different from the video: there the ball starts 2 cm further left, (.569, .161), and the hand rolls it to where it starts here as it comes down; the Franka's flat finger came down on top of it instead
(26 mm short of its way, 17 of 32). The real ball measures 65 mm; its felt gives and
the jaws press it to 59 mm. Ours is firm, so it is built 61.6 mm thick, between the two (with 64.6 mm it did not get between the jaws at 1.5 times the friction). The can is 73.2 mm wide inside, 5.8 mm of room on each side. Clear plastic is drawn pale and solid.
Guesses: masses, the ball has a flat spot of a few mm to lie still, the furniture of the room; the label is a drawing of our own."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TABLE = -.0025
CAN = (.5975, -.0205)

scene = dict(
    title='Put the tennis ball into the open can', task='tennis_ball_in_can', exposure=2.0,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0612, full=True, points=.005))),
    objects=[
        dict(name='ball', model=('marker_tennis_ball', dict(r=.0308)), at=[.5590, .1400, TABLE+.0003], yaw=35., **loose('cloth', .058)),
        dict(name='can', model='ball_can', at=[*CAN, TABLE+.0003], yaw=20., **loose('plastic', .165)),
        dict(name='table', model=('dining_table', dict(ground=-.7605)), at=[.777, -.030, TABLE]),
        dict(name='chairs', model=('chairs', dict(places=((.80, -.06, 90), (-.06, -.74, 8)))), at=[.777, -.030, TABLE]),
        dict(name='room', model='dark_flat', at=[0, 0, 0]),
        dict(name='stand', model=('robot_stand', dict(ground=-.763)), at=[0, 0, 0]),
    ],
    views=views('tennis_ball_in_can'),
)


def success(r):
    p, t = r.points('ball', of='can').mean(0), r.track('can')
    return dict(in_the_can=bool(np.hypot(*p[:2]) < .012 and .120 < p[2] < .178), can_stands=bool(r.tilt('can') < 30 and np.linalg.norm((t[-1]-t[0])[:2]) < .06), put_down=r.falls('ball') < 1.4,
                still=max(r.speed('ball'), r.speed('can')) < .03, released=np.linalg.norm(r.points('ball')-r.frame('hand')[1], axis=1).min() > .03, high_mm=1e3*p[2], off_mm=1e3*np.hypot(*p[:2]))
