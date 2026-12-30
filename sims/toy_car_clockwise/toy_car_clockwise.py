"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-06/Wed_Dec__6_15%3A38%3A36_2023/recordings/MP4/28451778.mp4 | 0–3.6 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Turn a green toy car on a low dark table a quarter turn clockwise, as seen from above. Recording: DROID TRI+52ca9b6a+2023-12-06-15h-38m-36s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The hand comes from above, closes on the car's two long sides (7.6 s, jaws 62 mm apart in the recording, 60 here), lifts it a little, turns it by 94 degrees to the right, puts it down on its wheels (12 s),
opens and goes up.
Measured: the car's place and direction from the finger tips and one room camera (the other does not see it; cameras FINE .58 and .64), its size from the jaws and the pictures; the table's height from the finger tips at
the grip and after it, good to 3 mm (.33 below the arm's foot); bowl, plate, spoon, remote control, dice, bin and the room from clicked points laid on the table or the floor, so their places are good to about 2 cm, their
sizes are by eye. In the video the car turns by 96 degrees, here by 94.
Guesses: the car's weight (50 g) and that its wheels do not turn (they are part of the body), the underside, the walls and the couch where the pictures do not show them.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from tools.run import SIMS

T = -.3345                                               # the table against the arm's foot


def table_with_car(name, title):
    """The low dark table with the toy car, the same for both ways to turn it."""
    return dict(
        title=title, task=name, exposure=.35, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.060, full=True, points=.005))),
        objects=[
            dict(name='car', model='counter_toy_car', at=[.3512, .1678, T+.0003], yaw=194., **loose('plastic', .050)),
            dict(name='bowl', model='pale_bowl', at=[.545, .025, T]),
            dict(name='plate', model='green_plate', at=[.622, .185, T]),
            dict(name='spoon', model='counter_steel_spoon', at=[.452, .085, T], yaw=-103.),
            dict(name='remote', model='grey_remote', at=[.608, -.170, T], yaw=11.),
            dict(name='dice', model='dice', at=[.560, -.095, T]),
            dict(name='bin', model='round_white_bin', at=[.375, -.186, T]),
            dict(name='room', model=('dark_den', dict(ground=round(-.7195-T, 4))), at=[0, 0, T]),
            dict(name='stand', model='robot_stand', at=[0, 0, 0]),
        ],
        turned_on_the_spot='car', views=views('toy_car_clockwise'),
        work=np.load(SIMS/'toy_car_clockwise/toy_car_clockwise.npz')['work'].round(3).tolist(),          # the arm waits at the same place for both ways, seen by the same camera
    )


scene = dict(table_with_car('toy_car_clockwise', 'Turn the toy car a quarter turn clockwise'), real={'car': .026})


def turned(r, way):
    """Turned about the upright by a quarter, way +1 to the left (against the clock), -1 to the right, seen from above; on its wheels near its place."""
    p = r.track('car')
    a, b = (np.degrees(np.arctan2(*r.frame('car', i)[0][:2, 0][::-1])) for i in (0, -1))
    d = way*((b-a+180) % 360-180)
    return dict(quarter=62 < d < 125, upright=r.tilt('car') < 8, near=float(np.linalg.norm((p[-1]-p[0])[:2])) < .08, still=r.speed('car') < .02, hand_off=r.distance('hand', 'car') > .03, turned_deg=round(d, 1))


def success(r):
    return turned(r, -1)
