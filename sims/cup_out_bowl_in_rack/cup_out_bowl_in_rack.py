"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-01/Wed_Nov__1_11%3A00%3A47_2023/recordings/MP4/20252535.mp4 | 0–6.15 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the pink cup out of the blue bowl and stand it on the counter, then put the blue bowl into the dish rack. Recording: DROID TRI+52ca9b6a+2023-11-01-11h-00m-47s (CC-BY 4.0).

What happens: the hand closes on the rim of the cup at 4.8 s, lifts it out of the bowl, carries it 30 cm to the left and opens at 10.5 s;
it goes back, closes on the wall of the bowl at 14.6 s, lifts it off the green plate and lets it go in the dish rack at 23 s, where it
leans between the wires.

Measured: the counter from points seen in both outside cameras; cup, bowl, plate and rack from their outlines in both cameras. The cup ends at
(.413, -.128) in the recording and at (.424, -.123) here; the bowl leans in the same gap of the rack.

Guessed: the masses (cup 28 g, bowl 42 g, plate 65 g) and the walls of cup and bowl (2.6 mm; the closed gripper shows no more than 3 to 4 mm).
Rack, tray, teal cup, scoop, clip and soap bottle are fixed. The room is the one built for the other recordings of this kitchen.
Weak: the hand presses the bowl against the wires for 1.5 s, up to 7 mm beside its path. The cups are see-through in reality and solid here,
and the real cutlery tray is fuller.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, EDGE, YAW = .0530, .2950, 2.
RACK = (.6304, .0566)

scene = dict(
    title='Take the pink cup out of the blue bowl and put it on the counter, then put the blue bowl in the dish rack', task='cup_out_bowl_in_rack', exposure=.6,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0035, full=True, points=.005))), then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='cup', model='tripod_tumbler', at=[.3880, -.4297, TOP+.0056], **loose('plastic', .028)),
        dict(name='bowl', model='wide_bowl', at=[.3977, -.4295, TOP+.0024], **loose('plastic', .042)),
        dict(name='plate', model='yellow_plate', at=[.4022, -.4190, TOP+.0001], **loose('plastic', .065)),
        dict(name='rack', model=('wire_dish_rack', dict(feet=.0118, cutlery=())), at=[*RACK, TOP+.0120], yaw=-85.3),
        dict(name='tray', model='grey_tray', at=[.6478, -.4290, TOP+.0002], yaw=2.9),
        dict(name='teal', model=('tripod_tumbler', dict(rim=.029, foot=.041, height=.176, wall=.005, rgb=(.02, .40, .36), n=40)), at=[.7800, -.1760, TOP+.0002]),
        dict(name='scoop', model='blue_scoop', at=[.5250, .3500, TOP+.0002], yaw=180),
        dict(name='clip', model='black_clip', at=[.4300, .3500, TOP+.0002], yaw=-14),
        dict(name='soap', model='clear_soap', at=[.6500, .3800, TOP+.0002], yaw=60),
        dict(name='strip', model='red_strip', at=[.8380, -.4700, TOP], yaw=2),
        dict(name='room', model=('trolley_room', dict(stuff='cup', ends=(-.662, .476))), at=[EDGE, 0, TOP], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.8279)), at=[0, 0, 0]),
    ],
    views=views('cup_out_bowl_in_rack'),
)


def success(r):
    c, b, k, q = r.points('cup'), r.points('bowl', of='rack'), r.track('bowl'), r.track('cup')
    out = np.argmax(np.hypot(*(q-k)[:, :2].T) > .09) or len(k)                      # tick at which the cup is out of the bowl and beside it
    hand = r.frame('hand')[1]
    return dict(cup_on_counter=abs(c[:, 2].min()-TOP) < .005 and settled(r, 'cup'), bowl_in_rack=np.abs(b[:, 0]).max() < .215 and np.abs(b[:, 1]).max() < .165 and .02 < b[:, 2].min() < .10,
                cup_put_down=r.falls('cup') < 1., bowl_put_down=r.falls('bowl') < 1.2, bowl_waits=np.linalg.norm(k[:out]-k[0], axis=1).max() < .03, still=max(r.speed('cup'), r.speed('bowl')) < .03,
                released=min(np.linalg.norm(r.points(n)-hand, axis=1).min() for n in ('cup', 'bowl')) > .04,
                plate_stays=np.linalg.norm(r.track('plate')[-1]-r.track('plate')[0]) < .06 and r.tilt('plate') < 30,
                bowl_falls=r.falls('bowl'), cup_falls=r.falls('cup'), bowl_low_mm=1e3*b[:, 2].min(), bowl_tilt=r.tilt('bowl'))
