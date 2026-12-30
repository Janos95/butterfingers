"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-01/Wed_Nov__1_11%3A00%3A06_2023/recordings/MP4/20252535.mp4 | 0–7.717 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the pink spoon into the cutlery tray, the blue bowl on the green plate and the pink cup into the blue bowl. Recording: DROID TRI+52ca9b6a+2023-11-01-11h-00m-06s (CC-BY 4.0).

What happens: the spoon leans in the pink cup. The hand closes on its handle at 6 s (20 mm between the jaws, across the bend of the
handle), lifts it out and lets it go over the cutlery tray at 11 s. It grips the wall of the bowl at 16 s and lets it go on the green plate at
21.5 s, grips the rim of the cup at 25 s and lets it go in the bowl at 31 s.

Measured: the counter from points seen in both outside cameras; spoon, cup, bowl and plate from their outlines in both cameras, the ends of the
spoon from points; the compartments of the tray and the gap in its dividers from the outside pictures; widths from the closed gripper.

Guessed: the masses (spoon 11 g, cup 28 g, bowl 42 g, plate 65 g) and the walls of cup and bowl (2.6 mm; the closed gripper shows 3 to 4 mm).
Rack, tray, teal cup, scoop, clip and soap bottle are fixed. The room is the one built for the other recordings of this kitchen.
The cup is 3 mm lower than its outline says and the spoon on its rim with it (within the error): 3 mm higher the Franka's pads slip off the handle.
Weak: the spoon falls the last centimetres into the tray, as in the recording, so where it comes to rest differs from run to run; the rule only
asks that it lies in the tray. The cups are see-through in reality and solid here, and the real cutlery tray is fuller.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, EDGE, YAW = .0530, .2950, 2.
RACK = (.6304, .0566)



def lying(yaw, pitch):
    """x y z w: turned by yaw about z, its +x end raised by pitch (degrees)."""
    a, b = np.radians(yaw)/2, -np.radians(pitch)/2
    return [-np.sin(a)*np.sin(b), np.cos(a)*np.sin(b), np.sin(a)*np.cos(b), np.cos(a)*np.cos(b)]


scene = dict(
    title='Put the pink spoon in the cutlery tray, put the blue bowl on the green plate, then put the pink cup in the blue bowl', task='spoon_bowl_cup', exposure=.6,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0035, full=True, points=.005))), then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='spoon', model='pink_spoon', at=[.4590, -.2414, TOP+.0727], quat=lying(-3.1, 3.1), **loose('plastic', .011)),
        dict(name='cup', model=('tripod_tumbler', dict(height=.0815)), at=[.5550, -.2560, TOP+.0001], **loose('plastic', .028)),
        dict(name='bowl', model='wide_bowl', at=[.3990, -.2530, TOP+.0001], **loose('plastic', .042)),
        dict(name='plate', model='yellow_plate', at=[.4010, -.4188, TOP+.0001], **loose('plastic', .065)),
        dict(name='rack', model=('wire_dish_rack', dict(feet=.0118, cutlery=())), at=[*RACK, TOP+.0120], yaw=-85.3),
        dict(name='tray', model=('grey_tray', dict(gap=True)), at=[.6478, -.4290, TOP+.0002], yaw=2.9),
        dict(name='teal', model=('tripod_tumbler', dict(rim=.029, foot=.041, height=.176, wall=.005, rgb=(.02, .40, .36), n=40)), at=[.7800, -.1760, TOP+.0002]),
        dict(name='scoop', model='blue_scoop', at=[.5250, .3500, TOP+.0002], yaw=180),
        dict(name='clip', model='black_clip', at=[.4300, .3500, TOP+.0002], yaw=-14),
        dict(name='soap', model='clear_soap', at=[.6500, .3800, TOP+.0002], yaw=60),
        dict(name='strip', model='red_strip', at=[.8380, -.4700, TOP], yaw=2),
        dict(name='room', model=('trolley_room', dict(stuff='cup', ends=(-.662, .476))), at=[EDGE, 0, TOP], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.8279)), at=[0, 0, 0]),
    ],
    views=views('spoon_bowl_cup'),
)


def success(r):
    s, b, c = r.points('spoon', of='tray'), r.points('bowl', of='plate'), r.points('cup', of='bowl')
    hand = r.frame('hand')[1]
    things = ('spoon', 'cup', 'bowl')
    S, B, C, plate = r.track('spoon'), r.track('bowl'), r.track('cup'), r.track('plate')
    in_tray = np.argmax((S[:, 2] < TOP+.035) & (S[:, 0] > .49) & (S[:, 1] < -.31)) or len(S)      # tick at which the spoon lies in the tray
    on_plate = np.argmax((np.hypot(*(B-plate)[:, :2].T) < .035) & (B[:, 2] < TOP+.008)) or len(B)     # ... and the bowl stands on the plate
    return dict(spoon_in_tray=np.abs(s[:, 0]).max() < .155 and np.abs(s[:, 1]).max() < .121 and s[:, 2].min() < .030 and s[:, 2].max() < .085,
                bowl_on_plate=np.hypot(b[:, 0].mean(), b[:, 1].mean()) < .035 and .0005 < b[:, 2].min() < .010 and r.tilt('bowl') < 6,
                cup_in_bowl=np.hypot(c[:, 0].mean(), c[:, 1].mean()) < .030 and .001 < c[:, 2].min() < .012 and r.tilt('cup') < 12,
                spoon_put_down=r.falls('spoon') < 1.4, bowl_put_down=r.falls('bowl') < 1., cup_put_down=r.falls('cup') < 1.,
                bowl_waits=np.linalg.norm(B[:in_tray]-B[0], axis=1).max() < .03, cup_waits=np.linalg.norm(C[:on_plate]-C[0], axis=1).max() < .03,
                plate_stands=r.tilt('plate') < 30 and abs(r.points('plate')[:, 2].min()-TOP) < .06, still=max(r.speed(n) for n in things) < .03,
                released=min(np.linalg.norm(r.points(n)-hand, axis=1).min() for n in things) > .04,
                spoon_falls=r.falls('spoon'), bowl_falls=r.falls('bowl'), cup_falls=r.falls('cup'), spoon_low_mm=1e3*s[:, 2].min(), spoon_high_mm=1e3*s[:, 2].max(),
                bowl_off_mm=1e3*np.hypot(b[:, 0].mean(), b[:, 1].mean()), cup_off_mm=1e3*np.hypot(c[:, 0].mean(), c[:, 1].mean()))
