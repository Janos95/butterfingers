"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-02/Thu_Nov__2_11%3A57%3A51_2023/recordings/MP4/20252535.mp4 | 0–5.05 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the small steel bowl into the big one and the spoon into the small bowl. Recording: DROID TRI+52ca9b6a+2023-11-02-11h-57m-51s (CC-BY 4.0).

What happens: two mixing bowls stand on the grates of a gas range, a spoon lies on the enamel between them. The hand closes on the rim of the small
bowl at 5.2 s, carries it 40 cm across the range into the big bowl and lets go at 12 s. It pushes the spoon 2 cm aside while it
closes on its handle at 17 s, turns it up and lets it slide into the bowls at 20 s, where it leans on the rim.

Measured: the grates, the burners, the spoon and the edges of the range from points seen in both outside cameras (rays meet within 1 to 11 mm); the bowls
from their outlines in both (small: rim 170 mm, big: 208 mm across); widths from the closed gripper (rim 9 mm, handle 10 mm).

Guessed: the masses (bowls 200 and 320 g, spoon 45 g), the wall of the bowls (2 mm, the real sheet is thinner). The kettle is fixed. The room is built after the pictures.
Measured again in both room cameras (24 December; the first fit was made while the arm was held 14 mm too low): the enamel lies 3.5 mm lower, the fingers of the
grates end 31 mm above it instead of 26, both bowls stand 6.5 mm higher and are smaller (170 x 87 and 208 x 118 mm, outlines within 1 to 3 px), the spoon lies 5 mm further out.
Before: 2.70 mm of overlap with the recorded hand for .37 s after it lets go, 27/32 steady.
At the end the outside camera shows only 29 % of the spoon in the bowls.
The fingers of the grates are placed evenly, the real ones are bent differently from each other; the bowls stand on them 3 cm above the enamel in both.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

DECK, YAW, MID = .1685, -20.3, (.7720, -.1357)              # the enamel between the grates: its height, the turn of the range and the point in the middle
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
REST = DECK+.0316                                           # where a flat foot stands on the fingers of a grate


def on(u, v, z):
    """Point given in the frame of the range."""
    return [MID[0]+C*u-S*v, MID[1]+S*u+C*v, z]


scene = dict(
    title='Put the small steel bowl into the big steel bowl, then put the spoon into the small steel bowl', task='steel_bowls_spoon', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0095, full=True, points=.005))), then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='small', model=('tripod_steel_bowl', dict(rim=.0850, height=.0865, power=2.05)), at=[.7398, .0587, REST], **loose('metal', .20)),
        dict(name='big', model=('tripod_steel_bowl', dict(rim=.1040, height=.1175, foot=.0400, power=2.0)), at=[.8180, -.3245, REST], **loose('metal', .32)),
        dict(name='spoon', model='tripod_steel_spoon', at=[.8538, -.1566, DECK+.0002], yaw=158.7, **loose('metal', .045)),
        dict(name='kettle', model='tripod_kettle', at=on(.105, .178, DECK+.0318), yaw=YAW+35),
        dict(name='range', model=('white_gas_range', dict(finger_top=.0312, tip_top=.0300)), at=[*MID, DECK], yaw=YAW),
        dict(name='room', model='stove_room', at=[*MID, DECK], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=DECK-.905)), at=[0, 0, 0]),
    ],
    views=views('steel_bowls_spoon'),
)


def success(r):
    a, s = r.points('small', of='big'), r.points('spoon', of='small')
    A, B, K, hand = r.track('small'), r.track('big'), r.track('spoon'), r.frame('hand')[1]
    low = s[s[:, 2].argmin()]                                                       # the lowest point of the spoon, seen from the small bowl
    nested = np.argmax((np.hypot(*(A-B)[:, :2].T) < .045) & (A[:, 2]-B[:, 2] < .045)) or len(A)      # tick at which the small bowl sits in the big one
    return dict(small_in_big=np.hypot(a[:, 0].mean(), a[:, 1].mean()) < .035 and .0005 < a[:, 2].min() < .040 and r.tilt('small') < 25,
                spoon_in_small=np.hypot(*low[:2]) < .072 and .0005 < low[2] < .040 and np.hypot(s[:, 0].mean(), s[:, 1].mean()) < .075,
                small_put_down=r.falls('small') < 1., spoon_put_down=r.falls('spoon') < 1.4, spoon_waits=np.linalg.norm(K[:nested]-K[0], axis=1).max() < .03,
                big_stands=r.tilt('big') < 30 and np.linalg.norm(B[-1]-B[0]) < .06, still=max(r.speed(n) for n in ('small', 'big', 'spoon')) < .03,
                released=min(np.linalg.norm(r.points(n)-hand, axis=1).min() for n in ('small', 'big', 'spoon')) > .03,
                small_falls=r.falls('small'), spoon_falls=r.falls('spoon'), small_off_mm=1e3*np.hypot(a[:, 0].mean(), a[:, 1].mean()), small_low_mm=1e3*a[:, 2].min(), small_tilt=r.tilt('small'),
                spoon_low_mm=1e3*low[2], big_moved_mm=1e3*np.linalg.norm(B[-1]-B[0]), big_tilt=r.tilt('big'))
