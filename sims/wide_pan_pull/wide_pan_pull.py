"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-05-21/Sun_May_21_14%3A12%3A32_2023/recordings/MP4/20540549.mp4 | 0–8.833 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the frying pan by the end of its long handle and pull it along the counter to the sponge and the red plate. Recording: DROID REAL+b04f2af4+2023-05-21-14h-12m-32s (a person teleoperates a Franka, CC-BY 4.0).

The jaws close on the handle at 14 s (recorded gap 28 mm), pull the pan 23 cm to the plate, where it pushes the sponge 7 cm along, take it a little back and to the front, and let go at 25 s: the pan has moved 11 cm sideways
and 7 cm to the front, its handle over the edge. The rest of the recording is the open hand moving above it without touching anything.

Measured: counter, pan, plate, sponge: circles, edges and corners in both room cameras (about 1 px); the pan's end in the video (.6725, -.1785), here (.6745, -.1855); the sponge's (.625, .035), here (.629, .032).
The handle's height from its outline in both cameras: the recorded hand closes round its middle, 1 mm off.
32 of 32 pass with the hand up to 3 mm off, recorded hand (.88 mm overlap) and Franka's arm (.86 mm). ready --physics: PASS. No second recording: 14h-16m-36s does the same with two grasps and is not cleaner.
an earlier replay lets pass: letting go halfway, when the pan already stands at the sponge, and the same path 6 cm nearer or further, which still catches the long handle.
Guessed: masses (pan 1.15 kg, sponge 10 g, plate .75 kg) and friction. Towels are stiff lumps, glass is drawn as pale plastic, the printed mat under the glasses is missing. The last second, in which the hand rises 5 cm,
is not in the recording: its open hand stops 3 cm above the handle."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU, loose
from engine.success import settled

TOP = .098
LENS = [.0371, -.0755, .1386, -.0022, .9855, .1697, -.0069], 366.8, 0.

scene = dict(
    title='Take the frying pan and pull it toward the sponge', task='wide_pan_pull', exposure=.4, arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.028, full=True))),
    objects=[
        dict(name='kitchen', model='grey_kitchen', at=[0, 0, 0]),
        dict(name='stand', model='black_cart', at=[0, 0, 0]),
        dict(name='things', model='frying_counter_things', at=[0, 0, TOP]),
        dict(name='pan', model='wide_frying_pan', at=[.7437, -.2980, TOP+.0002], yaw=160.3, **loose('metal', 1.15)),
        dict(name='sponge', model='yellow_sponge', at=[.6680, -.0300, TOP+.0002], yaw=78, **loose('foam', .010)),
        dict(name='plate', model='frying_red_plate', at=[.6990, .1890, TOP+.0002], **loose('glaze', .75)),
    ],
    views=views('wide_pan_pull'), then=dict(seconds=1., move=[0, 0, .05]),
)


def success(r):
    p, t = r.track('pan'), r.points('pan')
    way, sponge, plate = p[-1]-p[0], r.track('sponge')[-1], r.track('plate')[-1]
    return dict(moved_left=way[1] > .03, on_counter=abs(t[:, 2].min()-TOP) < .003 and settled(r, 'pan'), not_over_edge=p[-1][0] > .60, released=np.linalg.norm(t-r.frame('hand')[1], axis=1).min() > .03, still=r.speed('pan') < .03,
                at_sponge=np.linalg.norm((p[-1]-sponge)[:2]) < .28 and way[:2] @ (sponge-p[0])[:2] > 0, others_stay=max(abs(sponge[2]-TOP), abs(plate[2]-TOP)) < .06,
                x_mm=1e3*way[0], y_mm=1e3*way[1])
