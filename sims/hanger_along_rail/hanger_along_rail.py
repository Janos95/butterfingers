"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-26/Thu_Oct_26_14%3A33%3A09_2023/recordings/MP4/28451778.mp4 | 0–6.23 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a wooden hanger off the upper bar of a wire shoe rack and hang it back on the same bar farther to the left. Recording: DROID TRI+52ca9b6a+2023-10-26-14h-33m-09s (26.5 s, a person
teleoperates a Franka, CC-BY 4.0).

What happens: the jaws miss the hook at 7 s, grip its bend at 9.4 s, lift the hanger off the bar, carry it past the rack's left end, miss the bar once at 18 to 20 s (there the hand pushes the rack: about 4 cm at
its left end in the video, 1.7 cm here), and hang it on the bar at 24.8 s, 44 cm farther to the left. It swings and stays.
Measured: rack, dresser, book, slippers, bottle and hanger from points clicked in both room cameras, the drawn scene lies on the video; the arm's table leans (.030, -.004). The hanger ends 2 cm from its
place in the video.
Path with `late`: at frame 350 (24.77 s) the video still shows the hook in the jaws, .2 s after the command to open; the measured width moves at 24.78 s. Let go at the command, the hook fell in front of the bar.
The path of the recorded hand is unedited. The Franka's is ours: with the recorded one its narrower pads slid off the hook. It grips the hanger elsewhere on the same way and does not miss the bar.
Doubts: the wire is 5 mm thick (a common hanger's is 3 to 4), the jaws' reading was 9. In the video the hook swivels in the wood by about 25 degrees when it is gripped, here it is stiff, so the wood hangs
turned by as much while it is carried. Guesses: weight and friction of the rack, the bed and walls behind.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

T = -.0617                                               # the dresser's top
FOOT, YAW = np.array([.8267, -.2696, T+.0003]), 27.3     # the rack: foot of its front post at the right end, direction
A = np.radians(YAW)
ACROSS, ALONG = np.array([np.cos(A), np.sin(A), 0]), np.array([-np.sin(A), np.cos(A), 0])
BAR = .3185                                              # middle of the upper bar above the rack's feet


def on(u, v, h=0.):
    """A place given in the rack's frame."""
    return [round(float(q), 4) for q in FOOT+u*ACROSS+v*ALONG+[0, 0, h]]


scene = dict(
    title="Hang the brown wooden hanger on the left half of the shoe rack's upper bar", task='hanger_along_rail', exposure=.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.007, full=True, points=.005))),
    objects=[
        dict(name='hanger', model='brown_hanger', at=[.78332, -.17012, .18590], quat=(.05709, -.04379, -.53137, .84408), **loose('metal', .13)),
        dict(name='rack', model='loaded_rack', at=on(0, 0), yaw=YAW, **loose('metal', 2.9)),
        dict(name='dresser', model='dark_dresser', at=[.262, .362, T], yaw=-60.2),
        dict(name='slippers', model='slippers', at=[.462, -.078, T+.0002], yaw=28),
        dict(name='book', model='bedroom_paperback', at=[.432, .047, T+.0002], yaw=13),
        dict(name='bottle', model='bedroom_green_bottle', at=[.690, -.3137, T+.0002]),
        dict(name='room', model='pale_bedroom', at=[0, 0, 0]),
        dict(name='stand', model=('robot_stand', dict(ground=-.8748)), at=[0, 0, 0]),
    ],
    views=views('hanger_along_rail'),
)


def success(r):
    R, t = r.frame('rack')
    H, h = r.frame('hanger')
    a, d = H.T @ (R @ [0, 0, BAR]+t-h), H.T @ R[:, 1]    # the bar in the hanger's frame: a point and its direction
    along = -a[0]/d[0] if abs(d[0]) > .3 else np.inf     # where it goes through the plane of the hook
    _, y, z = a+along*d if np.isfinite(along) else (0, 9., 9.)
    track = r.track('rack')
    slid = np.linalg.norm(track[-1][:2]-track[0][:2])
    hand = np.linalg.norm(r.points('hanger')-r.frame('hand')[1], axis=1).min()
    return dict(in_the_hook=bool(-.020 < y < .024 and .040 < z < .076), on_the_left_half=bool(.42 < along < .79), swings_gently=r.speed('hanger') < .35, let_go=hand > .05, rack_stands=bool(slid < .08 and r.tilt('rack') < 5),
                along_mm=1e3*along, across_mm=1e3*y, height_mm=1e3*z, speed=r.speed('hanger'), hand_mm=1e3*hand, rack_mm=1e3*slid)
