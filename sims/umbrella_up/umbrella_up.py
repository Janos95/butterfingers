"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0145/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9306.080,9315.840 | 9306.080–9315.840 s | Licence: CC BY 4.0

Pick a folded umbrella up from a table. Recording: hifi4_pick_up_the_umbrella_from_the_table__0145_814, right hand, TABLE_Z .745.

The wearer steps up to the table with closed jaws (to 3.4 s); they open, come down on both sides of the strapped middle (5 s), close on it (5.8 s, 50 mm) and lift the umbrella
25 cm (7 s), its far end rising; there it stays to the end. Table, box and umbrella: 29 clicks in head and wrist frames, 2 pixels; the table comes out square, 98 cm, at this height, and
the hand grips where the umbrella's middle was clicked. The umbrella is one stiff body of the width the closed jaws show; the real cloth gives way from 65 to 50 mm. Guesses: its weight, room and chairs.
Recordings 910 and 930, laid on the first grip, pass too. `ready --physics`: DOUBTFUL, start 22/32 with the umbrella off by 5 mm and 4 deg: its thick stiff middle
touches one finger while the jaws come down, where real cloth would give way."""
import numpy as np

from engine.materials import GLIDE, loose

END, AZ = np.array([.1290, .3040]), 120.6                # the end of its handle on the table; where its far end points
CORNER, YAW = [.4366, .3532], 123.4                      # the table's right corner and the direction of the edge from there to the back
FLOOR = -.725

scene = dict(
    title='Pick up the folded umbrella from the table', task='hifi4_pick_up_the_umbrella_from_the_table__0145_814', exposure=-1.4,
    objects=[
        dict(name='umbrella', model='plaid_umbrella', at=[*END.tolist(), 0], yaw=AZ, **loose('cloth', .34)),
        dict(name='table', model=('white_square_table', dict(size=(.980, .980))), at=[*CORNER, 0], yaw=YAW),
        dict(name='box', model='green_tray_box', at=[-.662, .620, 0], yaw=YAW-80),
        dict(name='chair', model='office_chair', at=[.72, 1.02, FLOOR], yaw=150, **loose('metal', 11., glide=GLIDE)),
        dict(name='chair2', model='office_chair', at=[-1.25, .15, FLOOR], yaw=20),
        dict(name='room', model='blinds_office_turned', at=[-.60, 1.10, FLOOR], yaw=33.4),
    ],
    views=[dict(eye=(.62, -.28, .62), target=(.02, .42, .06), fov=52), dict(eye=(-.75, -.20, .60), target=(.04, .42, .06), fov=52)],
)


def success(r):
    u = r.points('umbrella')
    held = np.array([r.local(r.frame('umbrella', -k)[1], 'hand', -k) for k in range(1, 50, 7)])       # the last half second
    return dict(lifted=u[:, 2].min() > .03, in_hand=np.linalg.norm(u-r.frame('hand')[1], axis=1).min() < .035 and np.ptp(held, axis=0).max() < .01, lift_mm=1e3*u[:, 2].min())
