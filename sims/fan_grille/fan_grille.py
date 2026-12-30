"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 685–701 s | Licence: CC BY 4.0

Put the rear wire grille of a table fan onto its motor: over the shaft and collar, turned so that three small pins go into its three holes.

Recording: HomER v2, video 724 (CC BY 4.0), 685-701 s: a person puts the fan together again. The person holds the motor in one hand; here the fan stands on its foot, tilted up by 30 degrees.
By eye from the film: 40 cm grille, plate, collar, white pins round the collar, the shaft. GUESSES: the pins, 4.0 mm in holes of 4.8 mm and 6.5 mm long, three of them; the collar 39.4 mm in a bore of 40.8 mm;
the ring round the plate's middle that the hand takes, 72 mm; weight 280 g; 60 wires instead of about 100. The path is ours.
"""
import numpy as np

from engine.materials import loose

SEAT, AXIS = np.array([0, 0, .235]), np.array([np.sin(np.radians(60)), 0, np.cos(np.radians(60))])
AT = [.02, -.40, .0002]
scene = dict(
    title='Put the round white wire grille onto the front of the fan motor. At the end the shaft sticks out through its middle, the three small pins beside the shaft are in the three holes of its plate, and the plate lies flat against the motor and stays there by itself.',
    task='fan_assembly', exposure=.8, clearance=.4,
    objects=[
        dict(name='grille', model='fan_grille', at=AT, yaw=20, **loose('plastic', .28)),
        dict(name='fan', model='fan_motor', at=[0, 0, 0]),
        dict(name='table', model='fan_table', at=[0, 0, 0]),
        dict(name='room', model='assembly_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.55, -.75, .75), target=(.0, -.16, .10), fov=50), dict(eye=(.45, -.05, .45), target=(0, 0, .23), fov=40)],
)


def success(r):
    b, R = r.track('grille')[-1][:3], r.frame('grille')[0]
    a = np.radians([90, 210, 330]); q = np.c_[.028*np.cos(a), .028*np.sin(a), 0*a]@R.T+b-SEAT
    high = q@AXIS; mid = b-SEAT; off = np.linalg.norm(mid-AXIS*(mid@AXIS))
    away = np.linalg.norm(r.points('grille', 'hand'), axis=1).min()
    return dict(on_the_shaft=off < .0015, flat_on_the_motor=high.min() > -.001 and high.max() < .0008, front_out=R[:, 2]@AXIS > .99, still=r.speed('grille') < .02, let_go=away > .02,
                off_mm=1e3*off, highest_mm=1e3*high.max(), lowest_mm=1e3*high.min())
