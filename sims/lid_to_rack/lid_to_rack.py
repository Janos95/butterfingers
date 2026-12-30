"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-24/Tue_Oct_24_18%3A22%3A10_2023/recordings/MP4/28451778.mp4 | 0–3.7 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the pot lid that leans on the tissue box and lay it in the dish rack. Recording: DROID TRI+52ca9b6a+2023-10-24-18h-22m-10s (a person teleoperates a Franka, CC-BY 4.0).

The kitchen is the one of oven_dial, filmed a day earlier with the arm somewhere else. Rack, tissue box and range are clicked in the room cameras. The lid is placed by the wrist camera: the room cameras put it
16 mm further to the left, where the recorded hand would miss the knob; the range stands 5 cm further from the rack than they say, for the same reason. The jaws close on the black knob at 7.3 s, turning the lid a little
and pushing the box 1 mm, and let go above the rack at 14 s. Lid and hand turn against each other: at the end of the way the lid hangs 26 degrees flatter than in the video, and comes to lie flat on the rack's floor
(tilt 8 degrees), where the real one stays propped up by the ribs.
The lid leans back 18 degrees; the pictures say 7 to 15, but below 16 it falls over by itself, as its knob is heavy. So it stands barely: `ready --physics` says DOUBTFUL, 27 of 32 with the lid off by 5 mm and 4 degrees.
Guesses: masses (lid 110 g, rack 550 g, box 250 g), the shape of the ribs, the box's stripes. The cupboards above the counter are 17 cm shallower than the real ones, which hang where the arm waits when an episode begins.
Left out: ladle, cutlery and glass in the rack, cloth, tissue, fork, spoon, knife block, kettle, pan."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose

KITCHEN, YAW = (-.0896, -.6100), -.6
TOP = -.0006                                             # the tiled counter
LEAN, TURN, ROLL = np.radians([18., -6.5, 25.])           # the lid: how far it leans back, where the knob points, how the knob's triangle stands
N = np.array([np.cos(LEAN)*np.sin(TURN), np.cos(LEAN)*np.cos(TURN), np.sin(LEAN)])
FACE = np.array([.7533, -.0885])                         # middle of the lid's face, from the wrist camera
SIDE = np.array([np.cos(TURN), -np.sin(TURN), 0.])
A = np.cos(ROLL)*SIDE+np.sin(ROLL)*np.cross(N, SIDE)
LID = np.stack([A, np.cross(N, A), N], 1)

scene = dict(
    title='Pick up the pot lid and lay it in the dish rack', task='lid_to_rack', exposure=.9, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.021, full=True))),
    objects=[
        dict(name='kitchen', model=('range_kitchen', dict(upper=.86, door=True)), at=[*KITCHEN, TOP-.026], yaw=YAW),
        dict(name='tissues', model='tissues', at=[.7780, -.1945, TOP+.0002], yaw=-.4, **loose('paper', .25)),
        dict(name='rack', model='white_rack', at=[.5092, .1875, TOP+.0002], yaw=5.8, **loose('plastic', .55)),
        dict(name='lid', model='aluminium_lid', at=[*(FACE-.0235*N[:2]), TOP+.0002+.0790*np.cos(LEAN)], quat=mat_quat(LID).tolist(), **loose('metal', .11)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('lid_to_rack'),
)


def success(r):
    lid, rack, box = r.points('lid', of='rack'), r.track('rack'), r.track('tissues')
    return dict(put_down=r.falls('lid') < 1., in_rack=abs(lid[:, 0]).max() < .213 and abs(lid[:, 1]).max() < .149 and lid[:, 2].min() > .005, below_rim=r.points('lid')[:, 2].mean() < .11, lies=not 50 <= r.tilt('lid') <= 130, still=r.speed('lid') < .03,
                rack_stays=np.linalg.norm(rack[-1]-rack[0]) < .06, tissues_stay=np.linalg.norm(box[-1]-box[0]) < .06 and r.tilt('tissues') < 30,
                hand_away=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .04, tilt_deg=r.tilt('lid'))
