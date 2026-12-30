"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-23/Mon_Oct_23_13%3A43%3A21_2023/recordings/MP4/28451778.mp4 | 0–4.22 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a saucepan by its handle from the middle of a gas range and set it on the grate beside it. Recording: DROID TRI+52ca9b6a+2023-10-23-13h-43m-21s (18.0 s).

The pan leans on two fingers of the back left grate, its handle down. The jaws close on the flat handle 12 cm from the pan's middle (6.9 to 7.8 s), lift it 8 cm, bring it level and let go at 14.4 s with the pan over the burner.
Measured: grates, burners, hob, panel, lid and handle from both room cameras (1 to 3 mm), the pan's rim at the start and at the end as a circle in both (centre 2 mm, tilt about 3 degrees), its depth from the height of the grate's
fingers, the block under the handle in both room cameras. The stove is level within the error of the cameras.
Where the pan leans at the start the sim decides: laid down at the measured place it settles to a tilt of 26 degrees, 9 mm from there; in the video it is 20. So it is let go a little tilted, a centimetre above the grate, and ends
1.2 cm from its place in the last picture. Guessed: weight (.35 kg), all physics values, what stands behind the arm. Left out: coffee maker and plastic bag on the left counter, the camera's stand, the robot's own cable."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

HOB, WIRES = .0645, .0950                                # the white top; the top of the grates' fingers
GOAL = (.698, .120)                                      # the pan's middle in the last picture

scene = dict(
    title='Take the beige saucepan and set it level on the leftmost burner grate', task='saucepan_on_grate', exposure=0.,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0217, full=True, points=.005))),
    objects=[
        dict(name='range', model='gas_range', at=[0, 0, 0]),
        dict(name='pots', model='range_pots', at=[0, 0, 0]),
        dict(name='pan', model='small_saucepan', at=[.71904, .02588, .10300], quat=[.09745, -.19972, -.43453, .87281], **loose('metal', .35)),
        dict(name='stand', model=('robot_stand', dict(ground=-.850)), at=[0, 0, 0]),
    ],
    views=views('saucepan_on_grate'),
)


def success(r):
    m, at = r.frame('pan')
    return dict(near=np.linalg.norm(at[:2]-GOAL) < .055, level=r.tilt('pan') < 6, on_grate=abs(at[2]-WIRES) < .006, put_down=r.falls('pan') < 1., still=r.speed('pan') < .02,
                hand_clear=np.linalg.norm(r.points('pan')-r.frame('hand')[1], axis=1).min() > .04, off_cm=100*float(np.linalg.norm(at[:2]-GOAL)))
