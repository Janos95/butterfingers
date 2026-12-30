"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0314/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=1405.760,1416.080 | 1405.760–1416.080 s | Licence: CC BY 4.0

Close the lid of a waste bin from behind. Recording: hifi4_close_the_trash_can_lid__0314_99, right hand, TABLE_Z .375.

The bin stands open on the floor, its lid upright. The closed jaws reach over the lid's upper edge (3.5 s), pull it over to the front (4.0 to 5.5 s) and press it down (6 to 7 s). The hinge comes from
the hand's path between 4.0 and 6.5 s: a circle of 252 mm over 85 degrees, 1.2 mm rms, its plane 3 degrees off upright. Outline of bin and lid: clicked in two wrist frames in the plane of the
shut lid; the lid's front edge is set 12 mm nearer to the hinge than it was clicked, as the finger would otherwise press on the edge and not on the face. Guesses: the bin's height (.32 m, only its upper part matters), friction in the hinge, what lies in the bin, the furniture.
Of two further recordings, laid on the hinge, 530 shuts the lid and 385 leaves it 17 degrees open. The outside camera does not see the hand at the start (it begins 59 cm above the bin)."""
import numpy as np

from engine.materials import GLIDE, hinge, loose

FLOOR = .375-.795-.3045                                  # the hinge is 795 mm below the head camera at the start
HINGE, FRONT = [.027, .119], -48.6                       # on the hinge line; where the bin's front points

scene = dict(
    title='Close the lid of the waste bin', task='hifi4_close_the_trash_can_lid__0314_99', exposure=2.0,
    objects=[
        dict(name='bin', model='seam_lid_bin', at=[*HINGE, FLOOR+.0002], yaw=FRONT, joints={'lid': hinge(mass=.17, width=.265, kind='stiff')}),
        dict(name='table', model=('white_leg_table', dict(width=.70, depth=1.40, height=.74)), at=[.55, 1.95, FLOOR+.74], yaw=70),
        dict(name='chair', model='office_chair', at=[1.45, .95, FLOOR+.001], yaw=120, **loose('metal', 11., glide=GLIDE)),
        dict(name='chair2', model='office_chair', at=[-1.35, 1.35, FLOOR], yaw=30),
        dict(name='railing', model='railing', at=[2.45, 1.30, FLOOR], yaw=100),
        dict(name='room', model=('white_hall', dict(floor='planks')), at=[0, 0, FLOOR+.74]),
    ],
    views=[dict(eye=(.95, -.55, .30), target=(.10, .06, -.42), fov=52), dict(eye=(-.55, -.80, .30), target=(.10, .06, -.42), fov=52)],
)


def success(r):
    q = r.states[:, r.index('bin/lid'), 13]*180/np.pi
    return dict(shut=abs(q[-1]) < 3, was_open=q[0] > 60, still=abs(q[-1]-q[-50:]).max() < .5, hand_away=r.distance('hand', 'bin') > .10 and np.linalg.norm(r.points('bin/lid')-r.frame('hand')[1], axis=1).min() > .08,
                lid_deg=q[-1])
