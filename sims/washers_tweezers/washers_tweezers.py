"""Source: https://huggingface.co/datasets/TacVerse/xtac-umi-g1-place-washer-with-tweezers (dataset) | 7.8–37.267 s | Licence: CC BY-SA 4.0

five washers from the table into a blue box with tweezers. Not counted before it is finished; stand-ins below.

TacVerse/xtac-umi-g1-place-washer-with-tweezers (Hugging Face, CC BY-SA 4.0), episode 20, hand-held grippers with recorded paths. From 7.8 s on the right hand works alone: five times it picks a washer and lays
it into the box; the left one only helps to turn the tweezers before that. So the task begins with them in the jaws.

Measured in the head picture at the end, with the five places where the hand let go as the scale (23 mm apart in the recorded path): washers 15.5 to 16 mm wide, holes 7 to 8, so M8 (DIN 125: 16 x 8.4 x 1.6);
tweezers 140 mm long, tips 12 mm apart when they lie free; box 185 mm at the rim, about 60 high (the hand carries over it 65 mm above the table); places of the washers beside it. From the recorded path: the tips
are 98 mm from the hand's point and go to the same height at all ten touches (within 1.4 mm); the tweezers stand upright, 63 degrees to the fingers, the hand looks 33 degrees down.
Squeeze: the grippers' touch sensors read .1 to .4 N at the legs while the tips are open, .3 to 1.5 N while they hold a washer; the jaws close by .6 to .8 mm between the two.

Stand-ins: the legs do not bend, they turn about one hinge at the closed end with a spring (1.15 N m per radian: .5 N for a millimetre at the jaws, in the range of the sensors); a real leg would bend under a
hard squeeze and limit the force at the tips. Tweezers 45 degrees to the fingers, not 63: at 63 the Franka's wrist camera, narrower than the recording's, would not see the tips. Room and plug strip left out.
Weights computed (washer 1.8 g, tweezers 18 g), box .12 kg and frictions guessed. The path is ours.

Tried 27 December: the Franka's path holds one tip in the hole and one outside; with the jaws no wider than there, 3 mm beside takes none of the five, 12 mm beside takes all when it is the other tip that comes into the hole.
32 random hands from the start and 32 with four in the box and the tips over the fifth: none. The wrist camera does not see the tips, the fingers are before them: how deep they are shows only from outside.
"""
import numpy as np

from engine.compile import quat_mat
from engine.materials import loose

HAND = [.100, -.095, .150]                               # the hand's point at the start
WASHERS = [(-.051, -.114), (-.034, -.098), (-.031, -.079), (-.012, -.105), (.015, -.085)]

scene = dict(
    title='Use the tweezers in the gripper to put all five washers from the table into the blue box. Leave the box where it is.', task='washers_tweezers', exposure=.9, holding=.011, clearance=1.0,
    objects=[
        dict(name='tweezers', model='washer_tweezers', at=HAND, yaw=90, mass=.010, friction=.4, joints={'spring': dict(mass=.008, friction=0., damping=.002, stiffness=1.15, rest=.0546, mu=.4, q0=0.)}),
        *[dict(name=f'washer{i+1}', model='steel_washer', at=[x, y, .0001], yaw=20*i, **loose('metal', .0018)) for i, (x, y) in enumerate(WASHERS)],
        dict(name='box', model='washer_box', at=[0, 0, .0001], **loose('plastic', .12)),
        dict(name='table', model=('table', dict(x0=-.70, x1=.50, y0=-.45, y1=.60, white=True)), at=[0, 0, 0]),
        dict(name='room', model=('work_hall', dict(floor='concrete', back='white')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.16, -.38, .26), target=(.01, -.05, .02), fov=48), dict(eye=(.02, -.30, .12), target=(.01, -.09, .02), fov=46)],
)


def success(r):
    n = [f'washer{i+1}' for i in range(5)]
    p = [r.points(w, 'box') for w in n]
    inside = [np.abs(x[:, 0]).max() < .088 and np.abs(x[:, 1]).max() < .058 and x[:, 2].max() < .030 and x[:, 2].min() > .0005 for x in p]
    hand = r.states[:, r.index('hand'), :3]              # taken by the tips (90 mm from the hand's point), never by the jaws themselves: they would be within 3 cm
    # Only while the washer is in the air on its way to the box: who picks the dropped tweezers up again may come near the ones that lie on the table.
    box, turn = r.track('box'), quat_mat(r.states[:, r.index('box'), 3:7].T)
    def nearest(w):
        x, y, z = np.einsum('jit,tj->it', turn, r.track(w)-box)     # in the box's frame
        low = (r.mesh(w) @ quat_mat(r.states[:, r.index(w), 3:7].T)[2]).min(0)+r.track(w)[:, 2]
        air = (low > .015) & ~((abs(x) < .093) & (abs(y) < .063) & (z < .060))
        return np.linalg.norm(r.track(w)-hand, axis=1)[air].min(initial=1.)
    near = [nearest(w) for w in n]
    return dict(in_box=all(inside), with_tweezers=min(near) > .035, box_stands=r.tilt('box') < 5 and np.linalg.norm(r.track('box')[-1]-r.track('box')[0]) < .06,
                still=max(r.speed(w) for w in n) < .03, inside=sum(map(int, inside)), nearest_mm=1e3*min(near))
