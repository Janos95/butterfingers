"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0065/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10700.600,10715.600 | 10700.600–10715.600 s | Licence: CC BY 4.0

Pull open a small drawer on top of a dresser, right hand. Recording: hifi_open_the_small_drawer_on_the_dresser.

The jaws pinch the rose-shaped knob at 8.4 s, pull it towards the body from 8.6 to 11.6 s and let go at 12.3 s. The recorded
path jumps 13 mm sideways between 8.2 and 8.8 s while the glove holds the knob; the place of the dresser is chosen between the two, and the drawer
comes out 6 cm instead of 8. How far the board above overhangs the drawer is a guess; with 2 cm instead of 1 it keeps our jaws off the knob. The left drawer opens 1.5 cm, then the book is in its way.
`ready --physics` is DOUBTFUL, "start 27/32 with the hand off by 5 mm": the recorded jaws have few mm to spare on the knob.
The Franka's path is ours, not the recorded one, which gives the arm nothing it can follow: it pinches the knob and holds it all the way, where the path before hooked it (fitting the path again would overwrite it).
The arm stands on a pedestal on the floor, right of the dresser.
"""
import numpy as np

YAW, FACE, H = -13., (.1470, .0910), .760                   # the drawer's closed face behind the knob; height of the dresser


def at(x, y, z=0.):
    """A place given in the dresser's own frame."""
    a = np.radians(YAW)
    return [FACE[0]+x*np.cos(a)-y*np.sin(a), FACE[1]+x*np.sin(a)+y*np.cos(a), z]


scene = dict(
    title='Open the small drawer on the right at least 5 cm', task='hifi_open_the_small_drawer_on_the_dresser', exposure=1.2, floor=0.,
    objects=[
        dict(name='dresser', model=('rococo_dresser', dict(filled=True, over=.010)), at=at(0, 0), yaw=YAW, joints={'drawer': dict(mass=.35, damping=3, friction=.8, mu=.6), 'left_drawer': dict(mass=.35, damping=3, friction=.8, mu=.4, limits=[0., .015])}),
        dict(name='book', model='old_book', at=at(-.226, -.105, H+.0002), yaw=YAW+4),
        dict(name='green_book', model=('old_book', dict(size=(.150, .105, .034), cover=(.05, .13, .10))), at=at(-.385, .075, H+.1122), yaw=YAW+15),
        dict(name='glasses', model='spectacles', at=at(-.174, .013, H+.1122), yaw=YAW-25),
        dict(name='phone', model='phone', at=at(-.075, -.200, H+.0003), yaw=YAW+6),
        dict(name='railing', model=('railing', dict(length=4.4)), at=at(-3.3, 1.8, 2.6205), yaw=YAW),
        dict(name='hall', model=('hall', dict(wall=.212, x0=-1.75, x1=.62)), at=at(0, 0), yaw=YAW),
    ],
    views=[dict(eye=at(.24, -.62, 1.30), target=at(-.10, .02, .86), fov=60), dict(eye=at(-.42, -.40, 1.08), target=at(-.02, -.02, .83), fov=52)],
)


def success(r):
    travel = [r.angle('dresser/drawer', i) for i in range(-50, 0)]
    return dict(hand_clear=np.linalg.norm(r.points('dresser/drawer')-r.frame('hand')[1], axis=1).min() > .05,
                open=travel[-1] > .05, still=np.ptp(travel) < .002, released=r.distance('hand', 'dresser/drawer') > .20, travel_m=travel[-1])
