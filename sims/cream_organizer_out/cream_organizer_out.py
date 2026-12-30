"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0205/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=3898.680,3905.120 | 3898.680–3905.120 s | Licence: CC BY 4.0

Pull open the drawer of a small organizer on a dresser, right hand. Recording: hifi4_open_the_small_drawer_on_the_dresser__0205_242.

The jaws pinch the clear knob (2.5 to 3.0 s), pull the drawer 11 cm straight out (3.0 to 4.3 s), let go and leave. The organizer is the one of `organizer_open`; its front, clicked in the
wrist video, measures 239 x 66 mm, and front, knob and hand path agree within 5 mm. The dresser is the one of `compact_drawer`, its place good to 3 cm. What lies in the drawer is
part of it. Guesses: the drawer's weight, the far room.
The Franka's path is ours, not the recorded one, which only hooked: it pinches the clear knob (fitting the path again would overwrite it).
"""
import numpy as np

from engine.materials import slide

FACE, YAW, H = (.0222, .2750), 14.2, .760                  # the organizer's closed face at the knob; height of the dresser


def at(x, y, z=0.):
    """A place seen from the organizer's closed face: x to the right, y towards the wall, z above the dresser's top."""
    a = np.radians(YAW)
    return [FACE[0]+x*np.cos(a)-y*np.sin(a), FACE[1]+x*np.sin(a)+y*np.cos(a), z]


scene = dict(
    title='Pull the drawer of the small organizer on the dresser open, at least 8 cm', task='hifi4_open_the_small_drawer_on_the_dresser__0205_242', exposure=.9,
    objects=[
        dict(name='organizer', model='filled_organizer', at=at(0, 0, .0002), yaw=YAW, joints={'drawer': slide(.22)}),
        dict(name='dresser', model=('rococo_dresser', dict(spread=.2745, half=.470, bay=.080, deep=.159, wave=.025, oval=1.55)), at=at(.262, .215, -H), yaw=YAW,
             joints={'drawer': slide(.35, 'wood'), 'left_drawer': slide(.35, 'wood')}),
        dict(name='vase', model='rose_vase', at=at(-.095, .270, .1118), yaw=30),
        dict(name='chair', model=('padded_chair', dict(rgb=(.30, .32, .33))), at=at(.92, .02, -H), yaw=YAW+75),
        dict(name='far_chair', model='office_chair', at=at(1.65, -.25, -H), yaw=YAW+130),
        dict(name='room', model=('storage_hall', dict(x0=-1.3, x1=3.6, y0=-3.0, y1=.40, floor='epoxy')), at=at(0, 0, .74-H), yaw=YAW),
    ],
    views=[dict(eye=at(.42, -.62, .50), target=at(0, .02, .05), fov=54), dict(eye=at(-.46, -.42, .40), target=at(0, .02, .04), fov=54)],
)


def success(r):
    q = r.angle('organizer/drawer')
    return dict(open=q > .08, still=abs(q-r.angle('organizer/drawer', -50)) < .002, released=r.distance('hand', 'organizer/drawer') > .15,
                hand_clear=np.linalg.norm(r.points('organizer/drawer')-r.frame('hand')[1], axis=1).min() > .05, travel_m=q)
