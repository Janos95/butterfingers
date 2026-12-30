"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0083/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=6408.840,6423.680 | 6408.840–6423.680 s | Licence: CC BY 4.0

Pull open the drawer of a small desk organizer, right hand. Recording: hifi_pull_open_the_organizer_drawer.

The jaws pinch the crystal knob at 7.3 s, pull it 11 cm towards the body from 8.0 to 10.4 s and let go at 11.3 s.
"""
import numpy as np

YAW, FACE = 0., (.0555, .2085)                            # the drawer's closed face, at the knob


def at(x, y, z=0.):
    """A place given in the organizer's own frame."""
    a = np.radians(YAW)
    return [FACE[0]+x*np.cos(a)-y*np.sin(a), FACE[1]+x*np.sin(a)+y*np.cos(a), z]


scene = dict(
    title='Pull open the organizer drawer at least 8 cm', task='hifi_pull_open_the_organizer_drawer', exposure=1.3,
    objects=[
        dict(name='organizer', model='drawer_organizer', at=at(0, 0), yaw=YAW, joints={'drawer': dict(mass=.16, damping=2, friction=.6, mu=.6)}),
        dict(name='table', model='block_table', at=at(-.06, .125, 0), yaw=YAW),
        dict(name='plant', model='potted_plant', at=at(.16, .275), yaw=20),
        dict(name='chair', model='chair', at=at(.95, .35, -.74), yaw=YAW+80),
        dict(name='room', model=('loft', dict(floor='planks', back='windows', left='white', y1=1.0)), at=at(0, 0, -.74), yaw=YAW),
    ],
    views=[dict(eye=at(.32, -.42, .38), target=at(0, -.02, .03), fov=54), dict(eye=at(-.34, -.22, .20), target=at(0, -.04, .03), fov=50)],
)


def success(r):
    travel = [r.angle('organizer/drawer', i) for i in range(-50, 0)]
    return dict(hand_clear=np.linalg.norm(r.points('organizer/drawer')-r.frame('hand')[1], axis=1).min() > .05,
                open=travel[-1] > .08, still=np.ptp(travel) < .002, released=r.distance('hand', 'organizer/drawer') > .20, travel_m=travel[-1])
