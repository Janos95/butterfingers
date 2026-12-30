"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0015/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17113.560,17125.320 | 17113.560–17125.320 s | Licence: CC BY 4.0

Pull a chair out from the dining table, right hand. Recording: hifi3_pull_the_dining_chair_out_from_the_dining_table.

A light chair of golden wire stands with its front under the table. The hand comes down over the hoop that is the top of its back, closes at 5.0 s,
drags the chair 49 cm across the floor towards the body until 7.2 s and lets go at 8.7 s. The chair is a free body on four feet.
The wrist camera gives the hoop: 60 cm wide, tilted by 36 degrees, a tube of about 18 mm that lies between the jaws well above their tips. (The glove's
fingers are hollow there, so its tips meet below the tube; our jaws stop at the tube.) The pictures leave open by 2 cm how far above the tips; mass,
friction and the height above the floor are guesses.
"""
import numpy as np

YAW, MIDDLE = -7., (.111, .694)                          # the hoop's middle before the pull


def at(x, y, z=0.):
    """A place given in the chair's and table's own frame."""
    a = np.radians(YAW)
    return [MIDDLE[0]+x*np.cos(a)-y*np.sin(a), MIDDLE[1]+x*np.sin(a)+y*np.cos(a), z]


scene = dict(
    title='Pull the golden wire chair at least 40 cm out from the table', task='hifi3_pull_the_dining_chair_out_from_the_dining_table', exposure=1.1,
    floor=0,                                             # z = 0 is the floor here, so the arm's pedestal may stand on it
    back=.040,                                           # the glove holds the tube 31 to 49 mm above the middle of the pads as it closes; the Franka's end 11 mm above it, and its palm pushed the hoop
    objects=[
        dict(name='chair', model='hoop_chair', at=at(0, 0, .0002), yaw=YAW, mass=3.5, friction=.25),
        dict(name='table', model=('laid_table', dict(x0=-.70, x1=.70, y0=-.40, y1=.40, drop=.055, runner=-.02, flower=.10)), at=at(-.225, .355, .745), yaw=YAW),
        dict(name='plant', model='leafy_plant', at=at(-.42, .20, .7455)),
        dict(name='flowers', model='flower_pot', at=at(-.26, .42, .7455)),
        dict(name='grey_chair', model='padded_chair', at=at(-.580, .062), yaw=YAW+180),
        dict(name='blue_chair_a', model=('padded_chair', dict(rgb=(.13, .20, .34))), at=at(-.62, .92), yaw=YAW),
        dict(name='blue_chair_b', model=('padded_chair', dict(rgb=(.13, .20, .34))), at=at(.02, .93), yaw=YAW+4),
        dict(name='room', model=('storage_hall', dict(floor='epoxy', x0=-2.6, x1=2.6, y0=-2.4, y1=3.2, left='windows')), at=[0, 0, .74]),
    ],
    views=[dict(eye=(1.25, -.95, 1.45), target=(.08, .42, .50), fov=52), dict(eye=(-1.05, -.55, 1.15), target=(.12, .35, .55), fov=50)],
)


def success(r):
    p = r.track('chair')
    return dict(hand_clear=np.linalg.norm(r.points('chair')-r.frame('hand')[1], axis=1).min() > .05,
                pulled=np.linalg.norm(p[-1, :2]-p[0, :2]) > .40, upright=r.tilt('chair') < 2, on_floor=abs(p[-1, 2]-p[0, 2]) < .004, still=np.linalg.norm(p[-1]-p[-50]) < .002,
                released=r.distance('hand', 'chair') > .10, pulled_m=np.linalg.norm(p[-1, :2]-p[0, :2]))
