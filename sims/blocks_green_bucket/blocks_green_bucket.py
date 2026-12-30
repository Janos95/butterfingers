"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0042/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=11306.640,11326.280 | 11306.640–11326.280 s | Licence: CC BY 4.0

HiFi-UMI tidy_up_the_building_blocks__0042_660, right hand. Three small wooden blocks stand on a table with a printed cloth; one after the other the hand puts them into a paper bucket at the left end.
Here only its first 7.6 s are used: the nearer green block (jaws 34.8 mm apart, gripped at 3.8 s) goes over the rim and is let go at 6.3 s. The rule takes either green block, for the text does not say which. The path is as recorded, only cut.
Measured from the head and the wrist camera together: the table's height, middle and turn, the bucket's place (within 1 cm), foot, rim and height (rim 19.7 cm across, 16.8 cm high), the three blocks' places and turns (within 5 mm) and their size (from the jaws: 33 to 36 mm).
Guessed: the weights (blocks 30 g, bucket 140 g), the bucket's back, the room behind stairs and pillars, both chairs, the exact flowers."""
import numpy as np

from engine.materials import loose

MID, YAW = (.225, .207), -43.8                             # the table
BUCKET, RIM, HIGH = (-.072, .268), .0984, .168


def on(u, v, z=0.):
    """A place seen from the middle of the table, u along its long side."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [float(MID[0]+c*u-s*v), float(MID[1]+s*u+c*v), z]


GREEN, YELLOW = ('hand_block', dict()), ('hand_block', dict(size=(.0335, .0335, .0350), rgb=(.80, .66, .02), name='yellow'))
objects = [
    dict(name='green_front', model=GREEN, at=[.195, .054, .0002], yaw=-38., **loose('wood', .030)),
    dict(name='green_back', model=GREEN, at=[.3665, .0790, .0002], yaw=-12., **loose('wood', .030)),
    dict(name='yellow', model=YELLOW, at=[.338, .226, .0002], yaw=34., **loose('wood', .030)),
    dict(name='bucket', model='cream_bucket', at=[*BUCKET, .0002], yaw=120., **loose('paper', .14)),
    dict(name='table', model='daisy_table', at=on(0, 0), yaw=YAW),
    dict(name='flowers', model=('flower_pot', dict(r=.036, height=.060, blooms=7, bloom=.016, spread=.040, petal=(.90, .52, .22), eye=(.95, .75, .30), petals=5, pot=(.90, .90, .88))), at=on(-.233, .215, .0002), yaw=YAW),
    dict(name='succulent', model=('flower_pot', dict(r=.028, height=.040, blooms=5, bloom=.018, spread=.026, petal=(.62, .50, .56), eye=(.50, .42, .46), petals=7, pot=(.92, .92, .91))), at=on(-.110, .225, .0002), yaw=YAW),
    dict(name='chair', model='chair', at=on(-.80, .35, -.74), yaw=YAW+100),
    dict(name='chair2', model=('shell_chair', dict(rgb=(.60, .64, .62))), at=on(.78, .18, -.74), yaw=YAW-90),
    dict(name='room', model='stair_hall', at=on(0, 0), yaw=YAW),
]
scene = dict(title='Put either green cube into the bucket', task='hifi4_tidy_up_the_building_blocks__0042_660', exposure=.5, work=[[.195, .054, .06], [.338, .226, .06], [-.072, .268, .22]], objects=objects,
             views=[dict(eye=on(.20, -.75, .55), target=on(-.05, 0, .04), fov=52), dict(eye=on(-.85, -.35, .60), target=on(-.05, 0, .04), fov=52)])


def in_bucket(r, name):
    """The whole block between the bucket's walls and under its rim."""
    p = r.local(r.points(name), 'bucket')
    return bool(np.hypot(p[:, 0], p[:, 1]).max() < RIM and p[:, 2].min() > 0 and p[:, 2].max() < HIGH-.02)


def stays(r, name, far=.06):
    t = r.track(name)
    return bool(np.linalg.norm(t[-1]-t[0]) < far)


def success(r):
    inside = [n for n in ('green_front', 'green_back') if in_bucket(r, n)]
    rest = [n for n in ('green_front', 'green_back', 'yellow') if n not in inside]
    return dict(green_in_bucket=len(inside) > 0, put_down=max([r.falls(n) for n in inside], default=0) < 2.3, still=all(r.speed(n) < .03 for n in inside),
                bucket_stands=r.tilt('bucket') < 30 and stays(r, 'bucket', .04), others_stay=all(stays(r, n) for n in rest),
                hand_away=min([np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in inside], default=0) > .05)
