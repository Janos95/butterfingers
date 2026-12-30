"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0143/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17959.640,17972.400 | 17959.640–17972.400 s | Licence: CC BY 4.0

HiFi-UMI close_the_folder__0143_1489, left hand. A pale yellow A4 box file lies open on a white desk, a paper bag in it, its cover leans back 23 degrees beyond upright. From 3.9 to 8 s the outer side of
the left jaw pushes the cover over from behind and follows it down until it is shut. The path is as recorded.
Measured from three pictures of the head camera and two of the wrist camera together: the file's place and turn, its size (309 x 240 x 40 mm, cover 236 mm wide) and how far it stands open (113 degrees); the place of
the desk's near edge and the pen box. The hand's own path gives the same hinge (contact 195 to 225 mm from the crease all the way down).
Guessed: the weights (file 600 g, cover 120 g), the crease as one plain hinge (the real spine bends at two), its stop at 114 degrees, the desk's feet, cartons, chair, flowers' place, room."""
import numpy as np

from engine.materials import hinge, loose

GROUND = -.74
YAW = -21.5                                                # the desk
MID = (-.105, .080)                                        # its middle


def on(u, v, z=0.):
    """A place seen from the middle of the desk."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [float(MID[0]+c*u-s*v), float(MID[1]+s*u+c*v), z]


scene = dict(
    title='Close the yellow folder', task='hifi4_close_the_folder__0143_1489', exposure=.7, real={'folder/cover': 113},
    objects=[
        dict(name='folder', model='box_file', at=[-.0171, .0968, .0002], yaw=4.7, **loose('paper', .60), joints={'cover': hinge(.12, .236, 'plain', mu=.5)}),
        dict(name='desk', model='bowed_desk', at=on(0, .035), yaw=YAW),
        dict(name='pens', model='brown_pen_box', at=[-.215, .325, .0002], yaw=-19),
        dict(name='flowers', model=('flower_pot', dict(r=.030, height=.050, blooms=7, bloom=.017, spread=.034, petal=(.88, .42, .58), eye=(.95, .80, .40), petals=7, pot=(.92, .92, .91))), at=on(.42, .10, .0002), yaw=0),
        dict(name='carton', model=('block', dict(size=(.40, .32, .30), rgb=(.60, .45, .30))), at=on(-1.05, .32, GROUND), yaw=YAW+8),
        dict(name='carton2', model=('block', dict(size=(.34, .30, .24), rgb=(.66, .51, .35))), at=on(-1.06, .31, GROUND+.3002), yaw=YAW-5),
        dict(name='chair', model=('shell_chair', dict(rgb=(.86, .87, .88))), at=on(.95, -.55, GROUND), yaw=YAW+60),
        dict(name='room', model=('work_hall', dict(floor='concrete', y1=.62)), at=on(0, 0), yaw=YAW),
    ],
    views=[dict(eye=(.10, -.62, .62), target=(-.03, .10, .05), fov=52), dict(eye=(.75, .02, .50), target=(-.03, .10, .05), fov=52)],
)


def success(r):
    t = r.track('folder')
    return dict(shut=abs(r.angle('folder/cover')) < 6, folder_stays=np.linalg.norm(t[-1]-t[0]) < .06, still=r.speed('folder/cover') < .03,
                hand_away=np.linalg.norm(r.points('folder/cover')-r.frame('hand')[1], axis=1).min() > .04)
