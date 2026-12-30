"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0029/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=920.400,935.600 | 920.400–935.600 s | Licence: CC BY 4.0

Close the notebook. Recording: hifi_close_the_notebook.

The open cover sticks out over the edge of the desk. The jaws pinch the soft flap along its free edge near the left corner (5.3 s), swing it over the
spine (upright at 8 s), lay it on the pages and let go (11.5 s). The spine follows from the circle the pads draw (radius 160 mm, 4 mm rms); corners, thickness
and the table's height were seen from several sides by the glove camera. In the video the flap bends by more than 90 degrees while the jaws keep their
direction. Here cover and flap are one stiff piece, bent at 45 degrees as at the grasp, so the pads slide around it.
That stiff flap is the biggest guess: with a bend of 20 or 60 degrees the cover slips out. For a moment the pads press into it by 1.2 mm, just over the limit of 1 mm.
"""
import numpy as np

YAW, EDGE = -12., -41.
DEEP = .155
BEND = 45.
FLAP = .017
MU = .35
turn = lambda a, p: np.array([[np.cos(np.radians(a)), -np.sin(np.radians(a))], [np.sin(np.radians(a)), np.cos(np.radians(a))]]) @ p
corner = np.array([.043, .167])                                # of the open cover, near and left
book = corner+turn(YAW, [0, .160])                             # left end of the spine
desk = np.array([0, .240])                                     # a point on the desk's near edge
on = lambda u, v, z=0.: [*(desk+turn(EDGE, [u, v])).tolist(), z]

scene = dict(
    title='Close the notebook', task='hifi_close_the_notebook', exposure=1.25,
    objects=[
        dict(name='notebook', model=('notebook', dict(deep=DEEP, flap=FLAP, bend=BEND, spine=.0280, block=.0235)), at=[*book.tolist(), 0], yaw=YAW, joints={'cover': dict(mass=.11, damping=.02, friction=.02, mu=MU)}),
        dict(name='fan', model='square_fan', at=[.035, .485, 0], yaw=14),
        dict(name='flowers', model=('flower_pot', dict(r=.036, height=.075, blooms=9, bloom=.021, spread=.055, petal=(.90, .82, .22), eye=(.80, .66, .10), pot=(.90, .91, .90))), at=[.350, .275, 0]),
        dict(name='grommet', model='cable_grommet', at=[-.097, .510, 0]),
        dict(name='desk', model='bow_desk', at=on(0, 0), yaw=EDGE),
        dict(name='stool', model='rosette_stool', at=[-.20, .10, -.7385], yaw=20),
        dict(name='chair', model=('shell_chair', dict(rgb=(.62, .66, .65))), at=[-.64, .38, -.7385], yaw=62),
        dict(name='cabinet', model=('cabinet', dict(size=(.80, .60, 1.45), rgb=(.78, .81, .83))), at=[-1.15, 1.15, -.74], yaw=70),
        dict(name='swivel', model='office_chair', at=[.75, 1.65, -.74], yaw=150),
        dict(name='room', model=('work_hall', dict(x0=-2.6, x1=3.0, y0=-2.6, y1=2.1, back='brick')), at=[0, 0, 0], yaw=18),
    ],
    views=[dict(eye=(.62, -.10, .46), target=(.12, .30, .06), fov=50), dict(eye=(-.25, -.12, .42), target=(.13, .30, .06), fov=52)],
)


def success(r):
    q = r.angle('notebook/cover')
    return dict(hand_clear=np.linalg.norm(r.points('notebook/cover')-r.frame('hand')[1], axis=1).min() > .05,
                was_open=r.angle('notebook/cover', 0) < 5, closed=q > 170, still=abs(q-r.angle('notebook/cover', -50)) < .5, released=r.distance('hand', 'notebook/cover') > .05, cover_deg=q)
