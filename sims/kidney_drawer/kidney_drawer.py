"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0062/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=859.440,869.320 | 859.440–869.320 s | Licence: CC BY 4.0

Close the large drawer under the dresser, right hand. Recording: hifi3_close_the_large_drawer_under_the_dresser.

Test only: held-out recording. The upper drawer of a white dressing table stands 24 cm out. The jaws, 36 mm apart, come round its gold knob at 3.6 s and
their tips push the bowed front home until 7.2 s. Front, knob, table edge and column were located in the wrist video, to about 1.5 cm; within that,
the whole table stands 6 mm further right than measured, so that the open jaws leave the knob free on their way back. How deep the front
stands when shut, and how far it is open, follows from the tips at the end and at the start of the push.
"""
import numpy as np

A = np.radians(-6.1)                                      # the drawer moves along (.106, .994)
OPEN, FACE = .2440, (.0735*np.cos(A)-.3875*np.sin(A), .0735*np.sin(A)+.3875*np.cos(A))          # foremost line of the closed front
EDGE = ((-.110, .430), (-.090, .360), (-.030, .325), (.040, .303), (.140, .290), (.250, .312), (.360, .335), (.500, .335), (.650, .300), (.780, .245), (.860, .212), (.900, .225),
        (.895, .270), (.840, .400), (.740, .540), (.600, .650), (.420, .710), (.220, .725), (.050, .690), (-.060, .600), (-.105, .510))


def local(x, y):
    """A place given in the recording's frame, seen from the closed front."""
    x, y = x-FACE[0], y-FACE[1]
    return (round(float(x*np.cos(A)+y*np.sin(A)), 4), round(float(-x*np.sin(A)+y*np.cos(A)), 4))


scene = dict(
    title='Close the large drawer under the dresser', task='hifi3_close_the_large_drawer_under_the_dresser', exposure=1.1,
    objects=[
        dict(name='vanity', model=('kidney_vanity', dict(outline=tuple(local(*p) for p in EDGE), pedestal=local(.720, .400))), at=[*FACE, 0], yaw=-6.1,
             joints={'drawer': dict(mass=1.4, damping=6, friction=2., mu=.5, q0=OPEN)}),
        dict(name='flowers', model=('flower_pot', dict(petal=(.88, .74, .30), eye=(.70, .62, .82), pot=(.90, .90, .89), height=.12, r=.040, spread=.075)), at=[.36, .61, .7603]),
        dict(name='chair', model='office_chair', at=[1.75, .10, 0], yaw=-120),
        dict(name='room', model=('loft', dict(x0=-1.9, x1=3.0, y0=-2.8, y1=.77, h=2.8, floor='epoxy', left='white', right='windows')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.62, -.62, 1.25), target=(.16, .28, .55), fov=52), dict(eye=(.72, -.50, 1.02), target=(.10, .22, .56), fov=50)],
)


def success(r):
    out = [r.angle('vanity/drawer', i) for i in range(-50, 0)]
    return dict(hand_clear=np.linalg.norm(r.points('vanity/drawer')-r.frame('hand')[1], axis=1).min() > .05,
                closed=out[-1] < .010, still=np.ptp(out) < .002, released=r.distance('hand', 'vanity/drawer') > .10, open_m=out[-1])
