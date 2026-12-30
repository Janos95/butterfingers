"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0185/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=19652.680,19666.560 | 19652.680–19666.560 s | Licence: CC BY 4.0

Take the small spoon out of the cup. Recording: hifi2_take_the_small_spoon_out_of_the_cup.

The wrist video shows the flat golden handle standing between the jaws, parallel to them, its end just above their edge, and the rim of
the glass beside it; that and the grip give the lean of the spoon. The head camera gives the glass and the table. The jaws close on the
paddle at 6 s, pull the spoon out by 7.5 s and hold it over the table to the end. The clear glass is drawn in the
colour that shows through it.
"""
import numpy as np

from engine.compile import mat_quat

GLASS, TIP, END = np.array([.0335, .0917]), np.array([.0332, .0917, .0093]), np.array([.0360, .1395, .1245])     # glass axis; bowl end and handle end of the spoon
L = .125
up = (END-TIP)/np.linalg.norm(END-TIP)
face = np.array([-.52, -.84, .14])                       # the paddle's flat side lies along the jaws in the wrist video
face -= (face @ up)*up
face /= np.linalg.norm(face)

scene = dict(
    title='Take the small spoon out of the cup and hold it up', task='hifi2_take_the_small_spoon_out_of_the_cup', exposure=1.6,
    objects=[
        dict(name='spoon', model=('paddle_spoon', dict(length=L, thick=.0032)), at=(TIP+L*up).tolist(), quat=mat_quat(np.column_stack([face, np.cross(up, face), up])).tolist(), mass=.013, friction=.5),
        dict(name='glass', model='small_glass', at=[*GLASS, 0], mass=.16, friction=.5),
        dict(name='table', model=('honey_table', dict(r=.265)), at=[-.005, .178, 0]),
        dict(name='chair_a', model='chair', at=[-.52, 1.12, -.74], yaw=25),
        dict(name='chair_b', model='chair', at=[.05, 1.55, -.74], yaw=-15),
        dict(name='chair_c', model='chair', at=[1.25, 1.15, -.74], yaw=-50),
        dict(name='side_table', model='wire_table', at=[.46, .92, -.74]),
        dict(name='desk', model=('white_desk', dict(size=(1.4, .62))), at=[-1.55, 1.75, 0], yaw=75),
        dict(name='room', model=('room', dict(rack=False)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.36, -.22, .36), target=(.03, .10, .05), fov=52), dict(eye=(-.26, -.12, .22), target=(.03, .10, .06), fov=50)],
)


def success(r):
    q = np.array([r.local(r.frame('spoon', i)[1], 'hand', i) for i in range(-50, 0)])      # the last half second, seen from the hand
    p, g = r.points('spoon'), r.points('glass')
    return dict(out=p[:, 2].min() > g[:, 2].max()+.01, held=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() < .012, firm=np.ptp(q, axis=0).max() < .002,
                glass_upright=r.tilt('glass') < 3, glass_in_place=np.linalg.norm(r.track('glass')[-1]-r.track('glass')[0]) < .02)
