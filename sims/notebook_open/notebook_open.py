"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0090/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5206.400,5215.840 | 5206.400–5215.840 s | Licence: CC BY 4.0

Open the notebook. Recording: hifi2_open_the_notebook.

The jaws stand astride the free edge of a closed A5 notebook, one above the cover, the other beside it. The hand rises, the pad beside the edge takes the
cover along (5.2 s), and the two swing it up over the spine and let it fall open (6.6 s). The book's place comes from its corners seen from several sides,
the grip and the circle the pads draw (148 mm, 1 mm rms). The real cover is limp; here it is one stiff board on a hinge, with the page block fixed to the table.
"""
import numpy as np

YAW = -67.
MU = .5
a = np.array([np.cos(np.radians(YAW)), np.sin(np.radians(YAW))])      # along the spine, towards the wearer
o = np.array([-a[1], a[0]])                                           # from the spine to the free edge
corner = np.array([.2815, .1546])                                     # near end of the free edge
book = corner-.210*a-.148*o

scene = dict(
    title='Open the notebook', task='hifi2_open_the_notebook', exposure=1.3,
    objects=[
        dict(name='notebook', model=('notebook', dict(along=.210, deep=.148, block=.0092, board=.0026, spine=.0106, rgb=(.115, .185, .225), printed=True, q0=3.13, low=3., corner=.008, loop=False, ribbon=False, strap=.127)),
             at=[*book.tolist(), 0], yaw=YAW, joints={'cover': dict(mass=.060, damping=.004, friction=.004, mu=MU)}),
        dict(name='table', model=('bowed_table', dict(half=(.53, .30))), at=[.02, .52, 0], yaw=-31),
        dict(name='chair', model='office_chair', at=[1.15, .72, -.74], yaw=100),
        dict(name='chair_2', model='office_chair', at=[-.75, 1.95, -.74], yaw=150),
        dict(name='chair_3', model='office_chair', at=[-.10, 2.45, -.74], yaw=170),
        dict(name='robot', model='delivery_robot', at=[.80, 2.75, -.74], yaw=-15),
        dict(name='shelf', model='cubby_shelf', at=[1.90, 3.55, -.74], yaw=0),
        dict(name='desk', model=('table', dict(x0=-.6, x1=.6, y0=-.3, y1=.3)), at=[-1.75, 1.45, 0], yaw=20),
        dict(name='room', model=('loft', dict(x0=-3.2, x1=3.0, y0=-2.4, y1=4.0, floor='epoxy', left='windows', right='white', back='white')), at=[0, 0, -.74], yaw=0),
    ],
    views=[dict(eye=(.60, -.16, .42), target=(.17, .20, .05), fov=50), dict(eye=(-.22, -.14, .40), target=(.17, .20, .05), fov=52)],
)


def success(r):
    q = r.angle('notebook/cover')
    return dict(hand_clear=np.linalg.norm(r.points('notebook/cover')-r.frame('hand')[1], axis=1).min() > .05,
                was_shut=r.angle('notebook/cover', 0) > 175, open=q < 10, still=abs(q-r.angle('notebook/cover', -50)) < .5, released=r.distance('hand', 'notebook/cover') > .05, cover_deg=q)
