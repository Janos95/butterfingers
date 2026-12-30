"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0344/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=6552.680,6568.320 | 6552.680–6568.320 s | Licence: CC BY 4.0

Stack two books. Recording: hifi2_stack_two_books, left hand.

A thin white book lies with its spine 48 mm out over the left edge of a small desk. The lower jaw goes in under it, the jaws close at 7.8 s to 13.1 mm
and lift the book at a slant, carry it over the desk and let its far edge down on a yellow book at 12.4 to 13.2 s; there it falls flat.
Seven points on the white book, two on the yellow one and the desk's edge and far corner, seen in four or five pictures each, give the places to 2 to 7 mm.
The recorded height sinks by 14 mm between grasp and release; the desk stands at the height of the grasp.
"""
import numpy as np

a = np.radians(8)
ACROSS, ALONG = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])      # of the desk and the white book
white = np.array([-.3073, .0325])+ACROSS*.148/2+ALONG*.210/2
desk = np.array([-.258, .030])+ACROSS*.31+ALONG*.215
b = np.radians(-3.6)
yellow = np.array([.021, .376])+np.array([np.cos(b), np.sin(b)])*.170/2-np.array([-np.sin(b), np.cos(b)])*.245/2

scene = dict(
    title='Stack two books', task='hifi2_stack_two_books', exposure=1.15,
    objects=[
        dict(name='white_book', model=('paperback', dict(size=(.148, .210, .0131), rgb=(236, 237, 236), band=(226, 227, 226), ink=(52, 56, 64))), at=[*white.tolist(), .0001], yaw=8, mass=.22, friction=.6),
        dict(name='yellow_book', model=('paperback', dict(size=(.170, .245, .018), rgb=(206, 202, 214), band=(232, 214, 30), ink=(34, 32, 44), high=.10)), at=[*yellow.tolist(), .0001], yaw=-3.6, mass=.45, friction=.6),
        dict(name='desk', model=('white_desk', dict(size=(.62, .51))), at=[*desk.tolist(), 0], yaw=8),
        dict(name='room', model=('blind_room', dict(x0=-2.6, x1=.36, y0=-2.6, y1=.40, window=(-2.0, -.02))), at=[*desk.tolist(), -.74], yaw=8),
    ],
    views=[dict(eye=(-.55, -.42, .50), target=(-.06, .21, .03), fov=54), dict(eye=(.20, -.48, .52), target=(-.08, .21, .03), fov=54)],
)


def success(r):
    w, y, d = r.points('white_book'), r.points('yellow_book'), r.local(r.points('white_book'), 'desk')
    c, top = r.local(w.mean(0)[None], 'yellow_book')[0], y[:, 2].max()
    return dict(on_the_yellow_book=bool(abs(c[0]) < .085+.03 and abs(c[1]) < .1225 and w[:, 2].max() > top+.008), above_the_desk=bool(abs(d[:, 0]).max() < .31 and abs(d[:, 1]).max() < .255),
                lies_flat=r.tilt('white_book') < 15, still=r.speed('white_book') < .02, yellow_stays=r.speed('yellow_book') < .06 and abs(y[:, 2].min()) < .06 and np.linalg.norm(r.track('yellow_book')[-1]-r.track('yellow_book')[0]) < .10, released=r.distance('hand', 'white_book') > .15)
