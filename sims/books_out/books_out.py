"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0152/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15384.440,15398.200 | 15384.440–15398.200 s | Licence: CC BY 4.0

Take the books out of the hutch's compartment and lay them on the desk. Recording: hifi2_take_the_books_out_of_the_compartment_on_the_computer_desk.

Two cream books, a thick one and a thin one on it, lie on the shelf of the hutch's right bay, their front 27 mm out over its edge. The jaws come from the
front, one above and one below, close at 5.8 s to 54 mm, 2 cm deep (the books are taken 1 mm thicker, pressed together), draw the books out, lower them by 28 cm and let go on the desk from 10.2 s on.
Three corners of the books' front in seven pictures and three of their upper cover after the release give both heights and places to 5 px;
the shelf's front corner, in five pictures, agrees to 7 mm. How deep the jaws reach differs: 19 mm by the corners at rest, 31 mm by the corners seen in the
hand at 7 and 9 s; the first is kept.
"""
import numpy as np

a = np.radians(-12.6)
RIGHT, IN = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])       # along the hutch's front, into the hutch
L, W, SHELF = .235, .155, .2785
corner = np.array([.0545, .3263])                         # the books' left front corner
books = corner+RIGHT*L/2+IN*W/2
hutch = corner-RIGHT*(.005+.316)+IN*.027
cream = dict(rgb=(236, 228, 186), band=(236, 228, 186), ink=(230, 220, 176))

scene = dict(
    title='Take the books out of the hutch and lay them on the desk', task='hifi2_take_the_books_out_of_the_compartment_on_the_computer_desk', exposure=1.25,
    objects=[
        dict(name='thick_book', model=('paperback', dict(size=(W, L, .0455), **cream)), at=[*books.tolist(), SHELF+.0001], yaw=-102.6, mass=.60, friction=.6),
        dict(name='thin_book', model=('paperback', dict(size=(W, L, .0097), **cream)), at=[*books.tolist(), SHELF+.0458], yaw=-102.6, mass=.13, friction=.6),
        dict(name='desk', model=('ledge_hutch', dict(depth=.160, widths=(.300, .300, .250), tall=.588, shelves=(-.310, -.310, SHELF-.5882))), at=[*hutch.tolist(), .5882], yaw=-12.6),
        dict(name='flowers', model=('flower_pot', dict(r=.040, height=.060, petal=(.72, .82, .90), eye=(.80, .76, .40))), at=[*(corner-RIGHT*.16+IN*.02).tolist(), .0002]),
        dict(name='room', model=('work_hall', dict(floor='concrete', back='white', y1=.187)), at=[*corner.tolist(), -.72], yaw=-12.6),
    ],
    views=[dict(eye=(.62, -.62, .62), target=(.14, .22, .16), fov=54), dict(eye=(-.42, -.58, .60), target=(.14, .22, .16), fov=54)],
)


def success(r):
    out = {}
    for n in ('thick_book', 'thin_book'):
        p, x = r.points(n), r.local(r.points(n), 'desk')
        out[n+'_on_the_desk'] = bool(p[:, 2].min() > -.003 and p[:, 2].max() < .075 and x[:, 1].max() < .150 and x[:, 1].min() > -.40)
    return dict(out, thick_book_flat=r.tilt('thick_book') < 5, still=max(r.speed('thick_book'), r.speed('thin_book')) < .02, released=min(r.distance('hand', 'thick_book'), r.distance('hand', 'thin_book')) > .15)
