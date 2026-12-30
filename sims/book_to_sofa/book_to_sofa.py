"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0267/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15418.640,15439.480 | 15418.640–15439.480 s | Licence: CC BY 4.0

Move a book from the coffee table to the lounge chair.
Recording: hifi3_move_the_book_from_the_coffee_table_to_the_sofa.
A thick paperback stands on its lower edge on a round tray table.
The jaws come down over it, pinch it in the middle of its top edge at 12 s at a gap of
35.3 mm, and set it down standing beside the orange cushion of the chair at 17 s.
The top edge's four corners, in four pictures before the grasp and five
after the release, give both places to 4 px, and the thickness.
The foot of the blue bottle gives the table's height, and with it the book's: 207 mm.
The tray
table sits at [-.314, .233] so its rim clears the egg chair's shell cleanly (`clear` = 0 cuts; previously 15.1 mm cut).
The cushion is stiff here; in the
recording the book sinks 1 to 2 cm into it while it is let go.
So the book slides up between the jaws when it is set down; for the Franka the hand stays 8 mm back (`back`), because its palm then pressed 1.02 mm into the book."""
import numpy as np

from engine.compile import mat_quat

out = np.array([.907, -.421, 0])/np.hypot(.907, .421)      # from the spine to the fore edge
stand = np.column_stack([out, (0, 0, -1.), np.cross(out, (0, 0, -1.))])
T, L = .0355, .207
middle = np.array([-.1684, .1969, L/2+.0001])

scene = dict(
    title='Move the book to the chair without dropping it', task='hifi3_move_the_book_from_the_coffee_table_to_the_sofa', exposure=1.2, back=.008,
    objects=[
        dict(name='book', model=('paperback', dict(size=(.160, L, T), rgb=(238, 176, 96), band=(240, 214, 90), ink=(120, 70, 40))), at=(middle-stand[:, 2]*T/2).tolist(), quat=mat_quat(stand).tolist(), mass=.55, friction=.6),
        dict(name='tray_table', model='glass_tray', at=[-.314, .233, 0]),
        dict(name='chair', model=('egg_chair', dict(seat=.285)), at=[.331, .467, -.215], yaw=72.5, friction=.8),
        dict(name='bottle', model='water_bottle', at=[-.320, .352, .0002]),
        dict(name='room', model=('blind_room', dict(x0=-3.2, x1=1.9, y0=-2.8, y1=1.5)), at=[0, 0, -.50]),
    ],
    views=[dict(eye=(.55, -.75, .55), target=(.10, .30, -.05), fov=56), dict(eye=(1.05, -.30, .45), target=(.12, .32, -.08), fov=56)],
)


def success(r):
    x = r.local(r.points('book'), 'chair')
    return dict(on_the_seat=bool(np.hypot(*(x[:, :2].min(0)+x[:, :2].max(0))/2) < .31 and -.01 < x[:, 2].min() < .15),
                put_down=r.falls('book') < 1., still=r.speed('book') < .02, released=r.distance('hand', 'book') > .15)
