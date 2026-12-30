"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0329/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=1586.880,1599.880 | 1586.880–1599.880 s | Licence: CC BY 4.0

Pull the whiteboard. Recording: hifi3_pull_the_whiteboard.

The left hand grips the near post of a whiteboard on castors at 5 s and pulls it 14 cm along its length; at 10 s it lets go.
The post's front face was placed by its width in the wrist video, board and panel by their edges there (1 deg off). The board is one free body on four
rounded castors that do not turn, and slides. Its mass, 3 kg, is not the real one: it gives the drag, 6.6 N, that some 10 kg would have on rolling castors.
"""
import numpy as np

FLOOR, POST, YAW = -.74, [-.2108, .3862], 76.

scene = dict(
    title='Pull the whiteboard at least 10 cm along its length, to the front', task='hifi3_pull_the_whiteboard', exposure=1.1,
    objects=[
        dict(name='board', model='rolling_board', at=[*POST, FLOOR+.0001], yaw=YAW, mass=3., friction=.1),
        dict(name='bin', model='flip_bin', at=[.09, .72, FLOOR+.0003], yaw=YAW),
        dict(name='toilet', model='toilet', at=[-.95, .62, FLOOR+.0003], yaw=65),
        dict(name='chair', model='office_chair', at=[.72, 1.35, FLOOR+.0003], yaw=-30),
        dict(name='robot', model='delivery_robot', at=[.75, 2.15, FLOOR+.0003], yaw=-20),
        dict(name='room', model=('storage_hall', dict(x0=-1.45, x1=3.6, y0=-2.2, y1=2.9, floor='marble', right='glass')), at=[0, 0, 0], yaw=-25),
    ],
    views=[dict(eye=(.95, -1.05, 1.05), target=(-.08, .62, .05), fov=62), dict(eye=(.38, -.42, .78), target=(-.18, .45, .28), fov=56)],
)


def success(r):
    # The board stands more than 10 cm further along its own length, upright, at rest and out of the hand.
    a = np.radians(YAW)
    way = r.frame('board')[1]-r.frame('board', 0)[1]
    turn = r.frame('board')[0] @ r.frame('board', 0)[0].T
    return dict(on_the_floor=abs(way[2]) < .004,
                pulled=-(way[:2]@[np.cos(a), np.sin(a)]) > .10, upright=r.tilt('board') < 1, straight=turn[0, 0] > np.cos(np.radians(10)), still=r.speed('board') < .02,
                released=np.linalg.norm(r.points('board')-r.frame('hand')[1], axis=1).min() > .06, moved_mm=1e3*np.linalg.norm(way))
