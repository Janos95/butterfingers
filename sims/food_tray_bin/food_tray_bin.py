"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0098/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=11265.680,11275.680 | 11265.680–11275.680 s | Licence: CC BY 4.0

Throw the disposable food container into the trash can. Recording: hifi3_throw_the_disposable_food_container_into_the_trash_can.

An empty board tray is lifted off a round table by one of its short walls at 4.6 s and dropped into an eight-sided bin on the floor at 6.9 s.
Table, tray and bin were fitted to clicked points of the wrist video (2 px off). The tray is about as long as the bin is wide.
"""
import numpy as np

BIN, TURN = [.084, -.052, -.740], 10.

scene = dict(
    title='Throw the disposable food container into the trash can', task='hifi3_throw_the_disposable_food_container_into_the_trash_can', exposure=1.1,
    objects=[
        dict(name='tray', model='board_tray', at=[.2357, .3085, .0001], yaw=55.2, mass=.030, friction=.6),
        dict(name='table', model=('oiled_table', dict(r=.33, legs='wood')), at=[.331, .424, 0], yaw=-14.5),
        dict(name='bin', model='octagon_bin', at=[BIN[0], BIN[1], BIN[2]+.0003], yaw=TURN),
        dict(name='cup', model='travel_mug', at=[.540, .300, .0002]),
        dict(name='chair', model='office_chair', at=[-1.10, 1.55, -.7397], yaw=20),
        dict(name='grey_chair', model='padded_chair', at=[-.40, 2.05, -.7397], yaw=10),
        dict(name='room', model=('storage_hall', dict(x0=-3.0, x1=3.4, y0=-2.4, y1=3.2, floor='concrete', back='windows')), at=[0, 0, 0], yaw=24),
    ],
    views=[dict(eye=(-.75, -.55, .62), target=(.16, .16, -.28), fov=56), dict(eye=(-.42, -.52, .30), target=(.10, .03, -.36), fov=54)],
)


def success(r):
    # The whole tray has come to rest inside the bin.
    a = np.radians(np.arange(8)*45+22.5+TURN)
    p = r.points('tray')-np.array(BIN)
    return dict(in_bin=(p[:, :2]@np.array([np.cos(a), np.sin(a)])).max() < .118 and p[:, 2].min() > -.003 and p[:, 2].max() < .285, still=r.speed('tray') < .02,
                released=np.linalg.norm(r.points('tray')-r.frame('hand')[1], axis=1).min() > .06)
