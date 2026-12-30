"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0154/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=14148.000,14159.880 | 14148.000–14159.880 s | Licence: CC BY 4.0

Put the office supplies into the open storage box. Recording: hifi3_pick_up_the_office_supplies_and_put_them_into_the_open_storage_box.

The supplies are a pair of blue scissors on the desk, the same as in scissors_box. The fingertips stand in the finger loops, squeeze the
inner bars together at 4.2 s, carry the scissors over and let go in the pulled-out tray at 8.3 s. Box and scissors were clicked in the
wrist video with a camera fitted to the hand path; the desk's outline comes from the rectified table view.
"""
import numpy as np

scene = dict(
    title='Put the scissors into the open storage box', task='hifi3_pick_up_the_office_supplies_and_put_them_into_the_open_storage_box', exposure=1.1,
    objects=[
        dict(name='scissors', model=('scissors', dict(scale=1.26)), at=[.3228, .1548, .0048], yaw=58.6, mass=.032, friction=.65),
        dict(name='box', model='tray_case', at=[-.1185, .4272, 0], yaw=-41., mass=.70, friction=.5),
        dict(name='desk', model=('oak_desk', dict(x0=-.50, x1=.50, y0=-.47, y1=.47)), at=[.19, .40, 0], yaw=-11),
        dict(name='keyboard', model='keyboard', at=[.17, .64, 0], yaw=-58),
        dict(name='chair', model='chair', at=[.95, .05, -.74], yaw=-70),
        dict(name='chair2', model='chair', at=[.45, 1.55, -.74], yaw=10),
        dict(name='rack', model='steel_rack', at=[1.6, 2.9, 0], yaw=-20),
        dict(name='room', model=('storage_hall', dict(x0=-.52, x1=4.2, y0=-2.2, y1=3.6, back='glass', right='windows')), at=[.19, .40, 0], yaw=-11),
    ],
    views=[dict(eye=(.62, -.12, .50), target=(.06, .34, .02), fov=56), dict(eye=(.12, -.02, .40), target=(-.16, .36, .02), fov=54)],
)


def success(r):
    p = r.points('scissors', 'box')
    return dict(box_stays=np.linalg.norm(r.track('box')[-1]-r.track('box')[0]) < .10,
                in_tray=np.abs(p[:, 0]).max() < .085 and p[:, 1].min() > -.197 and p[:, 1].max() < .02 and -.003 < p[:, 2].min() < .012 and p[:, 2].max() < .070,
                box_in_place=r.tilt('box') < 2, box_moved_mm=1e3*np.linalg.norm(r.track('box')[-1]-r.track('box')[0]),
                put_down=r.falls('scissors') < 1.3, still=r.speed('scissors') < .02 and r.speed('box') < .02, released=np.linalg.norm(r.points('scissors')-r.frame('hand')[1], axis=1).min() > .10)
