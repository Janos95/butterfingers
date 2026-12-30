"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0181/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=2055.480,2062.960 | 2055.480–2062.960 s | Licence: CC BY 4.0

Lift the file box high above the round table and hold it there. Recording: hifi3_pick_up_the_folder_from_the_desk.

A cardboard box file overhangs a small round table. One jaw goes under its near end, the other above (4.4 s), they close on its thickness while the hand already
rises (5.0 s, held at a gap of 64 mm) and lift it by more than half a metre, turning it upright. Its place, thickness and the table's height come from three corners seen
from several sides by the glove camera. The mass is a guess: an empty A4 box file weighs 0.3 to 0.4 kg.
"""
import numpy as np

YAW = 10.
THICK = .0655
MU = .6
turn = lambda p: np.array([[np.cos(np.radians(YAW)), -np.sin(np.radians(YAW))], [np.sin(np.radians(YAW)), np.cos(np.radians(YAW))]]) @ p
BACK = .008
corner = np.array([.098, .056])+turn([0, BACK])                # near and right
middle = corner+turn([-.1225, .1575])

scene = dict(
    title='Lift the file box at least 40 cm above the round table and hold it there', task='hifi3_pick_up_the_folder_from_the_desk', exposure=1.3,
    objects=[
        dict(name='folder', model=('file_box', dict(size=(.245, .315, THICK))), at=[*middle.tolist(), 0], yaw=YAW, mass=.32, friction=MU),
        dict(name='table', model='shelf_table', at=[-.055, .372, 0], yaw=15),
        dict(name='glasses', model='spectacles', at=[-.03, .54, 0], yaw=-15),
        dict(name='power_bank', model=('block', dict(size=(.075, .125, .022), r=.006, rgb=(.90, .90, .89))), at=[.115, .460, .0112], yaw=12),
        dict(name='phone', model='phone', at=[-.04, .345, -.28], yaw=70),
        dict(name='desk', model=('desk', dict(x0=0, x1=.62, y0=-.6, y1=.6)), at=[.75, .10, .24], yaw=8),
        dict(name='chair', model='office_chair', at=[-.05, 2.10, -.50], yaw=170),
        dict(name='far_table', model=('table', dict(x0=-.6, x1=.6, y0=-.3, y1=.3)), at=[.95, 2.35, .24], yaw=8),
        dict(name='chair_2', model='office_chair', at=[1.15, 1.70, -.50], yaw=200),
        dict(name='room', model=('loft', dict(x0=-3.0, x1=2.8, y0=-2.4, y1=3.6, floor='grey', left='windows', right='white', back='white')), at=[0, 0, -.50], yaw=12),
    ],
    views=[dict(eye=(.62, -.42, .42), target=(-.02, .18, .10), fov=52), dict(eye=(-.62, -.36, .46), target=(-.02, .18, .12), fov=54)],
)


def success(r):
    z = r.track('folder')[:, 2]
    return dict(firm=np.ptp([r.local(r.frame('folder', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                lifted=z[-1]-z[0] > .4, still_in_hand=r.distance('hand', 'folder') < .25)
