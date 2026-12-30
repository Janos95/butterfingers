"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0091/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=18709.680,18720.080 | 18709.680–18720.080 s | Licence: CC BY 4.0

Take the toothbrush out of the cup. Recording: hifi_take_the_toothbrush_out_of_the_cup.

The brush stands head up in a light green tumbler on the ledge of a washbasin and leans on the rim nearest the person. The jaws close on its narrow
neck at 6.7 s, just under the head, turn it square to themselves, and lift it out by 8.3 s; it stays in the hand to the end. Measured in the wrist video
at w135 to w160: the foot of the tap gives the height of the ledge (.684 m below the head camera), the rim and side of the tumbler give its place, and four
points on the head and neck of the brush give its lean, length and size. Where the butt stands in the tumbler cannot be seen; it stands where the brush stays put.
"""
import numpy as np

from engine.compile import mat_quat

# Seat the unseen butt at the foot of the cup. The flat back bears on the near rim.
BUTT, L = np.array([.21321, .43019, .00490]), .180
azimuth, lean = np.radians([11.25, 30.4])
out = np.array([-np.sin(azimuth), -np.cos(azimuth), 0.])
up = out*np.sin(lean)+[0, 0, np.cos(lean)]
back = out*np.cos(lean)-[0, 0, np.sin(lean)]
roll = np.radians(-1.6)
back = np.cos(roll)*back + np.sin(roll)*np.cross(up, back)

scene = dict(
    title='Take the toothbrush out of the cup', task='hifi_take_the_toothbrush_out_of_the_cup', exposure=1.5,
    objects=[
        dict(name='brush', model=('soft_brush', dict(length=L, head=1.2)), at=(BUTT+L*up).tolist(), quat=mat_quat(np.column_stack([back, np.cross(up, back), up])).tolist(), mass=.016, friction=.5),
        dict(name='cup', model=('tumbler_cup', dict(r=.037, foot=.0300, height=.098, rgb=(.66, .76, .50), rough=.2)), at=[.2085, .4065, 0], mass=.070, friction=.5),
        dict(name='basin', model=('deck_basin', dict(size=(.72, .42), tap=(-.010, .125), handle=(35, .072, .183, .010, .0034), high=.009)), at=[.132, .270, 0], yaw=-1),
        dict(name='soap', model=('pump_bottle', dict(rgb=(.84, .84, .74), size=(.070, .044, .155), label=(.86, .85, .78))), at=[-.13, .405, 0], yaw=-14),
        dict(name='sprayer', model='trigger_sprayer', at=[.015, .392, 0], yaw=62),
        dict(name='cabinet', model=('sink_cabinet', dict(size=(.48, .46), height=.69)), at=[.79, -.05, -.74], yaw=-52),
        dict(name='rack', model='basin_stand', at=[-1.02, .36, -.74], yaw=62),
        dict(name='locker', model='tall_locker', at=[-1.75, 1.65, -.74], yaw=28),
        dict(name='chair', model='office_chair', at=[1.30, 1.55, -.74], yaw=120),
        dict(name='wire_chair', model='wire_chair', at=[.95, 1.95, -.74], yaw=10),
        dict(name='bench', model='white_bench', at=[-.1, 3.9, 0], yaw=4),
        dict(name='room', model=('glazed_hall', dict(x0=-2.6, x1=2.5, y0=-2.2, y1=6.0, balcony='back')), at=[0, 0, 0], yaw=0),
    ],
    views=[dict(eye=(.62, -.16, .46), target=(.17, .36, .06), fov=52), dict(eye=(-.26, -.10, .34), target=(.19, .38, .06), fov=50)],
)


def success(r):
    p, c = r.points('brush'), r.points('cup')
    q = np.array([r.local(r.frame('brush', i)[1], 'hand', i) for i in range(-50, 0)])
    return dict(out=p[:, 2].min() > c[:, 2].max()+.01, held=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() < .012, firm=np.ptp(q, axis=0).max() < .002,
                cup_upright=r.tilt('cup') < 30, cup_in_place=np.linalg.norm(r.track('cup')[-1]-r.track('cup')[0]) < .06)
