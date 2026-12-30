"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0070/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10486.920,10505.760 | 10486.920–10505.760 s | Licence: CC BY 4.0

Take the blue glass out of the brown bowl and hold it up.
Recording: hifi4_arrange_the_tableware__0070_712, left hand, its first part: seconds 3.4 to 7.1.
The jaws close on the glass below its middle (5.6 s of the recording), lift it out of the bowl (6.2 s) and carry it 12 cm high to the far left; here the sim ends, with a second of holding still.
In the recording
the glass is then stood on the table, but the jaws do not open at all when they let go (65 mm throughout): that cannot be replayed, so the setting down is left out.
Measured in the wrist video: the bowl's rim (radius 66.5 mm, 17 rim points in three frames, 1 to 2 px), its wall from the jaws (3 mm).
From the head video (2 cm): plate, apple, case, the table's outline.
The glass is 65 mm wide at the grip (jaws); it is clear in the video and built in plain pale blue here.
Guesses: how high the glass is (140 mm), its weight; the bowl's depth (46 mm), its foot, the pattern of the table, the room.
The pen of the video is left out.
Glass, bowl and plate were moved together by 1.6 mm, less than our measurement of the place can tell: before, 18 of 32 copies passed with them 5 mm and 4 degrees off, now 23 (doubtful: 28 are wanted)."""
import numpy as np

from engine.materials import loose

scene = dict(
    title='Take the blue glass out of the brown bowl and hold it up', task='hifi4_arrange_the_tableware__0070_712', exposure=.5, then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='glass', model='blue_glass', at=[-.0596, .103, .0117], **loose('glass', .23)),
        dict(name='bowl', model='brown_bowl', at=[-.0556, .104, .0056], **loose('glaze', .19)),
        dict(name='plate', model='white_plate', at=[-.0566, .100, .0002], **loose('glaze', .36)),
        dict(name='apple', model=('apple', dict(width=.074)), at=[-.089, .408, .0002], yaw=30, **loose('food', .20)),
        dict(name='case', model=('glasses_case', dict(length=.145, r=.024)), at=[-.395, .346, .0002], yaw=-52, **loose('plastic', .08)),
        dict(name='table', model='triangle_table', at=[-.200, .1925, 0]),
        dict(name='chair', model='office_chair', at=[-.12, .95, -.74], yaw=10),
        dict(name='blue_chair', model='office_chair', at=[-1.15, -.35, -.74], yaw=110),
        dict(name='bench', model=('white_bench', dict(size=(1.0, .5))), at=[1.15, .25, 0], yaw=80),
        dict(name='room', model=('storage_hall', dict(x0=-2.6, x1=2.4, y0=-2.4, y1=2.6, floor='concrete', back='windows', left='brick')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.52, -.48, .52), target=(-.04, .18, .02), fov=48), dict(eye=(-.62, -.45, .52), target=(-.04, .18, .02), fov=48)],
)


def success(r):
    p = r.points('glass')
    return dict(lifted=p[:, 2].min() > r.points('bowl')[:, 2].max(), held=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() < .045, firm=np.ptp([r.local(r.frame('glass', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .006,
                upright=r.tilt('glass') < 30, bowl_stays=np.linalg.norm((r.track('bowl')[-1]-r.track('bowl')[0])[:2]) < .06, bowl_upright=r.tilt('bowl') < 30)
