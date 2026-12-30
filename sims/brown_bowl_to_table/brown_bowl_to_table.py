"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0225/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=16036.560,16054.920 | 16036.560–16054.920 s | Licence: CC BY 4.0

Take the brown bowl off the white plate. Recording: hifi4_arrange_the_tableware__0225_928, right hand, only its second move (10.3 to 15.6 s).

The green cup stands on the table already. One jaw goes into the bowl, the jaws pinch its wall (11.9 s), lift it off the plate, carry it 24 cm to the back left just above the table and put it down at 13.6 s;
they open at 14.3 s. Sizes from the jaws and from the wrist video: bowl 117 mm wide, 53 mm high, its rim fitted in two frames before the grip (2 mm), its wall as steep as the jaws hold it while the bowl stays level (25 degrees), wall 3 mm, plate 144 mm, cup 96 mm high, table 48 cm (that one and its edge only to 2 cm).
Table height from the bowl's rim when it is put down. Bowl and cup are clear plastic in reality; here they are drawn solid. The hall behind is a guess.
The Franka's path is ours, not the recorded one: along that its palm strikes the green cup.
"""
import numpy as np

from engine.materials import loose
from engine.success import settled

TABLE, R = (.0700, .1650), .240                             # the round table
PLATE, BOWL = (.0440, .0520), (.0400, .0545)


scene = dict(
    title='Take the brown bowl off the white plate and put it on the table', task='hifi4_arrange_the_tableware__0225_928', exposure=.3,
    objects=[
        dict(name='cup', model='makeup_green_cup', at=[*(.2140, .1960), .0001], yaw=-47, **loose('plastic', .032)),
        dict(name='bowl', model=('makeup_brown_bowl', dict(height=.0535, wide=True)), at=[*BOWL, .0127], **loose('plastic', .060)),
        dict(name='plate', model=('makeup_white_plate', dict(height=.0190, floor=.0125)), at=[*PLATE, .0001], **loose('glaze', .160)),
        dict(name='table', model=('white_round_table', dict(r=R, height=.74)), at=[*TABLE, 0]),
        dict(name='chair', model='office_chair', at=[.95, .75, -.74], yaw=-150),
        dict(name='desk', model=('white_desk', dict(size=(1.2, .55))), at=[-1.05, .95, 0], yaw=70),
        dict(name='room', model=('storage_hall', dict(x0=-2.4, x1=2.6, y0=-2.6, y1=2.6, floor='epoxy', left='windows')), at=[.1, .3, 0]),
    ],
    views=[dict(eye=(.02, -.42, .48), target=(.06, .15, .03), fov=50), dict(eye=(.55, -.12, .42), target=(.06, .15, .03), fov=50)],
)


def success(r):
    p, c, q = r.points('bowl'), r.track('bowl')[-1], r.track('plate')
    return dict(on_table=-.003 < p[:, 2].min() < .003 and settled(r, 'bowl') and np.linalg.norm(c[:2]-TABLE) < R-.03, off_plate=np.linalg.norm(c[:2]-q[-1][:2]) > .105, put_down=r.falls('bowl') < 1.3, still=r.speed('bowl') < .02,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, others_stay=np.linalg.norm(q[-1]-q[0]) < .06 and np.linalg.norm(r.track('cup')[-1]-r.track('cup')[0]) < .06)
