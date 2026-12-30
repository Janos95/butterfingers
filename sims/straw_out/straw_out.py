"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0051/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=18047.720,18059.440 | 18047.720–18059.440 s | Licence: CC BY 4.0

Take the straw out of the cup. Recording: hifi2_take_the_straw_out_of_the_cup, done with the left hand.

The wrist video shows the wide purple straw with a bend: one leg stands in a beaker and leans on its rim, the other points at the hand. The
end, the bend and the rim were clicked in five to six wrist frames (rays 10 to 13 degrees apart, 3 mm). How the hidden leg stands follows
from the bend and the rim. The jaws close on the free leg (6.7 s); the hand pulls the straw out by 7.8 s and holds it to the end.
"""
import numpy as np

from engine.compile import mat_quat

CUP = np.array([-.0565, .2594])                                     # beaker axis, seen from above
END, BEND = np.array([-.0904, .1546, .1594]), np.array([-.0647, .2073, .1335])
R, LEG, FLOOR, RIM, WIDE = .0038, .1390, .0062, .086, .0352         # straw; height of the beaker's floor; height and half width of its rim
way = (BEND-END)[:2]/np.linalg.norm((BEND-END)[:2])                 # both legs lie in this upright plane
b = BEND[:2]-CUP
reach = -b@way-np.sqrt((b@way)**2-b@b+(WIDE-R-.0014)**2)            # from the bend to the rim
steep = np.arctan2(BEND[2]-RIM, reach)
up = np.r_[-way*np.cos(steep), np.sin(steep)]
side = np.cross(np.r_[way[1], -way[0], 0], up)
side *= np.sign(side@(END-BEND))
bend = BEND+[0, 0, FLOOR+.0006+R*np.cos(steep)+LEG*np.sin(steep)-BEND[2]]      # the leg ends on the floor
ANGLE = float(np.degrees(np.arccos(up@(END-BEND)/np.linalg.norm(END-BEND))))

scene = dict(
    title='Take the straw out of the cup and hold it up', task='hifi2_take_the_straw_out_of_the_cup', exposure=1.4,
    objects=[
        dict(name='straw', model=('bent_straw', dict(leg=LEG, angle=round(ANGLE, 1))), at=bend.tolist(), quat=mat_quat(np.column_stack([side, np.cross(up, side), up])).tolist(), mass=.004, friction=.6),
        dict(name='cup', model='two_tone_beaker', at=[*CUP, 0], mass=.20, friction=.5),
        dict(name='table', model='rose_check_table', at=[-.08, .31, 0], yaw=36),
        dict(name='plate', model=('bread_plate', dict(r=.075)), at=[.006, .435, 0]),
        dict(name='toast', model=('toast', dict(width=.100, length=.112)), at=[.013, .430, .0185], yaw=-28),
        dict(name='rack', model=('steel_rack', dict(length=2.5, depth=.50, shelves=(-.52, -.10, .32, .78), top=1.15)), at=[-1.02, .47, 0], yaw=66),
        dict(name='chair', model='chair', at=[.17, 1.10, -.74], yaw=-65),
        dict(name='chair_left', model='chair', at=[-.98, -.10, -.74], yaw=60),
        dict(name='desk', model=('white_desk', dict(size=(.60, 1.1))), at=[1.25, .62, 0], yaw=-14),
        dict(name='desk_far', model=('white_desk', dict(size=(.9, .5))), at=[.85, 1.95, 0], yaw=8),
        dict(name='room', model=('work_hall', dict(x0=-2.4, x1=3.2, y0=-2.4, y1=3.6, back='red_brick')), at=[0, 0, -.002]),
    ],
    views=[dict(eye=(.30, -.18, .40), target=(-.05, .27, .05), fov=52), dict(eye=(-.42, -.02, .24), target=(-.05, .25, .07), fov=50)],
)


def success(r):
    q = np.array([r.local(r.frame('straw', i)[1], 'hand', i) for i in range(-50, 0)])      # the last half second, seen from the hand
    p, g = r.points('straw'), r.points('cup')
    return dict(out=p[:, 2].min() > g[:, 2].max()+.01, held=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() < .015, firm=np.ptp(q, axis=0).max() < .002,
                cup_upright=r.tilt('cup') < 30, cup_in_place=np.linalg.norm(r.track('cup')[-1]-r.track('cup')[0]) < .06)
