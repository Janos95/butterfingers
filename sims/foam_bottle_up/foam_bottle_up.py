"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0054/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9109.200,9122.240 | 9109.200–9122.240 s | Licence: CC BY 4.0

Stand the small black soap bottle up. Recording: hifi4_stand_the_fallen_bottle_upright__0054_549, left hand, 3.4 to 11.6 s.

The bottle lies on its side at the right front corner of a black washstand, its pump towards the edge. The jaws come from above and close on the pump's stem (6.0 to 6.8 s), lift the bottle, turn the hand level
and set it down upright (8.8 s); the bottle turns by some 30 degrees between the jaws on the way. They open at 9.7 s. Stem 19 mm from the jaws; body 56 mm wide and 58 mm high from the way the hand goes between
lying and standing and from five wrist frames (5 mm); washstand 87 x 48 cm from its corners in seven frames (2 cm), height .689 m below the camera. A guess: the tap, what is below the slab, the room behind.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

NEAR, YAW = (-.046, .048), -25.2                            # the slab's corner nearest to the person, and how it stands
u, v = [np.array([np.cos(np.radians(YAW+a)), np.sin(np.radians(YAW+a))]) for a in (0, 90)]
on = lambda x, y, z=.0003: [*(np.array(NEAR)+x*u+y*v).round(4).tolist(), z]
c, s = np.cos(np.radians(8)), np.sin(np.radians(8))         # the way the pump points
LIES = np.array([[-s, 0, c], [c, 0, s], [0, 1., 0]])
STEM = np.array([-.044, .213])

scene = dict(
    title='Stand the small black soap bottle upright', task='hifi4_stand_the_fallen_bottle_upright__0054_549', exposure=.55,
    objects=[
        dict(name='bottle', model='foam_bottle', at=[*(STEM-.098*np.array([c, s])).tolist(), .0282], quat=mat_quat(LIES).tolist(), **loose('plastic', .110)),
        dict(name='washstand', model=('basin_counter', dict(width=.87, depth=.48, basin=((-.62, .075), (-.20, .365)))), at=[*NEAR, 0], yaw=YAW),
        dict(name='white_bottle', model=('pump_bottle', dict(rgb=(.90, .90, .82), size=(.080, .062, .205), label=(.86, .74, .42))), at=on(-.280, .415), yaw=YAW, **loose('plastic', .60)),
        dict(name='pink_bottle', model=('pump_bottle', dict(rgb=(.90, .70, .70), size=(.068, .046, .183), label=(.93, .84, .84))), at=on(-.170, .405), yaw=YAW, **loose('plastic', .45)),
        dict(name='box', model=('white_desk', dict(size=(.9, .45))), at=[.70, 2.35, 0], yaw=-15),
        dict(name='room', model=('storage_hall', dict(x0=-2.6, x1=2.8, y0=-2.4, y1=3.2, floor='concrete', left='windows')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.45, -.22, .42), target=(-.10, .24, .04), fov=50), dict(eye=(-.42, -.25, .46), target=(-.12, .24, .04), fov=50)],
)


def success(r):
    p = r.points('bottle')
    return dict(upright=r.tilt('bottle') < 4, on_slab=-.003 < p[:, 2].min() < .003, put_down=r.falls('bottle') < 1.3, still=r.speed('bottle') < .02, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                others_stay=all(np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) < .06 for n in ('white_bottle', 'pink_bottle')))
