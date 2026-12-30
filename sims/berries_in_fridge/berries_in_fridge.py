"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0288/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17277.280,17286.520 | 17277.280–17286.520 s | Licence: CC BY 4.0

Put the plate with the strawberry into the refrigerator. Recording: hifi3_put_the_strawberries_into_the_refrigerator. Test only: held-out recording.

The hand holds the plate by its rim when the recording starts, sets it down on the refrigerator's floor under the grating at 5.5 s and
opens wide at 6.6 s. It is the refrigerator of bun_out_of_fridge, placed by clicks on its corners in the wrist video (to about 5 mm); the plate, as
wide as in the video, comes down where it was seen to lie, its rim over the front edge. The rim's slope is the one that carries the plate level.
"""
import numpy as np

from models.rim_hold import rim_hold

YAW, FLOOR = -.8, .0550                                 # FLOOR: the refrigerator's inner floor above the table
A, RIM, SLOPE, LOW, THICK = .078, .030, .36, .008, .0036
middle, held = rim_hold('berries_in_fridge', 5.45, A, RIM, SLOPE, LOW, grip=.017)
WELL = max(LOW-THICK*(1+SLOPE**2)**.5/2-.0014, .0016)+THICK      # the plate's inner floor, as rim_dish makes it


def at(x, y, z=0.):                                      # a place given in the refrigerator's frame
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [.052+c*x-s*y, .291+s*x+c*y, z]


scene = dict(
    title='Put the strawberry into the refrigerator', task='hifi3_put_the_strawberries_into_the_refrigerator', exposure=1.7, holding=THICK+.0014,
    objects=[
        dict(name='plate', model=('rim_dish', dict(a=A, b=A, rim=RIM, slope=SLOPE, t=THICK, low=LOW)), **held(), mass=.17, friction=.6),
        dict(name='strawberry', model=('strawberry', dict(width=.0315, length=.0367)), **held((.016, -.010, WELL+.0002), 200), mass=.022, friction=1.),
        dict(name='egg_plate', model=('rim_dish', dict(a=A, b=A, rim=RIM, slope=SLOPE, t=THICK, low=LOW)), at=at(.099, .138, FLOOR+.0002), mass=.17, friction=.6),
        dict(name='egg', model='hen_egg', at=at(.099, .138, FLOOR+WELL+.0004), yaw=80, mass=.060, friction=.6),
        dict(name='fridge', model=('bar_fridge', dict(angle=128., shelf=.213)), at=at(0, 0), yaw=YAW),
        dict(name='table', model=('grid_cloth_table', dict(width=.72, depth=.62, drop=.10, cloth='check')), at=at(-.10, .180), yaw=YAW),
        dict(name='railing', model='railing', at=[.30, 1.25, -.74], yaw=-8),
        dict(name='chair', model='chair', at=[-.85, .95, -.74], yaw=200),
        dict(name='room', model='white_hall', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.42, -.46, .60), target=(.04, .34, .20), fov=58), dict(eye=(-.16, -.20, .30), target=(.05, .40, .10), fov=58)],
)


def success(r):
    p, q, e, h = r.points('plate', 'fridge'), r.points('strawberry', 'plate'), r.points('egg', 'egg_plate'), r.points('egg_plate', 'fridge')
    middle = (q.max(0)+q.min(0))/2
    return dict(inside=np.abs(p[:, 0]).max() < .180 and p[:, 1].min() > -.030 and p[:, 1].max() < .262, stands=FLOOR-.004 < p[:, 2].min() < FLOOR+.250, plate_flat=r.tilt('plate') < 4,
                berry_on_plate=np.hypot(middle[0], middle[1]) < .060 and q[:, 2].min() > .002, still=r.speed('strawberry') < .02 and r.speed('plate') < .02,
                egg_stays=np.hypot(*((e.max(0)+e.min(0))/2)[:2]) < .06 and h[:, 2].min() > FLOOR-.003 and np.linalg.norm(r.track('egg_plate')[-1]-r.track('egg_plate')[0]) < .06 and r.tilt('egg_plate') < 30,
                put_down=r.falls('plate') < 1.3, released=np.linalg.norm(r.points('plate')-r.frame('hand')[1], axis=1).min() > .05)
