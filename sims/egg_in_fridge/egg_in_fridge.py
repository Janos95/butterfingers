"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0277/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=19576.360,19585.280 | 19576.360–19585.280 s | Licence: CC BY 4.0

Put the plate with the egg into the refrigerator. Recording: hifi3_put_the_eggs_into_the_refrigerator. The floor is at z = -0.74, the shelf at 0.

The hand holds the plate by its rim when the recording starts, sets it down on the glass shelf at 4.6 s with its front reaching over the
shelf's edge, and opens wide at 5.5 s. Refrigerator, shelves and the plate's last place were fitted to clicks in the wrist video along the
recorded hand path, to about 5 mm. The rim's slope is the one that carries the plate level; the shelf's height above the floor is a guess.
"""
import numpy as np

from models.rim_hold import rim_hold

YAW, FLOOR, SHELF = -6.2, -.74, .74                      # SHELF: upper side of the shelf above the floor
A, RIM, SLOPE, LOW, THICK = .078, .030, .35, .008, .0036
middle, held = rim_hold('egg_in_fridge', 4.45, A, RIM, SLOPE, LOW, grip=.016)
WELL = max(LOW-THICK*(1+SLOPE**2)**.5/2-.0014, .0016)+THICK      # the plate's inner floor, as rim_dish makes it


def at(x, y, z=FLOOR):                                   # a place given in the refrigerator's frame
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    x, y = x+.2005, y-.156                               # the fit's origin is the shelf's left front corner
    return [-.0376+c*x-s*y, .4113+s*x+c*y, z]


scene = dict(
    title='Put the plate with the egg into the refrigerator', task='hifi3_put_the_eggs_into_the_refrigerator', exposure=.8, holding=THICK+.0014,
    objects=[
        dict(name='plate', model=('rim_dish', dict(a=A, b=A, rim=RIM, slope=SLOPE, t=THICK, low=LOW)), **held(), mass=.17, friction=.6),
        dict(name='egg', model='hen_egg', **held((-.004, .002, WELL+.0002), 35), mass=.060, friction=.6),
        dict(name='fridge', model='white_fridge', at=at(0, 0), yaw=YAW),
        dict(name='cola', model='cola_bottle', at=at(-.135, .225, FLOOR+.4503)),
        dict(name='juice', model='bottle', at=at(.120, .225, FLOOR+.4503)),
        dict(name='bun', model='steamed_bun', at=at(-.06, .30, FLOOR+.9453)),
        dict(name='chair', model='chair', at=at(-1.15, .10), yaw=30),
        dict(name='room', model=('brick_corner', dict(x0=-2.2, y1=.66, x1=2.2)), at=at(0, 0, 0), yaw=YAW),
    ],
    views=[dict(eye=(-.46, -.42, .62), target=(.08, .42, .06), fov=58), dict(eye=(-.08, -.10, .34), target=(.08, .46, .04), fov=58)],
)


def success(r):
    p, e = r.points('plate', 'fridge'), r.points('egg', 'plate')
    return dict(inside=np.abs(p[:, 0]).max() < .1945 and p[:, 1].min() > .09 and p[:, 1].max() < .49, on_shelf=abs(p[:, 2].min()-SHELF) < .004, plate_flat=r.tilt('plate') < 4,
                egg_on_plate=np.hypot(*e[:, :2].mean(0)) < .050 and e[:, 2].min() > .002, still=r.speed('egg') < .02 and r.speed('plate') < .02, released=r.distance('hand', 'plate') > .12)
