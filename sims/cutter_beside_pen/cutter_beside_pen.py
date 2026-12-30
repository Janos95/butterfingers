"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0184/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5418.040,5437.240 | 5418.040–5437.240 s | Licence: CC BY 4.0

Lay the yellow cutter straight beside the grey pen. Recording: hifi4_arrange_the_office_supplies_on_the_writing_desk_properly__0184_320, right hand, seconds 8.6 to 13.2, the second of three things it
lays straight.

The grey pen was laid down before (4 to 7 s). The jaws open to 46 mm, come down over the cutter, close on its long sides (13.3 mm) at 10.2 s, lift it 4 cm and lay it down 42 mm beside the pen at 11.9 s,
8 degrees off its direction. "Parallel" here: within 20 degrees, the middle lines less than 75 mm apart and not shifted along each other by more than 5 cm; half way it is not.
In the film the cutter first lies at 44 degrees and the closing jaws swing it round by 50 degrees; in the engine they jam on it. So it lies from the start as they had turned it at 10.0 s (80 degrees), and
the white pen, over which its nose lay, lies just clear of it.
TABLE_Z .682: pads on things of 10 mm in all three grips; ends of the pens, the cutter and the corners of book and magazine from five wrist frames through the camera laid on the closed finger tips, which
agree within 4 mm; desk outline from the head film. Guesses: the cutter's height (10.5 mm) and weights, the desk's right end, the shelf, the wearer's side of the room.
The Franka's path is its own: do not run tools.retarget on this sim.
"""
import numpy as np

from engine.materials import loose

YAW, MID = 12.8, (.09, .22)                               # the desk: its front edge runs so in the head video
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
GREY = ([.1155, .193], [.1765, .058])                     # tip and end of the grey pen, laid down before
WHITE = ([-.136, .069], [.004, .143])                     # button and tip of the white pen while the cutter lies already
CUTTER = ([-.0452, .1224], [-.0248, .2376])                # nose and black end of the cutter, as the closing jaws had turned it (before, it lay at 44 degrees, its nose over the white pen)
EARLY = ([-.152, .036], [-.014, .106])                    # and before: under the nose of the cutter in the video, here just clear of it
THICK, R_GREY, R_WHITE = .0105, .0044, .0054


def at(x, y, z=0.):
    return [MID[0]+c*x-s*y, MID[1]+s*x+c*y, z]


def lying(a, b):
    """Middle and yaw of a thing whose +x end lies at b."""
    a, b = np.array(a), np.array(b)
    return ((a+b)/2).tolist(), float(np.degrees(np.arctan2(*(b-a)[::-1])))


def pen(name, ends, r, **shape):
    m, yaw = lying(*ends)
    return dict(name=name, model=('cloth_pen', dict(r=r, **shape)), at=[*m, r+.0003], yaw=yaw, **loose('plastic', .011))


def grey(ends=(GREY[1], GREY[0])):
    return pen('grey_pen', ends, R_GREY)


def white(ends=WHITE):
    return pen('white_pen', ends, R_WHITE, rgb=(.86, .865, .87), spots=True, dark=False)


def cutter(ends=CUTTER):
    m, yaw = lying(*ends)
    return dict(name='cutter', model='small_cutter', at=[*m, .0003], yaw=yaw, **loose('plastic', .022))


def room():
    return [
        dict(name='desk', model='wave_desk', at=at(0, 0), yaw=YAW),
        dict(name='book', model=('old_book', dict(size=(.205, .285, .042), cover=(.47, .035, .035))), at=[.170, .473, .0003], yaw=35, **loose('paper', 1.4)),
        dict(name='magazine', model='magazine', at=[-.345, .364, .0003], yaw=11, **loose('paper', .30)),
        dict(name='bottle', model='label_bottle', at=at(-.60, .16, .0003), **loose('plastic', .30)),
        dict(name='chair', model=('shell_chair', dict(rgb=(.035, .04, .05))), at=at(-1.02, .10, -.74), yaw=YAW+90),
        dict(name='shelf', model=('open_shelf', dict(rows=4, cols=2)), at=at(1.60, .55, -.74), yaw=YAW-90),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.0, y0=-2.6, y1=.95, floor='planks', back='windows', left='white', right='white')), at=at(0, 0, -.74), yaw=YAW),
    ]


VIEWS = [dict(eye=at(-.42, -.80, .56), target=at(-.10, -.06, .0), fov=46), dict(eye=at(.60, -.62, .60), target=at(-.10, -.06, .0), fov=46)]
scene = dict(
    title='Lay the yellow cutter beside the grey pen, parallel to it', task='hifi4_arrange_the_office_supplies_on_the_writing_desk_properly__0184_320', exposure=.3,
    objects=[cutter(), grey(), white(EARLY), *room()],
    views=VIEWS,
)


def beside(r, name, other, angle=20, near=.075):
    """`name` lies along `other`, next to it: within `angle` degrees, the lines `near` apart at most, and not shifted along it by more than 5 cm."""
    (a, p), (b, q) = r.frame(name), r.frame(other)
    u, v, d = a[:, 0], b[:, 0], p-q
    v = v*np.sign(u@v)
    along = abs(d[:2]@v[:2])
    return dict(parallel=np.degrees(np.arccos(np.clip(u@v, -1, 1))) < angle, next_to_it=.012 < np.linalg.norm(d[:2]-(d[:2]@v[:2])*v[:2]) < near and along < .05)


def lies(r, name, flat=8):
    p = r.points(name, 'desk')
    return -.003 < p[:, 2].min() < .003 and p[:, 2].max() < .020 and abs(np.degrees(np.arcsin(r.frame(name)[0][2, 0]))) < flat


def still_there(r, name, most=.06):
    return np.linalg.norm(np.ptp(r.track(name), axis=0)) < most


def success(r):
    return dict(on_desk=lies(r, 'cutter'), **beside(r, 'cutter', 'grey_pen'), put_down=r.falls('cutter') < 1.3, still=r.speed('cutter') < .02, grey_stays=still_there(r, 'grey_pen'),
                released=r.distance('hand', 'cutter') > .05)
