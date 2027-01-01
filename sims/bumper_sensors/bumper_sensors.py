"""Source: https://zenodo.org/records/16781562/files/bumper_assembly.mp4#t=46,85 | 46–85 s | Licence: CC BY 4.0

Seat eight proximity sensors in the Mercator bumper. M. Kegeleirs et al.
Estimated from the cutting mat grid: 32 mm cases, 21 mm between bores, 150 mm
between outer stations. Underside, tube depth and clearance, mass and cable
properties estimated. Use a straight 330 g bumper on the cutting mat. Represent
the white flex circuits as flexible round leads in three runs, omitting loose tails.
"""
import numpy as np
from tools.run import path


X = np.array([-.345, -.195, -.047, -.024, .024, .047, .195, .345])
START = np.array([[-352, 72], [-220, 72], [-94, 72], [-58, 58],
                  [58, 58], [94, 72], [220, 72], [352, 72]])*.001
NAMES = [f'sensor{i+1}' for i in range(8)]


def wire(i, bow):
    a, b = START[i, 0]+.007, START[i+1, 0]-.007
    t = np.arange(1, 20)/20
    arc = np.sin(t*np.pi)**2
    points = np.c_[a+(b-a)*t, START[i, 1]+bow*arc, .014-.012*arc]
    return dict(name=f'lead{i}', radius=.00145, density=.004, EI=8e-7, friction=.42, step=.008,
                rgb=(.94, .93, .89), start=dict(to=NAMES[i], at=[.007, 0, .014], dir=[1, 0, 0]),
                end=dict(to=NAMES[i+1], at=[-.007, 0, .014], dir=[-1, 0, 0]), points=points.tolist())


scene = dict(
    title='Fit all eight wired sensors into the white bumper. Keep their left-to-right order, seat both tubes of each sensor in the matching holes and let go.',
    task='bumper_sensors', hands=2,
    exposure=1.,
    objects=[dict(name=name, model='proximity_module', at=[*p, 0], mass=.008, friction=.47)
             for name, p in zip(NAMES, START)] + [
        dict(name='bumper', model='sensor_bumper', at=[0, 0, 0], mass=.33, friction=.56),
        dict(name='mat', model='blue_cutting_mat', at=[0, 0, 0]),
        dict(name='table', model='table', at=[0, 0, -.003]),
        dict(name='room', model='room', at=[0, 0, -.003])],
    cables=[wire(i, .047 if i != 3 else .012) for i in (0, 1, 3, 5, 6)],
    views=[dict(eye=(.01, -.32, .67), target=(0, .05, 0), fov=62),
           dict(eye=(-.38, .35, .42), target=(0, .045, 0), fov=70)],
)


def success(r):
    result = {}
    for name, x in zip(NAMES, X):
        rot, pos = r.frame(name)
        tips = pos + np.outer([-.0105, .0105], rot[:, 1])
        error = np.linalg.norm(tips[:, :2]-[[x, -.0105], [x, .0105]], axis=1)
        local = r.local(tips, 'bumper')
        seating = np.linalg.norm(local[:, :2]-[[x, -.0105], [x, .0105]], axis=1)
        result[name] = bool(seating.max() < .0013 and np.all(abs(local[:, 2]-.002) < .0008)
                            and error.max() < .0013 and np.all(abs(tips[:, 2]-.002) < .0008)
                            and rot[2, 2] > .99 and r.speed(name) < .01)
    return dict(**result, released=r.released('bumper', *NAMES))


def demo():
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    def side(sign, order):
        keys = []

        def go(dt, x, y, z, gap=.042):
            keys.append(((keys[-1][0] if keys else 0)+dt, (x, y, z), rotation, gap))

        go(0, sign*.345, .07, .12)
        for i in order:
            # Take turns at the crowded centre. The idle hand waits clear of the wires.
            if i is None:
                go(.85, sign*.230, .088, .115)
                go(2.66, sign*.230, .088, .115)
                continue
            x, y = START[i]
            target = X[i]
            go(.6, x, y, .048)
            go(.34, x, y, .0138)
            go(.16, x, y, .0138)
            go(.25, x, y, .0138, .031)
            go(.16, x, y, .0138, .031)
            go(.32, x, y, .046, .031)
            go(.46, target, 0, .046, .031)
            go(.36, target, 0, .0161, .031)
            go(.14, target, 0, .0161, .031)
            go(.25, target, 0, .0161, .0335)
            go(.14, target, 0, .0161, .0335)
            go(.33, target, 0, .048, .0335)
        go(.75, sign*.185, .07, .12)
        return path(keys)

    return np.concatenate([side(1, (7, 6, 5, 4, None, None)),
                           side(-1, (0, 1, None, None, 3, 2))], axis=1)
