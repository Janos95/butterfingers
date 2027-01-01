"""Tablet cradle, swivel nut and the end of a parallel-link floor stand."""
from math import cos, pi, sin

from models import kit as K


def plastic():
    return K.material('graphite', (.145, .15, .17), .38)


@K.model
def tablet_boom():
    m = K.material('nickel', (.79, .76, .68), .24, .78)
    d = plastic()
    # The ball centre is 136 mm above the table.
    shape = [(.011*cos(i*pi/24), .136+.011*sin(i*pi/24)) for i in range(-9, 12)]
    parts = [K.revolve('swivel', [(0, .077), (.0042, .077), *shape, (0, .147)], m, 40),
             K.box('knuckle', (-.022, -.022, .062), (.022, .023, .089), d, .003),
             K.box('foot', (-.067, .190, 0), (.067, .297, .009), d, .004),
             K.box('upright', (-.012, .233, .008), (.012, .257, .091), d, .002)]
    for i, x in enumerate((-.016, .016)):
        parts.append(K.box(f'link{i}', (x-.005, .003, .065), (x+.005, .255, .082), d, .0015))
    for i, y in enumerate((0, .245)):
        pin = K.revolve(f'pin{i}', [(0, -.024), (.006, -.024), (.006, .024), (0, .024)], m, 20)
        parts.append(K.move(pin, (0, y, .074), (0, 90, 0)))
    return parts


@K.model
def swivel_nut():
    d = plastic()
    ring = K.revolve('collar', [(.0125, 0), (.018, 0), (.020, .002), (.020, .016),
                                (.019, .017), (.016, .017), (.0154, .016), (.0154, .003),
                                (.0125, .003)], d, 48)
    loops = []
    for i in range(193):
        a, z = 2*pi*i/48, .005+.0025*i/48
        loops.append([(r*cos(a), r*sin(a), z+h) for r, h in
                      [(.0156, -.0009), (.0144, -.00023), (.0144, .00023), (.0156, .0009)]])
    return [ring, K.loft('helix', loops, d)]


@K.model
def tablet_cradle():
    d = plastic()
    rubber = K.material('red lining', (.78, .085, .09))
    parts = [K.box('back', (-.032, -.068, .015), (.032, .068, .029), d, .002),
             K.revolve('cup', [(0, .0111), (.0044, .0103), (.008, .0079), (.01025, .0045),
                               (.01095, .002), (.015, .002), (.018, .014), (.021, .016), (0, .016)], d, 40)]
    for i in range(2):
        rim = K.box(f'end{i}', (-.032, .064, .015), (.032, .070, .051), d, .002)
        K.cut(rim, K.box('slot', (-.021, .060, .031), (.021, .075, .043), d, .002))
        parts.extend(K.move(p, rot=(0, 0, i*180)) for p in [
            rim, K.box(f'hook{i}', (-.032, .056, .047), (.032, .069, .052), d, .0015),
            K.box(f'pad{i}', (-.030, .056, .045), (.030, .064, .047), rubber, .0007)])
    # Four sectors of the split socket flex outwards independently. Each
    # carries its portion of the same helical ridge (2.5 mm pitch).
    joints = {}
    for i in range(4):
        name = f'petal{i}'
        loops = []
        for j in range(13):
            a = i*pi/2 + (j-6)*pi/26
            profile = [(.0119, -.008), (.0139, -.008)]
            for k in range(3):
                z = -.0064+.0025*(k+a/(2*pi))
                profile.extend([(.0139, z-.0008), (.015, z-.0002), (.015, z+.0002), (.0139, z+.0008)])
            profile.extend([(.0139, .002), (.01115, .002), (.01115, -.001), (.0101, -.0047)])
            loops.append([(r*cos(a), r*sin(a), z) for r, z in profile])
        parts.append(K.loft(name, loops, d))
        joints[name] = dict(joint='slide', axis=[cos(i*pi/2), sin(i*pi/2), 0.], limits=[0., .002], q0=0.)
    return parts, joints
