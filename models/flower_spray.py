"""A small porcelain bud vase and a wired spray of five fabric flowers."""
from math import cos, sin, pi

from models import kit as K


@K.model
def bud_vase():
    glaze = K.material('milk_glaze', (.84, .86, .81), .23)
    return [K.revolve('porcelain', [
        (0, 0), (.032, 0), (.035, .003), (.042, .034), (.043, .054),
        (.040, .074), (.028, .100), (.024, .114), (.024, .128),
        (.025, .132), (.024, .134), (.020, .134), (.019, .132), (.019, .113),
        (.024, .098), (.035, .073), (.038, .054), (.037, .035),
        (.031, .009), (0, .009)], glaze, 32)]


@K.model
def flower_spray(pink=False):
    green = K.material('wrapped_wire', (.18, .34, .08), .72)
    leaf = K.material('foliage', (.24, .45, .12), .68)
    shades = [(.97, .39, .48), (.99, .64, .56)] if pink else [(.96, .98, .94), (.81, .88, .74)]
    silk = [K.material(f'silk{i}', c, .85) for i, c in enumerate(shades)]
    gold = K.material('pollen', (.94, .62, .12), .8)
    # Origin at the cut end. The two lower lengths can flex about perpendicular axes.
    parts = [K.revolve('wrap', [(0, .125), (.005, .125), (.007, .139),
                                (.007, .191), (.009, .199), (0, .200)], green, 16)]
    joints = {}
    for name, high, length, axis in [('bend', .125, .06, [1., 0., 0.]), ('tip', .065, .065, [0., 1., 0.])]:
        p = K.revolve(name, [(0, -length), (.0044, -length), (.005, .001-length),
                             (.005, 0), (0, 0)], green, 12)
        p.location.z = high
        parts.append(p)
        joints[name] = dict(joint='hinge', axis=axis, limits=[-.85, .85], q0=0.)
    joints['tip']['on'] = 'bend'

    for i in range(5):
        a = pi/4+i*pi/2
        d, h = (.046, .247) if i < 4 else (0., .274)
        x, y = d*cos(a), d*sin(a)
        parts.append(K.sweep(f'sprig{i}', [(0, 0, .194), (x, y, h-.008)], K.circle(.0026, 8), green))
        if i < 4:
            blade = K.revolve(f'leaf{i}', [(0, 0), (.008, .020), (.011, .037),
                                             (.007, .052), (0, .066)], leaf, 8)
            K.move(blade, (0, 0, .19), (0, 62, 0))
            parts.append(K.move(blade, rot=(0, 0, 90*i)))
        # Scalloped envelope of each corolla, with a second tier of shorter petals.
        for j in range(2):
            loops = []
            for r, z in [(.005, -.013), (.024, -.005), (.032, .011), (.020, .008), (.005, .004)]:
                ring = []
                for k in range(24):
                    t = pi*k/12+j*.13
                    radius = r*(.71 if j else 1)*(.81 if k%2 else 1)
                    ring.append((radius*cos(t), radius*sin(t), z+j*.010-.005*(k%2)))
                loops.append(ring)
            p = K.loft(f'bloom{i}_{j}', loops, silk[(i+j)%2])
            K.move(p, rot=(0, 24 if d else 0, 0))
            parts.append(K.move(p, (x, y, h), (0, 0, 45+90*i)))
        disk = K.revolve(f'eye{i}', [(0, .010), (.009, .014), (.008, .019), (0, .022)], gold, 12)
        K.move(disk, rot=(0, 24 if d else 0, 0))
        parts.append(K.move(disk, (x, y, h), (0, 0, 45+90*i)))
    return parts, joints
