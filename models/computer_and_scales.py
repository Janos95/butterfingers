"""Workbench, clamp lamp, power strip and linen trolley. Dimensions in mm."""
import numpy as np
from models import kit as K


def box(name, lo, hi, color, radius=0):
    return K.box(name, np.array(lo)*.001, np.array(hi)*.001, color, radius*.001, 2)


def lamp():
    light = K.material('arcade_light', (1., .985, .96), .5, emit=12.)
    return box('light', (-440, -620, 1280), (360, 80, 1290), light)


def palette():
    return [K.material('arcade_'+name, rgb, .42, metal) for name, rgb, metal in [
        ('black', (.028, .032, .038), 0), ('steel', (.52, .54, .56), .55),
        ('board', (.02, .11, .16), 0), ('gold', (.88, .56, .13), .4),
        ('white', (.8, .8, .78), 0), ('red', (.67, .045, .026), 0)]]


def disc(name, r, z, h, mat, x=0, y=0, bevel=0):
    part = K.extrude(name, K.circle(.001*r, 48), .001*z, .001*(z+h), mat, bevel*.001, 2)
    return K.move(part, (.001*x, .001*y, 0))


@K.model
def ivory_workbench():
    white = palette()[4]
    return [lamp(), box('top', (-560, -440, -30), (560, 440, 0), white),
            box('wall', (-600, 440, -600), (600, 470, 900), white)]


# Looking into the cabinet. Offset coil pair breaks half-turn symmetry.
PINS = [(x, z) for x in (-6, 6) for z in (-11, -4, 3, 9)]


def edison_shell(name, socket, mat):
    """E27 rounded helical surface (TIS 4 fig A.3), generated from one single arc spec."""
    from math import pi, sqrt
    from models.threads import arc_ridge
    pitch = .003629
    r_wall = .01335 if socket else .012055
    out = -.001095 if socket else .001095
    slope = .001155 / sqrt(.00205**2 - .001155**2)
    ridge_ob = arc_ridge(
        f'{name}_thread', r_wall, out, .001025, pitch, .02 / pitch,
        pi if socket else 0., 0., mat, fade=.00175, slope=slope, down=True, face=.02, foot=.0005,
    )
    if socket:
        wall = K.revolve(name, [(r_wall, 0), (.017, 0), (.017, .02), (r_wall, .02)], mat, 72)
    else:
        wall = K.revolve(name, [(0, 0), (r_wall, 0), (r_wall, .02), (0, .02)], mat, 72)
    return [wall, ridge_ob]


@K.model
def screw_lamp():
    black, steel, board, gold, white, red = palette()
    cap = edison_shell('cap', False, steel)
    return [*cap, disc('button', 4, -5, 2, gold),
            K.revolve('insulator', [(0, -.003), (.005, -.003), (.012, 0), (0, 0)], black, 32),
            K.revolve('sink', [(0, .02), (.014, .02), (.024, .041), (.024, .05), (0, .05)], steel, 40),
            K.revolve('globe', [(0, .05), (.024, .05), (.024, .085), (.022, .09),
                                 (.017, .093), (0, .094)], white, 40)]


@K.model
def clamped_socket():
    black, steel, board, gold, white, red = palette()
    from models.closures import socket_contact
    pads, joint = socket_contact()
    switch = box('switch', (-20, -20, 0), (20, 20, 19), white, 2)
    K.cut(switch, disc('spring_well', 5.25, 16, 5, steel))
    return [*[K.move(o, (0, 0, .024)) for o in edison_shell('socket', True, gold)],
            switch,
            box('button', (-9, -23, 4), (9, -20, 16), red),
            K.revolve('collar', [(.017, .019), (.02, .019), (.02, .044), (.017, .044)], white, 40),
            box('bar', (20, -3, 8), (161, 3, 16), steel),
            box('clamp', (-32, -6, 0), (-20, 6, 24), black),
            box('jaw', (-51, -49, 0), (-32, 6, 24), black, 3),
            box('frame', (-51, -62, 0), (154, -49, 24), black, 4)]+pads, joint


@K.model
def linen_trolley():
    black, steel, blue, gold, white, red = palette()
    brown = K.material('bag', (.125, .054, .025))
    # The target pouch is pinned along the perimeter of the bottom gusset.
    parts = [box('panel', (-186, 0, 0), (186, 17, 606), brown),
             box('stitched_base', (-128, -19, 329.4), (-6, 0, 331.1), brown),
             box('rail', (-193, -22, 595), (202, 8, 620), steel, 8),
             box('post', (186, -14, 0), (208, 18, 619), steel, 4),
             box('bin', (208, 0, 0), (457, 173, 600), black)]
    for x in (-62, 62):
        parts += [box('clip', (x-13, -10, 516), (x+13, 0, 579), steel, 4),
                  box('loop', (x-20, -14, 547), (x+20, -10, 596), brown)]
    for z in (80, 206, 332):
        for x in (-67, 67):
            if x < 0 and z == 332:
                continue
            parts += [box('pouch', (x-61, -43, z), (x+61, -41, z+111), brown),
                      box('seam', (x-61, -41, z), (x-59, 0, z+111), brown),
                      box('seam', (x+59, -41, z), (x+61, 0, z+111), brown),
                      box('item', (x-26, -35, z), (x+26, -5, z+(117 if z == 206 and x < 0 else 133)), white if z != 80 else black)]
    return parts


@K.model
def blue_linen_packet():
    return [box('packet', (-46, -3, -31), (46, 3, 31), K.material('navy', (.018, .037, .36)), 1.4),
            box('label', (-31, -3.12, -21), (-5, -3, -14), palette()[4])]
