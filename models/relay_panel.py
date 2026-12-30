"""Relay panel. Dimensions here in mm."""
import numpy as np
from models import kit as K
from models.kit import model


def box(name, lo, hi, color, radius=0):
    return K.box(name, np.array(lo)*.001, np.array(hi)*.001, color, radius*.001, 2)


def lamp():
    light = K.material('relay_light', (1., .985, .96), .5, emit=12.)
    return box('light', (-440, -620, 1280), (360, 80, 1290), light)


def palette():
    return [K.material('relay_'+name, rgb, .42, metal) for name, rgb, metal in [
        ('black', (.028, .032, .038), 0), ('steel', (.52, .54, .56), .55),
        ('board', (.02, .11, .16), 0), ('gold', (.88, .56, .13), .4),
        ('white', (.8, .8, .78), 0), ('red', (.67, .045, .026), 0)]]


@model
def relay_bench():
    black, steel, board, gold, white, red = palette()
    return [lamp(), box('table', (-620, -440, -32), (620, 440, 0), black, 3),
            box('wall', (-1500, 460, -800), (1500, 480, 1500), white)]

def disc(name, r, z, h, mat, x=0, y=0, bevel=0):
    part = K.extrude(name, K.circle(.001*r, 48), .001*z, .001*(z+h), mat, bevel*.001, 2)
    return K.move(part, (.001*x, .001*y, 0))

# Looking into the cabinet. Offset coil pair breaks half-turn symmetry.
PINS = [(x, z) for x in (-6, 6) for z in (-11, -4, 3, 9)]


@model
def socket_relay():
    black, steel, board, gold, white, red = palette()
    return [box('relay', (-10, -32, -15), (10, 0, 15), K.material('amber', (.57, .28, .06)), .7),
            box('index', (-7, -32.3, 8), (7, -32, 12), white)] + [
        K.loft("blade", [[(.001*(x+sx), .001*y, .001*(z+sz)) for sx, sz in [(-w,-h),(-w,h),(w,h),(w,-h)]] for y,w,h in [(0,1,.25),(6.4,1,.25),(7,.83,.07)]], steel) for x, z in PINS]


@model
def relay_panel():
    black, steel, board, gold, white, red = palette()
    socket = box('socket', (-13, 0, -22), (13, 15, 22), black, .6)
    for x, z in PINS:
        K.cut(socket, box('slot', (x-1.2, -1, z-.45), (x+1.2, 9, z+.45), steel))
        K.cut(socket, box("cavity", (x-1.25, .9, z-1.35), (x+1.25, 8.6, z+1.35), steel))
    worklight = box('worklight', (-200, -690, 850), (200, -515, 860),
                    K.material('worklight', (1., .98, .97), .5, emit=24.))
    parts = [socket, worklight, box('index', (-7, -.3, 17), (7, 0, 20), white),
             box('rail', (-93, 15, -24), (110, 25, 24), steel),
             box('plate', (-150, 25, -110), (180, 29, 250), black),
             box('base', (-150, -135, -115), (180, 29, -110), black),
             box('left', (-150, -135, -110), (-144, 25, 245), black),
             box('right', (174, -135, -110), (180, 25, 245), black),
             box('breaker', (-96, -36, -31), (-20, 15, 43), steel),
             box('contactor', (55, -53, -51), (135, 15, 28), white),
             box('terminal', (-120, -50, 95), (142, 25, 198), steel)]
    for x in (-10.75, 10.75):
        parts.append(box('guide', (x-.5, -5, -15), (x+.5, 0, 15), black))
    for i, x in enumerate(range(-105, 136, 20)):
        parts.append(K.move(disc('lug', 6, 0, 5, gold), (.001*x, -.05, .112), (90, 0, 0)))
        arc = [(x, -38, 95), (x, -45, 71), (x+12, -32, 56),
               (x+18, -7, 52), (x+18, 25, 52)]
        parts.append(K.sweep('loom', np.array(arc)*.001, K.circle(.005, 10),
                             red if i % 5 == 1 else black, up=(1, 0, 0)))
    for i in range(4):
        arc = [(65+i*12, -24, 28), (57+i*11, -28, 39),
               (32+i*5, -19, 36), (25+i*4, 24, -8)]
        parts.append(K.sweep('wire', np.array(arc)*.001, K.circle(.002, 8),
                             (red, gold, board, black)[i], up=(0, 0, 1)))
    return parts


