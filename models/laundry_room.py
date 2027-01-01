"""Laundry of the IRIS lab: three white front loaders in a row (Speed Queen, "WASH 7, 8, 9"), what stands on them, and the room.
Measured in DROID IRIS+938130c4+2023-07-17-11h-28m-07s with both room cameras (drawer: rays within 3 mm; door outline: 1 to 3 px, shut and open); the twelve corners of the panel's prints
by one fit over that recording and 11h-52m-58s (five pictures, 1 to 2 px)."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K
from models.room import lamps


def _turned(name, profile, mat, at, n=64):
    return K.move(K.revolve(name, profile, mat, n), at, (90, 0, 0))

W, D, SEAM, TOP, GROOVE, LEAN = .336, .535, .3125, .360, .100, .0345       # half width, depth; heights over the arm's base; how far the panel leans back
HINGE = (.324, -.0349)                                   # of the door, from the middle of the front
Z0 = -.19                                                # middle of the door


def _font(n):
    return ImageFont.load_default(n)


def _front(path, number, word):
    """Print of the leaning panel, 672 x 215 mm at 3 px/mm: number sign, display, pictograms."""
    k = 3
    im = Image.new('RGB', (672*k, 215*k), (226, 228, 230))
    d = ImageDraw.Draw(im)

    def R(x0, y0, x1, y1, fill=None, line=None, r=0, w=2):
        d.rounded_rectangle([x0*k, y0*k, x1*k, y1*k], r*k, fill=fill, outline=line, width=w)
    ink, black = (205, 208, 212), (14, 14, 17)
    R(23, 9, 128, 207, black, r=6)
    R(31, 52, 121, 164, (120, 122, 126))
    R(35, 56, 117, 160, (238, 238, 236))
    R(41, 62, 111, 154, line=(214, 120, 90), w=3)
    d.text((76*k, 75*k), 'WASH', fill=(205, 62, 30), font=_font(19*k), anchor='mm')
    d.text((76*k, 113*k), str(number), fill=(12, 12, 12), font=_font(52*k), anchor='mm')
    for y in (143, 147):
        d.line([(52*k, y*k), (106*k, (y-2)*k)], fill=(90, 90, 92), width=2)
    R(160, 27, 507, 181, (206, 209, 212), (150, 152, 156), r=3, w=3)
    R(167, 35, 499, 173, black, r=2)
    R(170, 38, 296, 170, line=(150, 154, 158), r=4)
    d.text((216*k, 58*k), word, fill=(60, 215, 110), font=_font(20*k), anchor='mm')
    for i in range(3):
        for j in range(3):
            R(194+26*i, 99+18*j, 213+26*i, 112+18*j, (214, 216, 218), r=2)
    R(270, 137, 288, 148, (40, 140, 100), r=2)
    d.ellipse([304*k, 41*k, 324*k, 61*k], fill=(168, 170, 172), outline=(90, 92, 94), width=3)
    d.text((430*k, 148*k), 'Speed Queen', fill=(214, 84, 40), font=_font(17*k), anchor='mm')
    d.text((430*k, 162*k), 'Commercial Washer', fill=(150, 80, 50), font=_font(9*k), anchor='mm')
    R(537, 7, 640, 205, black, r=6)
    for i in range(5):
        y = 11+38.5*i
        R(540, y, 637, y+35, line=(150, 154, 158), r=5)
        for j, x in enumerate((554, 583, 612)):
            if i in (2, 4):
                for a in range(2 if j else 3):
                    for b in range(3):
                        R(x-6+7*b, y+7+8*a, x-1+7*b, y+13+8*a, ink)
            elif j != 1:
                d.ellipse([(x-8)*k, (y+9)*k, (x+8)*k, (y+25)*k], outline=ink, width=4)
            else:
                d.line([(x*k-20, (y+17)*k), (x*k+20, (y+17)*k)], fill=ink, width=4)
    im.save(path, quality=94)
    return path


def _lid(path, text):
    """Front edge of the lid, 672 x 47 mm."""
    k = 3
    im = Image.new('RGB', (672*k, 47*k), (232, 233, 235))
    d = ImageDraw.Draw(im)
    d.text((75*k, 23*k), 'WASH', fill=(205, 62, 30), font=_font(26*k), anchor='mm')
    d.text((190*k, 20*k), text, fill=(20, 20, 22), font=_font(19*k), anchor='mm')
    d.line([(150*k, 34*k), (250*k, 34*k)], fill=(120, 120, 124), width=3)
    im.save(path, quality=94)
    return path


def _pear(grow=0.):
    """Outline of the door as (distance from the hinge, height): the measured upper half, a wide round part and straight flanks to the short hinge edge; mirrored below."""
    L, cz, R, h = .3257, -.2259, .2594+grow, .120+grow
    d, corner = np.hypot(L, h+Z0-cz), (-grow, Z0+h)
    top = np.array([corner[0]-L, corner[1]-cz])
    a1 = np.arctan2(top[1], top[0])-np.arccos(R/np.hypot(*top))
    a0 = np.arcsin((Z0-cz)/R)
    up = [(L+R*np.cos(a), cz+R*np.sin(a)) for a in np.linspace(a0, a1, 44)]+[corner]
    return up+[(r, 2*Z0-z) for r, z in up[::-1][:-1]]


def _sheet(name, outline, y0, y1, mat, x=0., **kw):
    return K.extrude(name, [(x-r, z) for r, z in outline], y0, y1, mat, axes='xzy', **kw)


def _swing(parts, angle, at):
    c, s = cos(radians(angle)), sin(radians(angle))
    for p in parts:
        p.data.transform(__import__('mathutils').Matrix(((c, -s, 0, at[0]), (s, c, 0, at[1]), (0, 0, 1, 0), (0, 0, 0, 1))))
    return parts


@K.model
def white_washer(number=8, code='ICL 436', word='door', door=None, tray=None, ground=-.838):
    """White front loader, 672 x 535 mm. Origin in the middle of its front, facing -y, at the height of the arm's base. The door (hinge on the right, free edge left, 58 cm from the hinge,
    26 mm thick at the rim, 13 to 25 mm before the front) and the soap tray above the hinge (pulls out 143 mm). door, tray: degrees and metres where they stand for good; None: joints."""
    white, inner = K.material('wash_enamel', (.88, .89, .90), .25), K.material('wash_grey', (.60, .62, .64), .4)
    rubber, steel = K.material('wash_rubber', (.025, .025, .028), .6), K.material('wash_drum', (.10, .105, .11), .35, .5)
    side = [(0, ground+.14), (D, ground+.14), (D, SEAM-.0005), (LEAN, SEAM-.0005), (.0015, GROOVE+.004), (.007, GROOVE), (0, GROOVE-.005)]
    body = K.extrude('body', side, -W, W, white, axes='yzx')
    K.cut(body, _sheet('ring', _pear(.014), -.01, .016, inner, HINGE[0]))
    K.cut(body, _turned('mouth',
                        [(0, .02), (.198, .02), (.198, -.018), (.176, -.045), (.176, -.070), (.235, -.095), (.235, -.400), (0, -.400)],
                        steel, (HINGE[0]-.3215, 0, Z0), 96))
    K.paint(body, rubber, lambda c, n: 0 < c.y < .072 and np.hypot(c.x-HINGE[0]+.3215, c.z-Z0) < .2 and abs(n.y) < .99 and np.hypot(n.x, n.z) > .1)
    K.cut(body, K.box('slot', (.193, -.01, .003), (.318, .30, .0785), inner))
    parts = [body]
    ny, nz = .212, LEAN-.0015                             # the panel's plane
    tilt = -np.degrees(np.arctan2(nz, ny))
    p = K.box('panel', (-W+.0005, -.0018, 0), (W-.0005, .0004, .2045), white)
    K.paint(p, K.material(f'wash_print_{number}', rough=.12, image=_front(K.TEX/f'birch_wash_{number}.jpg', number, word)), lambda c, n: n.y < -.9)
    K.fit_uv(p, (-W, 0), (W, .2045), (0, 2))
    parts.append(K.move(p, (0, .0015-.0006, GROOVE+.0055), (tilt, 0, 0)))
    lid = K.box('lid', (-W-.001, LEAN-.0005, SEAM), (W+.001, D, TOP), white, .011, 4)
    K.paint(lid, K.material(f'wash_lid_{number}', rough=.25, image=_lid(K.TEX/f'birch_lid_{number}.jpg', code)), lambda c, n: n.y < -.99)
    K.fit_uv(lid, (-W, SEAM), (W, TOP), (0, 2))
    parts.append(lid)
    parts.append(K.box('plinth', (-W+.004, .03, ground), (W-.004, D, ground+.1395), K.material('wash_plinth', (.42, .42, .43), .5)))
    parts.append(K.box('star', (-.305, -.0014, .036), (-.267, .0001, .074), K.material('wash_star', (.05, .05, .055), .4)))
    parts.append(K.box('notice', (-.311, -.0014, -.0425), (-.229, .0001, -.0325), K.material('wash_notice', (.12, .14, .45), .5)))
    parts.append(K.box('notice_text', (-.311, -.0014, -.058), (-.229, .0001, -.0427), K.material('wash_paper', (.80, .81, .83), .5)))
    # Door in the frame of its hinge: pillowed ring, opening with a chrome ring, glass bowl behind it. Free edge towards -x.
    glass, chrome = K.material('wash_glass', (.035, .038, .042), .04), K.material('wash_chrome', (.62, .64, .66), .18, .8)
    leaf = _sheet('door', _pear(), -.004, .022, white, r=.0075, segments=4)
    c = (-.3215, 0, Z0)
    K.cut(leaf, _turned('hole', [(0, .05), (.184, .05), (.184, .004), (.176, -.012), (.176, -.05), (0, -.05)], white, c, 128))
    K.cut(leaf, K.box('grip', (-.553, -.03, Z0-.055), (-.45, .006, Z0+.055), white, .006, 3))
    bowl = _turned('bowl', [(0, -.088), (.090, -.085), (.130, -.068), (.150, -.040), (.158, -.020), (.1765, -.0195),
                            (.1765, -.009), (.160, -.0085), (.150, -.012), (0, -.016)], glass, c, 96)
    K.paint(bowl, chrome, lambda f, n: np.hypot(f.x-c[0], f.z-c[2]) > .159)
    K.paint(bowl, K.material('wash_bowl', (.55, .57, .575), .08), lambda f, n: f.y > .0205)
    leaf = K.join(leaf, bowl)
    leaf.name = 'door'
    K.join(leaf, K.box('knuckle', (-.004, -.003, Z0-.118), (.004, .012, Z0+.118), K.material('wash_hinge', (.25, .25, .26), .4, .6)))
    # Soap tray, drawn shut: face plate with a scooped pull, box with a wall down its middle.
    plastic, soap = K.material('wash_tray', (.84, .85, .82), .4), K.material('wash_blue', (.45, .66, .85), .4)
    box = K.box('tray', (.198, -.0010, .0060), (.313, .165, .0740), plastic, .002, 2)
    for i, (a, b, u, v) in enumerate(((.2005, .2535, .020, .078), (.2565, .3105, .020, .078), (.2005, .2535, .081, .1625), (.2565, .3105, .081, .1625))):
        K.cut(box, K.box(f'well_{i}', (a, u, .0085), (b, v, .10), soap if i == 2 else plastic))
    plate = K.box('plate', (.1905, -.0115, -.0010), (.3215, -.0006, .0820), white, .0035, 3)
    K.join(box, plate)
    K.cut(box, K.move(K.extrude('pull', [(-.020, .012), (.0085, .046), (.0085, .062), (-.020, .062)], .207, .305, white, .003, 2, axes='yzx'), (0, 0, 0)))
    box.name = 'tray'
    if tray is not None:
        K.move(box, (0, -tray, 0))
    if door is not None:
        _swing([leaf], door, HINGE)
    joints = {} if door is not None else {'door': K.hinged(leaf, (*HINGE, 0), (0., 2.9))}
    if tray is None:
        joints['tray'] = dict(joint='slide', axis=[0., -1., 0.], limits=[0., .150], q0=0.)
    return (parts+[leaf, box], joints) if joints else parts+[leaf, box]


def _mats():
    return [K.material(*a) for a in (('jug', (.80, .81, .80), .4), ('jug_cap', (.93, .94, .94), .4),
            ('jug_label', (.88, .60, .52), .5), ('wash_bag', (.90, .50, .46), .6),
                                     ('towel_navy', (.035, .04, .11), .95), ('towel_cream', (.80, .80, .68), .95), ('flask_yellow', (.93, .79, .45), .4))]


def _jug(at, turn, jug, cap, label):
    body = K.loft('jug', [[(x, y, z) for x, y in K.oval(0, 0, a, b, b, 3, 40)] for z, a, b in ((0, .098, .042),
            (.008, .104, .047), (.17, .104, .047), (.225, .085, .042), (.250, .040, .030), (.262, .024, .024))], jug)
    K.cut(body, K.box('hand', (.050, -.1, .120), (.072, .1, .200), jug, .006, 2))
    parts = [K.box('jug_label', (-.085, -.0490, .02), (.035, -.0466, .15), label),
             K.move(K.revolve('jug_cap', [(0, 0), (.026, 0), (.026, .038), (0, .038)], cap, 32), (0, 0, .2625)), body]
    return [K.move(K.move(p, rot=(0, 0, turn)), (*at, .0004)) for p in parts]


def _flask(at, yellow):
    return K.move(K.revolve('flask', [(0, 0), (.040, 0), (.043, .004), (.043, .20), (.030, .225), (.026, .232), (.026, .262), (0, .262)], yellow, 40),
                  (*at, .0004))


def _lump(name, at, size, mat, wob=.12, n=40, slim=.45):
    loops = []
    for t in np.linspace(0, 1, 9):
        w = 1-slim*t**3
        loops.append([(at[0]+size[0]*w*x*(1+wob*sin(5*a+7*t)*sin(3*t+1)), at[1]+size[1]*w*y*(1+wob*sin(5*a+7*t)*sin(3*t+1)),
                       .0004+size[2]*t) for a, (x, y) in ((2*pi*k/n, q) for k, q in enumerate(K.oval(0, 0, 1, 1, 1, 3, n)))])
    return K.loft(name, loops, mat)


@K.model
def laundry_wash_things():
    """What stands on the washers, one piece: big jug of detergent, bag, blue towel, yellow flask. In the arm's frame, z = 0 is the washers' top. The bag and towel are lumps."""
    jug, cap, label, bag, navy, cream, yellow = _mats()
    return _jug((.703, .271), np.degrees(np.arctan2(.3357-.2066, .7848-.6208))+180, jug, cap, label)+[
        _lump('bag', (.80, .085), (.085, .125, .30), bag, .09), _lump('towel', (.90, -.115), (.10, .070, .13), navy), _lump('towel_end', (.755, -.105), (.042, .050, .07), cream), _flask((.985, -.232), yellow)]


@K.model
def brown_laundry(ground=-.838, h=1.75):
    """Beige room with a brown floor and dark base boards; the washers stand along the back wall (+x)."""
    wall, floor = K.material('laundry_wall', (.56, .54, .48), .8), K.material('laundry_floor', (.33, .25, .20), .45)
    base = K.material('laundry_base', (.17, .14, .11), .6)
    white, sheet = K.material('laundry_ceiling', (.80, .80, .78), .8), K.material('laundry_poster', (.80, .82, .80), .5)
    x0, x1, y0, y1 = -2.2, 1.22, -1.25, 2.78
    parts = [K.box('floor', (x0-.1, y0-.1, ground-.1), (x1+.1, y1+.1, ground), floor), K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.1), white),
             K.box('wall_back', (x1, y0-.1, ground), (x1+.1, y1+.1, h), wall), K.box('wall_front', (x0-.1, y0-.1, ground), (x0, y1+.1, h), wall),
             K.box('wall_left', (x0, y1, ground), (x1, y1+.1, h), wall), K.box('wall_right', (x0, y0-.1, ground), (x1, y0, h), wall)]
    parts += [K.box('base_left', (x0, y1-.012, ground), (x1, y1-.0002, ground+.10), base),
              K.box('base_right', (x0, y0+.0002, ground), (x1, y0+.012, ground+.10), base)]
    parts += [K.box('poster', (.02, y1-.010, .55), (.50, y1-.0002, 1.15), sheet), K.box('notice_back', (x1-.004, -.10, .75), (x1-.0002, .42, 1.12), sheet)]
    return parts+lamps([(-.55, .7), (.35, .7)], h)
