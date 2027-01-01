"""Ink cartridges."""

from models import kit as K
from models import textures as T


@K.model
def printer_counter(size=(1.5, .95), top=(.86, .85, .82), ground=-.90):
    """Plain light worktop on a white cupboard, its top at z = 0, middle at the origin."""
    w, d = size
    return [K.box('worktop', (-w/2, -d/2, -.030), (w/2, d/2, 0), K.material('inkjet_top', top, .35), .003, 2),
            K.box('cupboard', (-w/2+.02, -d/2+.03, ground), (w/2-.02, d/2-.03, -.0302), K.material('inkjet_front', (.80, .80, .78), .5))]


@K.model
def printer_room(ground=-.90):
    """Plain room: grey floor, pale walls, lamps."""
    from models.room import ceiling, lamps
    wall, floor = K.material('inkjet_wall', (.70, .72, .74), .85), K.material('inkjet_floor', (.42, .41, .40), .6)
    x0, x1, y0, y1, h = -2.4, 2.4, -2.4, 2.4, 2.3
    parts = [K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, y1+.2, ground), floor),
             K.box('wall_0', (x0-.2, y0, ground), (x0, y1, h), wall),
             K.box('wall_1', (x1, y0, ground), (x1+.2, y1, h), wall),
             K.box('wall_2', (x0-.2, y0-.2, ground), (x1+.2, y0, h), wall),
             K.box('wall_3', (x0-.2, y1, ground), (x1+.2, y1+.2, h), wall),
             K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall)]
    return parts+lamps([(-.9, -.9), (.9, -.9), (-.9, .9), (.9, .9)], h)

# An ink cartridge and the carriage of a small printer (HoloAssist z082-july-06-22-printer_small; HP DeskJet 2700: 425 x 304 x 154 mm closed)
CART = (.028, .048, .040)                                # cartridge: width, depth, height without the nose
NOSE = (.022, .016, .009)                                # the print head's nose under its far end: width, depth, height
LIP = .0008                                              # rib on each flank, near its front, lower edge; the tongues' nubs go under it
STALL = dict(play=.0009, wall=.0020, pitch=.038, deep=.040, over=.0012, shelf=.0040)
TONGUE = dict(long=.014, thick=.0016, high=.010, nub=.0008)


def _cartridge(name, body, label, lid=None):
    """Origin: middle of the width, front face, underside of the body; depth along +y."""
    w, d, h = CART
    out = K.box(name, (-w/2, 0, 0), (w/2, d, h), body, .0012, 2)
    K.join(out, K.box('nose', (-NOSE[0]/2, d-NOSE[1]-.004, -NOSE[2]), (NOSE[0]/2, d-.004, .002), body, .0008, 1))
    for s in (-1, 1):                                     # rib: flat below, sloped above is not needed: it is pushed up past the nub by its own upper slope
        x0, x1 = (w/2-.0005, w/2+LIP) if s > 0 else (-w/2-LIP, -w/2+.0005)
        o = [(w/2-.0005, .0060), (w/2+LIP, .0068), (w/2+LIP, .0084), (w/2-.0005, .0098)]
        K.join(out, K.extrude('rib', [(s*x, z) for x, z in (o if s > 0 else o[::-1])], .004, .012, body, axes='xzy'))
    parts = [K.join(out, K.box('grip', (-w/2+.004, -.0012, h-.012), (w/2-.004, .001, h-.004), lid or body, .0004, 1))]
    return parts+[K.box(name+'_label', (-w/2+.003, .010, h+.00005), (w/2-.003, d-.006, h+.00025), label)]


@K.model
def black_ink_cartridge():
    """Black ink cartridge: 28 x 48 x 40 mm, a nose with the print head under its far end, a white label on top."""
    w, d, h = CART
    ink, paper = K.material('inkjet_ink', (.045, .045, .05), .45), K.material('inkjet_label', (.90, .90, .88), .6)
    parts = _cartridge('cartridge', ink, paper)
    return [K.join(parts[0], parts[1])]


@K.model
def inkjet_printer(size=(.425, .304, .154), window=(-.1565, .1145, .028, .114)):
    """White printer, its front door open. Origin on the desk below the middle of its front. The carriage hangs on a rod and slides along x; the left stall holds the coloured cartridge, the right one is empty."""
    white, grey = K.material('inkjet_white', (.90, .90, .89), .4), K.material('inkjet_pale', (.78, .82, .86), .45)
    dark, metal = K.material('inkjet_dark', (.10, .10, .11), .6), K.material('inkjet_rod', (.70, .70, .72), .25, .9)
    w, d, h = size
    x0, x1, z0, z1 = window
    case = K.extrude('case', K.rounded_rect((-w/2, 0), (w/2, d), .030, 5), .004, h, white, .006, 2)
    K.cut(case, K.extrude('inside', K.rounded_rect((-w/2+.004, .004), (w/2-.004, d-.004), .026, 5), .008, h-.008, dark))
    K.cut(case, K.extrude('window', K.rounded_rect((x0, z0), (x1, z1), .012, 4), -.01, .03, white, axes='xzy'))
    parts = [case, K.box('lid', (-w/2+.02, .03, h+.0002), (w/2-.02, d-.02, h+.008), white, .004, 2)]
    parts.append(K.box('sheets', (-.105, d-.035, h+.0085), (.105, d-.030, h+.16), K.material('inkjet_paper', (.95, .95, .94), .7)))
    parts.append(K.extrude('door',
                           [(.0035, .024), (.0035, .028), (-.060, .021), (-.110, .012), (-.110, .008), (-.060, .017)],
                           x0+.004, x1-.004, white, axes='yzx'))
    parts.append(K.extrude('ramp', [(.0045, .0085), (.034, .0085), (.034, .044), (.030, .046), (.0045, .030)], x0-.004, x1+.004, grey, axes='yzx'))
    parts.append(K.box('deck', (x0-.02, .0345, .0085), (x1+.05, .150, .046), dark, .001, 1))
    for i in range(9):
        x = x0+.012+i*(x1-x0-.024)/8
        parts.append(K.box(f'guide_{i}', (x-.004, .036, .0462), (x+.004, .060, .0490), grey, .0008, 1))
    for i, (y, z) in enumerate(((.128, .118), (.128, .070))):
        parts.append(K.move(K.move(K.revolve(f'rod_{i}', [(0, -.20), (.004, -.20), (.004, .20), (0, .20)], metal, 16), rot=(0, 90, 0)), (0, y, z)))
    # the carriage, its middle at x = 0 when drawn
    S, T = STALL, TONGUE
    cw, cd, ch = CART
    y0, base = .058, .060                                # the seated cartridge: its front, its underside
    half, top = cw/2+S['play'], base+ch+S['over']
    pale = K.material('inkjet_carriage', (.80, .80, .78), .5)
    x = S['pitch']/2
    back = K.box('carriage', (-x-half-.004, y0+cd+.0006, base-.006), (x+half+.004, .1235, top+.004), pale)
    for c in (-x, x):
        for s in (-1, 1):                                # flanks behind the tongues, reaching to the back; the roof; the shelf the far end rests on
            a, b = sorted((c+s*half, c+s*(half+S['wall'])))
            K.join(back, K.box('flank', (a, y0+T['long']+.002, base-.004), (b, y0+cd+.001, top+.0035), pale))
            K.join(back, K.box('beam', (a, y0+.001, base+.018), (b, y0+T['long']+.003, top+.0035), pale))
        K.join(back, K.box('roof', (c-half-.001, y0+.006, top), (c+half+.001, y0+cd+.001, top+.0035), pale))
        K.join(back, K.box('shelf', (c-half-.001, y0+cd-S['shelf']+.0002, base-.004), (c+half+.001, y0+cd+.001, base-.0002), pale))
    parts_c = [back]
    for i, c in enumerate((-x,)):
        for s in (-1, 1):                                # the tongues: free at the front, rooted in the flank; a nub on the inside goes under the cartridge's rib
            a, b = c+s*half, c+s*(half+T['thick'])
            o = [(a, y0+T['long']+.0025), (a, y0+.0095), (a-s*T['nub'], y0+.0085), (a-s*T['nub'], y0+.0055), (a, y0+.0040),
                 (a, y0), (b, y0), (b, y0+T['long']+.0025)]
            t = K.extrude(f'tongue_{i}_{(s+1)//2}', o[::-1] if s > 0 else o, base-.004, base+.0055, pale)
            K.join(back, t)
    red = _cartridge('colour', K.material('inkjet_ink2', (.07, .06, .07), .45),
                     K.material('inkjet_label', (.90, .90, .88), .6), K.material('inkjet_red', (.55, .10, .22), .45))
    for p in red:                                        # rests in its stall and is not to be moved: one piece with the carriage
        K.join(back, K.move(p, (-x, y0, base+.0001)))
    return parts+[back], {'carriage': dict(joint='slide', origin=[0., 0., 0.], axis=[1., 0., 0.], limits=[-.10, .06], q0=0.)}
