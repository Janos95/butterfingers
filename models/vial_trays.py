"""PennPAL conference table as on 23 August 21:26, its tray of cutlery."""
from math import cos, radians, sin

import numpy as np

from models import kit as K
model = K.model


@model
def conf_table(ground=-.75, h=1.95):
    """Grey laminate conference table, its top at z = 0, turned by 14 degrees against the arm, in a room with grey cupboards and blue chairs. On it, fixed: a clear water bottle, a mug stand of light wood with a
    blue clothes peg, a white box and markers behind the arm, a notepad; beyond its end a bench of aluminium bars with papers and trays."""
    top, dark = K.material('vial_table_grey', (.60, .60, .59), .40), K.material('vial_carpet', (.12, .12, .13), .95)
    leg, black = K.material('vial_leg', (.35, .35, .36), .4, .6), K.material('vial_black', (.025, .025, .028), .5)
    white, wood = K.material('vial_paper', (.84, .84, .83), .6), K.material('vial_wood', (.80, .62, .38), .5)
    u, v, o = np.array((cos(radians(14)), sin(radians(14)))), np.array((sin(radians(14)), -cos(radians(14)))), np.array((.139, .722))      # across and along the table, from its corner behind the arm
    at = lambda a, b: tuple(o+a*u+b*v)
    quad = lambda a0, a1, b0, b1: [at(a0, b1), at(a1, b1), at(a1, b0), at(a0, b0)]
    parts = [K.extrude('table', quad(0, .755, 0, 1.51), -.028, 0, top, .002, 2)]
    parts += [K.extrude(f'leg_{i}', quad(a-.025, a+.025, b-.025, b+.025), ground+.0002, -.0282,
                        leg) for i, (a, b) in enumerate(((.08, .08), (.675, .08), (.675, 1.43), (.08, 1.43)))]
    # What stands there
    from models.remote_and_tiles import remote_water_bottle
    bottle = remote_water_bottle(height=.203, r=.0325)
    parts += [K.move(b, (.805, -.040, .0002)) for b in bottle]
    x, y = at(.42, .055)
    parts.append(K.move(K.revolve('mug_stand', [(0, .0002), (.062, .0002), (.062, .012), (.0085, .0125), (.0085, .285), (0, .285)], wood, 28), (x, y, 0)))
    parts += [K.sweep(f'peg_{i}', [(x+.0086*cos(t), y+.0086*sin(t), z), (x+.066*cos(t), y+.066*sin(t), z+.035)],
                      K.circle(.0042, 8), wood) for i, (t, z) in enumerate(((2.2, .20), (5.3, .20), (.6, .13), (3.8, .13)))]
    parts.append(K.move(K.box('clip', (-.012, -.005, -.075), (.012, .005, 0), K.material('vial_clip', (.16, .62, .78), .4), .002, 2),
                        (x+.075*cos(2.2), y+.075*sin(2.2), .238), (0, 0, 40)))
    a, b = at(.60, .03)
    parts.append(K.move(K.box('white_box', (-.045, -.035, .0002), (.045, .035, .045), white, .001, 1), (a, b, 0), (0, 0, 22)))
    for i, (p, q, yaw, rgb) in enumerate(((.50, .10, 82, (.08, .22, .60)), (.55, .13, 60, (.05, .30, .32)), (.52, .16, 35, (.62, .04, .04)))):
        m = K.revolve(f'marker_{i}', [(0, -.062), (.009, -.062), (.009, .062), (0, .062)], K.material(f'vial_pen_{i}', rgb, .4), 16)
        a, b = at(p, q)
        parts.append(K.move(m, (a, b, .0093), (0, 90, yaw)))
    a, b = at(.60, 1.27)
    parts.append(K.move(K.box('notepad', (-.050, -.090, .0002), (.050, .090, .004), white, .0005, 1), (a, b, 0), (0, 0, -8)))
    a, b = at(.42, 1.40)
    parts.append(K.move(K.box('small_box', (-.030, -.020, .0002), (.030, .020, .025), K.material('vial_blue_box', (.08, .38, .48), .5), .001, 1),
                        (a, b, 0), (0, 0, 10)))
    # The room: rough
    wall, cup = K.material('vial_wall', (.50, .50, .49), .9), K.material('vial_cupboard', (.63, .63, .61), .6)
    blue = K.material('vial_chair', (.13, .28, .52), .85)
    x0, x1, y0, y1 = -2.0, 2.3, -3.1, 2.6
    parts += [K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), dark), K.box('wall_l', (x0, y1, ground), (x1, y1+.1, h), wall),
              K.box('wall_r', (x0, y0-.1, ground), (x1, y0, h), K.material('vial_wall_dark', (.16, .16, .17), .85)),
              K.box('wall_front', (x0-.1, y0-.1, ground), (x0-.0003, y1+.1, h), wall),
              K.box('wall_rear', (x1+.0003, y0-.1, ground), (x1+.1, y1+.1, h), wall),
              K.box('ceiling', (x0-.1, y0-.1, h+.0003), (x1+.1, y1+.1, h+.08), K.material('vial_ceiling', (.80, .80, .79), .9))]
    parts += [K.box(f'cupboard_{i}', (1.75, -1.6+.80*i, ground+.0003), (x1-.0003, -1.605+.80*(i+1), 1.60), cup, .003, 1) for i in range(5)]
    for i, (p, q) in enumerate(((1.02, .52), (1.02, 1.05))):
        a, b = at(p, q)
        parts += [K.move(K.box(f'back_{i}', (-.022, -.22, .02), (.022, .22, .36), blue, .02, 3), (a, b, -.12), (0, 6, 14)),
                  K.move(K.box(f'seat_{i}', (-.20, -.22, -.05), (.20, .22, 0), blue, .02, 3), (a-.21, b-.05, -.30), (0, 0, 14)),
                  K.move(K.box(f'foot_{i}', (-.02, -.02, 0), (.02, .02, -.351-ground), black, .002, 1), (a-.21, b-.05, ground+.0003)),
                  K.move(K.box(f'arm_{i}', (.0, -.02, .0), (.03, .02, .24), black, .004, 1), (a-.045, b, -.345), (0, 0, 14))]
    bar, bench = K.material('vial_bar', (.52, .52, .53), .35, .8), K.material('vial_bench', (.44, .44, .44), .5)
    parts.append(K.box('bench', (-.10, -1.72, -.02), (1.35, -1.18, .0), bench, .002, 1))
    parts += [K.box(f'post_{i}', (p, q, ground+.0003), (p+.04, q+.04, -.0203), bar, .002,
                    1) for i, (p, q) in enumerate(((-.09, -1.22), (.62, -1.22), (1.30, -1.22), (-.09, -1.71), (1.30, -1.71)))]
    parts += [K.box('papers', (.70, -1.60, .0003), (1.00, -1.28, .045), K.material('vial_card', (.62, .46, .28), .8), .003, 1),
              K.box('sheets', (.72, -1.56, .0455), (.95, -1.30, .055), white, .001, 1),
              K.box('dark_tray', (.15, -1.62, .0003), (.55, -1.30, .035), black, .003, 1)]
    lamp = K.material('vial_lamp', (1., .98, .95), .5, emit=13.)
    return parts+[K.box(f'lamp_{i}', p, q, lamp) for i, (p, q) in enumerate((((.2, -.8, h-.04), (.8, -.2, h-.0005)),
            ((.2, .7, h-.04), (.8, 1.3, h-.0005)), ((-1.3, -.2, h-.04), (-.7, .4, h-.0005))))]


@model
def round_cutlery_tray(size=(.215, .150), height=.045, wall=.003):
    """Beige tray of pressed fibre with rounded corners on z = 0, its long side along x; black and white plastic cutlery lies in its half towards +x (one piece with it), the other half is free."""
    beige, black = K.material('vial_tray', (.86, .79, .64), .6), K.material('vial_cut_black', (.02, .02, .022), .35)
    white = K.material('vial_cut_white', (.82, .82, .81), .4)
    a, b = size[0]/2, size[1]/2
    ring = lambda d, z, r=.026: [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), r-.4*d, 6)]
    tray = K.loft('tray', [ring(.016, 0), ring(.005, height-.008), ring(0, height-.007), ring(0, height),
                           ring(.0045, height), ring(.0045+wall, height-.008), ring(.017+wall, wall)], beige)
    cut = []
    for i, (y, yaw, m) in enumerate(((-.034, 4, white), (-.021, -3, white), (-.004, 2, black), (.010, -4, black), (.024, 3, black), (.036, 0, black))):
        cut.append(K.move(K.box(f'cut_{i}', (-.074, -.0045, wall-.0006), (.074, .0045, wall+.0055+.0012*(i % 3)), m, .001, 1), (.006, y, 0), (0, 0, yaw)))
        cut.append(K.move(K.box(f'head_{i}', (.040, -.0100, wall-.0005), (.076, .0100, wall+.0075+.0012*(i % 3)), m, .002, 2), (.006, y, 0), (0, 0, yaw)))
    for c in cut:
        tray = K.join(tray, c)
    return [tray]


def _vial(name='vial', r=.0130, length=.0720):
    """Glass vial lying along +x with its cap at +x, its middle at the origin: brown foot, white label, brown neck, white screw cap; rings every 4 mm."""
    brown, label = K.material('vial_vial_glass', (.20, .10, .05), .2), K.material('vial_vial_label', (.88, .88, .87), .5)
    cap = K.material('vial_vial_cap', (.95, .95, .95), .4)
    a, b = .0480, .0535                                   # end of the body, begin of the cap
    raw = [(0, 0), (r-.0015, 0), (r, .0015), *[(r, z) for z in np.arange(.0055, a-.004, .004)], (r, a-.0030), (r-.0030, a),
           (r-.0030, b), (r-.0014, b+.0006), *[(r-.0014, z) for z in np.arange(b+.0045, length-.003, .004)],
           (r-.0014, length-.0012), (r-.0026, length), (0, length)]
    ob = K.revolve(name, raw, label, 32)
    K.paint(ob, brown, lambda c, n: c.z < .0040 or a-.0032 < c.z < b)
    K.paint(ob, cap, lambda c, n: c.z >= b)
    K.paint(ob, K.material('vial_vial_mark', (.62, .10, .08), .5), lambda c, n: .012 < c.z < .024 and c.x > r*.90)
    return K.move(K.move(ob, (0, 0, -length/2)), rot=(0, 90, 0))


@model
def vial():
    """Small white vial (a dietary drink) lying along +x with its cap at +x, 26 mm wide, 72 mm long, origin in its middle."""
    return [_vial()]


@model
def parted_tray(size=(.261, .179), height=.0265, wall=.0055, floor=.0040, part=.0050):
    """Flat tray of pale plywood on z = 0, its long side along x, parted along x into two long rooms by a strip of wood in the middle."""
    wood = K.material('vial_ply', (.90, .78, .62), .6)
    a, b = size[0]/2, size[1]/2
    tray = K.box('tray', (-a, -b, 0), (a, b, height), wood, .0006, 1)
    for lo, hi in ((-b+wall, -part/2), (part/2, b-wall)):
        K.cut(tray, K.box('room', (-a+wall, lo, floor), (a-wall, hi, height+.02), wood))
    return [tray]


@model
def vial_box():
    """Square clear food box, 17 cm wide, 6 cm high, with seven vials in it (fixed). z = 0 under it."""
    from models.dining_tableware import food_box
    parts = food_box(see=.88)
    for i, (x, y, z, yaw) in enumerate(((-.030, -.030, .0172, 8), (-.028, .002, .0172, -4), (-.022, .033, .0172, 5),
            (.030, .020, .0172, 84), (.030, -.036, .0172, 176), (-.012, -.014, .0420, 40), (.012, .022, .0420, -25))):
        parts.append(K.move(_vial(f'vial_{i}'), (x, y, z), (0, 0, yaw)))
    return parts


@model
def vial_bowl(r=.058, height=.050):
    """Round clear plastic bowl on z = 0 with four vials in it (fixed)."""
    pale = K.material('vial_clear', (.95, .96, .97), .2, clear=.88)
    parts = [K.revolve('bowl',
                       [(0, 0), (r-.016, 0), (r-.004, height*.6), (r, height), (r-.0015, height), (r-.0056, height*.6), (r-.0170, .0016), (0, .0016)],
                       pale, 40)]
    for i, (x, y, z, yaw) in enumerate(((0, -.0140, .0150, 10), (0, .0140, .0150, 185), (.000, .004, .0410, 95))):
        parts.append(K.move(_vial(f'vial_{i}'), (x, y, z), (0, 0, yaw)))
    return parts


@model
def vial_blue_marker(r=.0092, length=.128):
    """Fat blue whiteboard marker lying along +x with its cap at +x, origin in its middle."""
    grey, blue = K.material('vial_mk_barrel', (.30, .36, .48), .35), K.material('vial_mk_cap', (.07, .06, .52), .35)
    ob = K.revolve('marker', [(0, 0), (r-.0018, 0), (r-.0006, .0020), *[(r-.0004, z) for z in np.linspace(.006, .084, 18)],
                              (r, .0850), *[(r, z) for z in np.linspace(.0900, length-.018, 5)], (r-.0025, length-.002),
                              (r-.0040, length), (0, length)], grey, 28)
    K.paint(ob, blue, lambda c, n: c.z > .0845 or c.z < .0055)
    return [K.move(K.move(ob, (0, 0, -length/2)), rot=(0, 90, 0))]


@model
def kaist_desk(ground=-.735, h=1.95):
    """White office desk, its top at z = 0, under a dark grey felt screen: arm at the origin, the screen at x = 1.0. On the desk, fixed: a purple sheet, a black backpack, a clear bowl of vials, and the next desk's
    monitor, white box and cables. Behind: a room with a black ceiling and long lamps, a cream wall with cupboards."""
    top, felt = K.material('vial_desk_white', (.80, .81, .82), .35), K.material('vial_felt', (.23, .24, .26), .95)
    black, cream = K.material('vial_pack', (.035, .035, .04), .85), K.material('vial_cream', (.84, .79, .62), .7)
    seam, leg = K.material('vial_seam', (.08, .08, .08), .7), K.material('vial_deskleg', (.55, .55, .56), .4, .5)
    x0, x1, y0, y1 = .235, 1.0, -1.90, 1.02
    parts = [K.box('desk', (x0, y0, -.028), (.8310, y1, 0), top, .0015, 1),
             K.box('seam', (.8313, y0+.002, -.027), (.8427, .42, -.0012), seam),
             K.box('seam_end', (.8313, .4203, -.027), (.8427, y1, 0), top),
             K.box('back', (.8430, y0, -.028), (x1, y1, 0), top, .0015, 1), K.box('screen', (x1+.0003, y0, -.30), (x1+.030, .90, .325), felt, .004, 2)]
    parts += [K.box(f'leg_{i}', (x, y, ground+.0003), (x+.05, y+.05, -.0285), leg, .002,
                    1) for i, (x, y) in enumerate(((.27, y0+.04), (.27, .93), (.93, y0+.04), (.93, .93)))]
    c, u, v = np.array((.625, .045)), np.array((-.970, -.245)), np.array((-.245, .970))
    parts.append(K.extrude('sheet', [tuple(p) for p in (c, c+.42*v, c+.42*v+.297*u, c+.297*u)], .0002, .0010, K.material('vial_purple', (.36, .27, .68), .7)))
    ring = lambda a, b, z, dx=0, q=.05: [(x+dx, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), q, 6)]
    pack = K.loft('backpack', [ring(.070, .135, .0003), ring(.085, .150, .03), ring(.088, .152, .16),
                               ring(.075, .140, .30, .008), ring(.052, .105, .41, .018, .045),
                               ring(.020, .060, .455, .024, .018)], black)
    parts += [K.move(pack, (.905, -.44, 0), (0, 0, 4)),
              K.move(K.box('pocket', (-.028, -.105, .05), (.0, .105, .22), black, .012, 3), (.817, -.446, 0), (0, 0, 4))]
    parts += [K.move(p, (.667, -.493, .0002)) for p in vial_bowl()]
    # the next desk
    dark, white = K.material('vial_plastic', (.05, .05, .055), .4), K.material('vial_white', (.86, .86, .85), .5)
    parts += [K.move(K.box('screen_foot', (-.10, -.12, .0003), (.10, .12, .012), dark, .003, 2), (.70, -1.25, 0)),
              K.box('screen_neck', (.72, -1.27, .0123), (.75, -1.23, .22), dark),
              K.box('monitor', (.695, -1.53, .16), (.7197, -.97, .50), dark, .004, 2),
              K.box('white_box', (.86, -1.25, .0003), (.97, -.85, .13), white, .004, 2),
              K.box('keyboard', (.38, -1.45, .0003), (.52, -1.02, .020), white, .003, 2),
              K.box('charger', (.50, -.93, .0003), (.57, -.79, .028), dark, .005, 2)]
    parts += [K.sweep(f'cable_{i}', K.smooth(p, 5), K.circle(.0028,
            8), m) for i, (p, m) in enumerate((([(.72, -.70, .0033), (.62, -.74, .0033), (.50, -.70, .0033), (.42, -.78, .0033)], dark),
            ([(.80, -.74, .0033), (.74, -.78, .0033), (.64, -.86, .0033)], white)))]
    # the room
    X0, X1, Y0, Y1 = -2.2, 3.6, -4.5, 2.25
    grey = K.material('vial_room', (.42, .43, .43), .9)
    parts += [K.box('floor', (X0, Y0, ground-.08), (X1, Y1, ground), K.material('vial_floor', (.62, .57, .42), .6)),
              K.box('ceiling', (X0, Y0, h), (X1, Y1, h+.06), K.material('vial_black_ceiling', (.05, .05, .055), .9)),
              K.box('wall_a', (X0, Y1+.0003, ground), (X1, Y1+.08, h), cream),
              K.box('wall_b', (X0, Y0-.08, ground), (X1, Y0-.0003, h), grey),
              K.box('wall_c', (X1+.0003, Y0, ground), (X1+.08, Y1, h), grey),
              K.box('wall_d', (X0-.08, Y0, ground), (X0-.0003, Y1, h), grey)]
    parts += [K.box(f'cupboard_{i}', (-1.6+.75*i, Y1-.030, ground+.02), (-.857+.75*i, Y1-.0003, 1.30), cream, .004, 1) for i in range(5)]
    parts += [K.box(f'poster_{i}', (.62+.42*i, Y1-.0345, .45+.07*(i % 2)), (.92+.42*i, Y1-.0305, .80+.05*(i % 2)),
                    K.material(f'vial_poster_{i}', rgb, .6)) for i, rgb in enumerate(((.25, .42, .60), (.45, .55, .30), (.16, .18, .16)))]
    parts += [K.box('column', (2.4, -2.6, ground+.0003), (2.9, -2.1, h-.0003), K.material('vial_column', (.78, .78, .77), .8))]
    lamp = K.material('vial_strip', (1., .99, .96), .5, emit=22.)
    return parts+[K.box(f'lamp_{i}', (x, y, h-.045), (x+.12, y+1.1, h-.0004),
                        lamp) for i, (x, y) in enumerate(((.55, -.9), (.55, .7), (2.0, -2.0), (2.0, .2), (-.9, -.4), (.55, -3.0), (2.0, -3.9)))]


@model
def stack_bin(foot=(.115, .150), rim=(.158, .205), lower=.160, upper=.212, rgb=(.008, .008, .010)):
    """Two equal waste bins, one standing in the other, on z = 0: the lower one's rim at `lower`, the upper one's at `upper`, open at the top."""
    m = K.material('vial_bin_%02x%02x%02x' % tuple(int(c*255) for c in rgb), rgb, .42)
    lift, q = upper-lower, .030

    def ring(z, h, out=0.):                              # the wall at height h of its own bin, drawn at height z
        x, y = (foot[i]+(rim[i]-foot[i])*h/lower+2*out for i in (0, 1))
        return [(a, b, z) for a, b in K.rounded_rect((-x/2, -y/2), (x/2, y/2), q, 6)]
    tub = K.loft('bins', [ring(0, 0, -.004), ring(.004, .004), ring(lower-.018, lower-.018), ring(lower-.017, lower-.017, .003), ring(lower-.001, lower-.001, .004), ring(lower, lower, .0030), ring(lower+.0005, lower-lift+.0005, .0005),
                          ring(upper-.018, lower-.018), ring(upper-.017, lower-.017, .003), ring(upper-.001, lower-.001, .004), ring(upper, lower, .0030)], m)
    K.cut(tub, K.loft('hollow', [ring(lift+.006, .006, -.003), ring(upper, lower, -.0010), ring(upper+.004, lower, -.0010)], m))
    return [tub]


@model
def flat_soap_bottle(w=.081, d=.043, shoulder=.108, top=.1750):
    """Flat hand soap bottle, milky white, with a white pump: its width along x, the nozzle towards -x, a blue-green oval label on the -y side, standing on z = 0. The pump does not move. Mesh points every 3 mm where the jaws hold collar and head (30 mm)."""
    milk, label = K.material('vial_soap_milk', (.80, .83, .82), .20), K.material('vial_soap_label', (.05, .33, .36), .45)
    white = K.material('vial_soap_pump', (.88, .89, .88), .28)
    rows = [(0, .395, .40), (.0010, .420, .44), (.0040, .435, .455), (.020, .445, .47), (.030, .455, .48),
            (.045, .492, .50), (.060, .500, .50), (.075, .482, .49), (.088, .430, .455), (.097, .345, .41),
            (.103, .250, .37), (.1065, .185, .33), (.108, .172, .32)]
    body = K.loft('bottle', [[(x, y, z*shoulder/.108) for x, y in K.oval(0, 0, w*a, d*b, d*b, 2.5, 44)] for z, a, b in rows], milk)
    K.paint(body, label, lambda c, n: n.y < -.55 and (c.x/(.36*w))**2+((c.z-.056)/.030)**2 < 1)
    z = shoulder
    collar = [(0, z-.004), (.0138, z-.004), (.0140, z+.002),
              (.0148, z+.0025)]+[(.0150, z+.0025+.003*k) for k in range(1, 7)]+[(.0148, z+.0225), (.0120, z+.0245),
              (.0105, z+.032), (.0085, z+.0335), (.0055, z+.0340), (.0055, top-.0150), (0, top-.0150)]
    head = K.loft('head', [[(x, u, h+v) for u, v in K.rounded_rect((-p, -q), (p, q), q*.7, 5)] for x, h, p, q in ((.0170, top-.0100, .0110, .0070),
            (.0135, top-.0090, .0140, .0086), (.0100, top-.0088, .0148, .0088), (.0065, top-.0088, .0150, .0088),
            (.0030, top-.0088, .0150, .0088), (0, top-.0088, .0150, .0088),
                                                                                                          (-.0030, top-.0088, .0150, .0088),
                                                                                                          (-.0065, top-.0088, .0149, .0088),
                                                                                                          (-.0100, top-.0089, .0143, .0086),
                                                                                                          (-.0145, top-.0095, .0120, .0076),
                                                                                                          (-.0210, top-.0120, .0085, .0060),
                                                                                                          (-.0290, top-.0165, .0060, .0050))], white)
    stem = K.revolve('stem', [(0, top-.030), (.0062, top-.030), (.0066, top-.0120), (0, top-.0120)], white, 32)
    return [K.join(K.join(K.join(body, K.revolve('neck', collar, white, 40)), stem), head)]


@model
def flat_dish_soap(w=.092, d=.056, height=.235):
    """Big flat bottle of dish soap, pale blue, white label, bright green cap: width along x, standing on z = 0."""
    pale, label = K.material('vial_dish_blue', (.40, .52, .58), .16), K.material('vial_dish_label', (.80, .85, .88), .5)
    green = K.material('vial_dish_cap', (.03, .50, .24), .35)
    s = height/.235
    body = K.loft('bottle', [[(x, y, z*s) for x, y in K.oval(0, 0, w*a, d*b, d*b, 2.5, 40)] for z, a, b in ((0, .44, .42),
            (.002, .47, .46), (.030, .50, .50), (.090, .485, .49), (.140, .44, .46), (.170, .36, .41), (.188, .22, .33),
            (.196, .165, .27), (.200, .160, .262))], pale)
    K.paint(body, label, lambda c, n: abs(n.y) > .6 and (c.x/(.36*w))**2+((c.z-.080*s)/(.052*s))**2 < 1)
    return [K.join(body, K.revolve('cap', [(0, .198*s), (.0175, .198*s), (.0180, .200*s), (.0170, .232*s), (.0150, height), (0, height)], green, 32))]


@model
def dark_counter(ground=-.92):
    """The dark counter of the WEIRD kitchen with a steel sink. Origin: the middle of the sink rim's front edge, on the counter; +x to the wall, +y left along the counter. Stove to the right from y = -.455, wall at x = .60, oak doors below and above."""
    top, tile = K.material('vial_w_top', (.16, .17, .17), .40), K.material('wicker_tile_dark', (.18, .19, .19), .48)
    steel, chrome = K.material('wicker_sink_steel', (.58, .60, .62), .22, .90), K.material('wicker_chrome', (.74, .76, .78), .12, .95)
    oak = K.material('wicker_cnt_oak', (.52, .34, .18), .44)
    stove, grate = K.material('wicker_stove', (.45, .46, .48), .25, .88), K.material('wicker_grate', (.09, .09, .10), .50, .40)
    wall, floor = K.material('wicker_cnt_wall', (.78, .78, .76), .85), K.material('wicker_cnt_floor', (.32, .33, .33), .55)
    paper, lamp = K.material('wicker_note_paper', (.88, .88, .84), .85), K.material('wicker_cnt_lamp', (1., .98, .94), .5, emit=18.)
    y0, y1, back = -1.35, 1.75, .60
    hole, r = ((.036, -.232), (.390, .232)), .045         # the basin
    pool = lambda g: K.rounded_rect((hole[0][0]-g, hole[0][1]-g), (hole[1][0]+g, hole[1][1]+g), r+g, 7)
    slab = K.extrude('counter_top', [(-.095, -.455), (back, -.455), (back, y1), (-.095, y1)], -.038, 0., top, .003, 2)
    K.cut(slab, K.extrude('sink_cut', pool(.006), -.06, .06, top))
    rim = K.extrude('sink_rim', K.rounded_rect((0, -.267), (.548, .267), .012, 5), .0005, .0045, steel, .0015, 2)
    K.cut(rim, K.extrude('rim_cut', pool(0), -.02, .02, steel))
    basin = K.extrude('basin', pool(.005), -.186, .0004, steel)
    K.cut(basin, K.extrude('basin_in', pool(0), -.180, .04, steel))
    cab = K.box('lower_cab', (-.080, -.455, ground+.001), (back, y1, -.0385), oak, .002, 1)
    K.cut(cab, K.box('cab_cut', (hole[0][0]-.02, hole[0][1]-.02, -.21), (hole[1][0]+.02, hole[1][1]+.02, .02), oak))
    parts = [slab, rim, basin, cab, K.move(K.revolve('drain', [(0, 0), (.042, 0), (.042, .004), (.014, .004), (0, .005)], chrome, 24), (.215, 0, -.1798)),
             K.box('stove', (-.115, -1.22, ground+.001), (back, -.462, -.004), stove, .006, 1),
             K.box('grate', (-.060, -1.18, -.0035), (.50, -.500, .030), grate, .003, 1),
             K.box('tiles', (back+.001, y0, .0002), (back+.015, y1, .55), tile),
             K.box('note', (back-.004, -.06, .20), (back, .10, .34), paper),
             K.box('upper_cab', (back-.30, y0, .55), (back+.015, y1, 1.28), oak, .003, 1),
             K.box('wall_back', (back+.018, y0-.8, ground), (back+.07, y1+.8, 1.90), wall),
             K.box('wall_front', (-2.05, y0-.8, ground), (-1.98, y1+.8, 1.90), wall),
             K.box('wall_left', (-1.97, y1+.75, ground), (back+.07, y1+.79, 1.90), wall),
             K.box('wall_right', (-1.97, y0-.79, ground), (back+.07, y0-.75, 1.90), wall),
             K.box('floor', (-2.05, y0-.82, ground-.06), (back+.07, y1+.82, ground), floor),
             K.box('ceiling', (-2.05, y0-.82, 1.88), (back+.07, y1+.82, 1.95), wall)]
    parts += [K.box(f'lamp_{i}', (a-.3, b-.3, 1.84), (a+.3, b+.3, 1.878), lamp) for i, (a, b) in enumerate(((-.2, -.3), (-.2, .7), (-1.1, .3)))]
    z = .0046                                            # taps on the rim's back part
    parts += [K.revolve('tap', [(0, z), (.024, z), (.022, z+.02), (.016, z+.05), (.015, z+.10), (0, z+.10)], chrome, 24),
              K.sweep('spout', [(0, 0, z+.09), (-.02, 0, z+.13), (-.07, 0, z+.155), (-.13, 0, z+.150), (-.175, 0, z+.115)], K.circle(.011, 14), chrome)]
    for p in parts[-2:]:
        K.move(p, (.470, .026, 0))
    parts += [K.move(K.revolve('tap_handle', [(0, z), (.022, z), (.018, z+.03), (.012, z+.055), (0, z+.058)], chrome, 20), (.470, .140, 0)),
              K.move(K.revolve('cover', [(0, z), (.021, z), (.020, z+.004), (0, z+.005)], chrome, 20), (.470, -.080, 0)),
              K.move(K.revolve('small_tap', [(0, z), (.017, z), (.014, z+.025), (.008, z+.055), (0, z+.056)], chrome,
                               18), (.450, -.192, 0)), K.move(K.sweep('small_spout',
                               [(0, 0, z+.05), (0, 0, z+.17), (-.03, 0, z+.215), (-.07, 0, z+.21), (-.09, 0, z+.18)],
                               K.circle(.0055, 10), chrome), (.450, -.192, 0)),
              K.move(K.revolve('stopper', [(0, .0004), (.034, .0004), (.034, .006), (.012, .010), (0, .010)], chrome, 24), (.47, -.315, 0))]
    return parts
