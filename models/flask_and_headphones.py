"""Things of (DROID): a flask with its cap, a mug tree, clothes hangers, with what stands around them."""
from math import cos, pi, radians, sin

import bmesh
import numpy as np

from models import kit as K


def _points(ob, axis, places):
    """Cuts a solid's faces along planes across `axis`, so that they get points where the jaws touch; its form stays."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    n = [0, 0, 0]
    n[axis] = 1
    for a in places:
        bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], dist=1e-6, plane_co=[a*k for k in n], plane_no=n)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


@K.model
def white_flask(r=.0455, neck=.0285, mouth=.2255, collar=.2090, wall=.0030):
    """White steel drinking bottle without its cap, a red badge towards -x: bare steel neck between `collar` and `mouth`, hollow. Stands on z = 0."""
    from models.marker_and_toys import _badge
    lac = K.material('headphones_flask', rough=.32, image=_badge(K.TEX/'marker_badge.jpg'))
    steel, dark = K.material('headphones_flask_steel', (.62, .61, .59), .28, .9), K.material('headphones_flask_inside', (.10, .10, .10), .5, .6)
    line = [(0, .002), (r-.007, .002), (r-.004, 0), (r-.001, .0012), (r, .005)]+[(r, z) for z in np.linspace(.03, collar-.036, 6)]
    line += [(r-.0010, collar-.024), (r-.0042, collar-.012), (r-.0088, collar-.0035), (.0355, collar-.0010), (.0350, collar), (neck, collar+.0004)]
    line += [(neck, z) for z in np.linspace(collar+.005, mouth-.0015, 3)]+[(neck-.0010, mouth), (neck-wall+.0006, mouth), (neck-wall, mouth-.0008)]
    line += [(neck-wall, collar-.004), (r-.006, collar-.030), (r-.006, .012), (0, .010)]
    ob = K.revolve('flask', line, lac, 48)
    uv = ob.data.uv_layers['UVMap'].data
    for l in ob.data.loops:                                                        # angle 0 lies at +x: the badge is in the picture's middle, at -x
        uv[l.index].uv = uv[l.index].uv[0], min(max(ob.data.vertices[l.vertex_index].co.z/mouth, .002), .998)
    K.paint(ob, steel, lambda c, n: c.z > collar+.0001 and c.xy.length > neck-wall-.0004)
    K.paint(ob, dark, lambda c, n: c.xy.length < neck-wall-.0001 and c.z > .005 or c.z > .009 and c.xy.length < r-.0045 and c.z < collar-.012)
    return [ob]


@K.model
def flask_cap(r=.0335, bore=.0307, deep=.0162, ring=.0210, width=.0180, top=.0628, side=-.0045):
    """Black cap of a drinking bottle: a ring open below that goes over the neck, and above it a carrying bar along x, `side` off the middle, that sticks out at +x. Its rim lies on z = 0."""
    black = K.material('headphones_cap', (.030, .030, .033), .42)
    line = [(0, deep), (bore-.0004, deep), (bore, deep-.0006), (bore, .006), (bore, .0012), (bore+.0010, 0), (r-.0008, 0),
            (r, .0008), (r, .010), (r, ring-.0015), (r-.0015, ring), (0, ring)]
    ob = K.revolve('cap', line, black, 48)
    edge = K.smooth([(-.0425, top-.0110), (-.0300, top-.0050), (0, top), (.0250, top-.0035), (.0480, top-.0190)], 5)
    edge += K.smooth([(.0470, top-.0255), (.0370, top-.0240), (.0345, top-.036), (.0325, ring-.004)], 3)
    edge += K.smooth([(-.0325, ring-.004), (-.0350, top-.034), (-.0370, top-.0200), (-.0420, top-.0165)], 3)
    bar = K.extrude('bar', [tuple(p)[:2] for p in edge][::-1], side-width/2, side+width/2, black, .0025, 2, axes='xzy')
    hole = K.smooth([(-.0290, .036), (-.0240, top-.0150), (0, top-.0140), (.0240, top-.0180), (.0290, .035), (.0240, .0280), (0, .0265), (-.0240, .0280)],
                    4, closed=True)
    K.cut(bar, K.extrude('hole', [tuple(p)[:2] for p in hole], -.03, .03, black, axes='xzy'))
    _points(bar, 0, np.arange(-.025, .0251, .005))
    _points(bar, 2, np.arange(top-.0145, top-.004, .005))
    K.join(ob, bar)
    ob.name = 'cap'
    return [ob]


@K.model
def ear_cup(r=.0285, foot=.0220, height=.0430, wall=.0026, reach=.0317, low=.0180, ear=.0141, band=.0034, width=.0100):
    """Small orange toy cup, tapered, open at the top, with a round ear at +x that is an open ring: its middle `reach` from the cup's axis and `low` below the rim. Stands on z = 0."""
    red = K.material('headphones_orange', (.93, .34, .05), .38)
    side = lambda z: foot+(r-foot)*z/height
    zs = [*np.linspace(.006, height-.0040, 7)]
    line = [(0, .0008), (foot-.004, .0008), (foot-.003, 0), (foot-.0008, 0), (foot, .0010)]+[(side(z), z) for z in zs]
    line += [(r, height-.0008), (r-.0007, height), (r-wall+.0007, height),
             (r-wall, height-.0008)]+[(side(z)-wall, z) for z in zs[::-1][:-1]]+[(foot-wall-.0012, .0034), (0, .0030)]
    ob = K.revolve('ear_cup', line, red, 48)
    ring = K.revolve('ear', [(ear-band, -width/2+.0010), (ear-band+.0010, -width/2), (ear-.0010, -width/2),
                             (ear, -width/2+.0010), (ear, width/2-.0010), (ear-.0010, width/2),
                             (ear-band+.0010, width/2), (ear-band, width/2-.0010)], red, 28)
    K.move(ring, (reach, 0, height-low), (90, 0, 0))
    K.cut(ring, K.revolve('core', [(0, -.01), (side(-.01)-.0012, -.01), (side(height+.01)-.0012, height+.01), (0, height+.01)], red, 48))
    K.join(ob, ring)
    ob.name = 'ear_cup'
    return [ob]


@K.model
def tape_ring(r=.0575, core=.0380, height=.0265):
    """Roll of cream masking tape on its side, a thin grey paper core inside."""
    tape, paper = K.material('headphones_tape', (.74, .68, .48), .75), K.material('headphones_core', (.52, .51, .48), .8)
    line = [(core, .0006), (core+.0006, 0), (core+.0022, 0), (r-.0006, 0), (r, .0006), (r, height-.0006), (r-.0006, height),
            (core+.0022, height), (core+.0006, height), (core, height-.0006)]
    ob = K.revolve('tape_ring', line, tape, 72)
    return [K.paint(ob, paper, lambda c, n: c.xy.length < core+.0021)]


@K.model
def white_lab_corner(ground=-.72, h=2.0, light=12.):
    """White table in the corner of a robot lab, its top at z = 0 and its far side at a white wall (x = 1.12): two white boxes and a switch on the wall, conduits, a cable that hangs down,
    a second, resting arm of white tubes, a bowl of toy fruit, a hand controller among cables, a blue tub, a phone. Behind it carpet, a drawer unit, a shelf, tripods, a desk with a screen. Nothing moves."""
    M, B, C = K.material, K.box, K.circle
    white, wall = M('headphones_top', (.80, .80, .79), .35), M('headphones_wall', (.70, .70, .69), .9)
    rug, black, grey = M('headphones_rug', (.115, .12, .125), .97), M('headphones_black', (.022, .022, .024), .5), M('headphones_grey', (.36, .37, .38), .5)
    tube, blue, alu = M('headphones_tube', (.74, .74, .73), .35), M('headphones_navy', (.03, .045, .14), .45), M('headphones_alu', (.55, .56, .57), .4, .6)
    tub, box = M('headphones_tub', (.12, .50, .62), .5), M('headphones_socket', (.76, .76, .74), .5)
    orange, red = M('headphones_clamp', (.80, .19, .04), .45), M('headphones_red', (.70, .07, .05), .4)
    x0, x1, y0, y1 = .352, 1.118, -1.36, .387
    parts = [B('table', (x0, y0, -.025), (x1, y1, 0), white, .002, 2)]
    parts += [B(f'leg_{i}', (x-.02, y-.02, ground+.0002), (x+.02, y+.02, -.0252),
                grey) for i, (x, y) in enumerate(((x0+.08, y0+.1), (x1-.08, y0+.1), (x0+.08, y1-.08), (x1-.08, y1-.08)))]
    X0, X1, Y0, Y1 = -2.6, 1.120, -2.6, 5.2
    parts += [B('floor', (X0-.1, Y0-.1, ground-.06), (X1+.1, Y1+.1, ground), rug), B('ceiling', (X0-.1, Y0-.1, h), (X1+.1, Y1+.1, h+.06), wall),
              B('wall_far', (X1, Y0-.1, ground+.0002), (X1+.1, Y1+.1, h-.0002), wall),
              B('wall_near', (X0-.1, Y0-.1, ground+.0002), (X0, Y1+.1, h-.0002), wall),
              B('wall_l', (X0+.0002, Y1, ground+.0002), (X1-.0002, Y1+.1, h-.0002), wall),
              B('wall_r', (X0+.0002, Y0-.1, ground+.0002), (X1-.0002, Y0, h-.0002), wall),
              B('door', (.62, -1.60, ground+.0002), (X1-.0002, -1.55, h-.0002), M('headphones_door', (.55, .56, .58), .5), .003, 1),
              B('door_gap', (.60, -1.61, ground+.0002), (.6198, -1.55, h-.0002), black)]
    parts += [B(f'lamp_{i}', (x-.6, y-.15, h-.04), (x+.6, y+.15, h-.0004),
                M('headphones_lamp', (1., .985, .95), .5, emit=light)) for i, (x, y) in enumerate(((.2, -.9), (.0, .9), (-1.2, 2.6)))]
    # On the wall.
    parts += [B('box_a', (1.045, .148, .290), (X1-.0002, .212, .400), box, .003, 2), B('box_b', (1.050, .048, .285), (X1-.0002, .1478, .395), box, .003, 2),
              B('box_c', (1.082, -.137, .290), (X1-.0002, -.034, .392), box, .003, 2),
              B('switch', (1.076, -.139, .288), (1.0818, -.032, .394), grey, .003, 2),
              B('key', (1.071, -.093, .333), (1.0758, -.078, .352), black)]
    for j, (y, z, n) in enumerate(((.18, .322, 7), (.066, .310, 5))):
        parts += [B(f'slot_{j}{i}', (1.0432+.005*j, y-.011, z+.0085*i), (1.0448+.005*j, y+.011, z+.0045+.0085*i), black) for i in range(n)]
    parts += [K.sweep(f'conduit_{i}', [(1.112, y, z), (1.112, y, h-.001)],
                      K.rounded_rect((-.0075, -.008), (.0075, .008), .002, 2), box,
                      (1, 0, 0)) for i, (y, z) in enumerate(((.095, .3952), (-.080, .3942)))]
    parts.append(K.sweep('wall_cable', K.smooth([(1.098, .398, -.30), (1.095, .398, .00), (1.075, .372, .070),
            (1.040, .270, .150), (1.032, .130, .268), (1.055, -.010, .415), (1.100, -.200, .560), (1.108, -.420, .830),
            (1.108, -.60, 1.2)], 6), C(.0032, 8), grey, (1, 0, 0)))
    # The second arm: foot, upper arm, elbow, forearm folded down to the table, a black gripper.
    parts += [K.move(K.revolve('foot2', [(0, .0003), (.080, .0003), (.080, .016), (.050, .024), (.048, .058), (0, .058)], black, 40), (.452, -.445, 0)),
              K.move(K.revolve('foot_blue', [(0, .0582), (.047, .0582), (.047, .100), (0, .100)], blue, 40), (.452, -.445, 0))]
    arm = [K.sweep('arm_low', [(.452, -.445, .1002), (.446, -.452, .20), (.440, -.470, .345)], C(.046, 24), tube,
                   (1, 0, 0)), K.sweep('arm_up',
                   K.smooth([(.440, -.470, .330), (.480, -.470, .385), (.640, -.405, .400), (.800, -.345, .385), (.832, -.333, .340)], 5),
                   C(.041, 24), tube, (0, 0, 1)),
           K.sweep('arm_down', [(.832, -.333, .360), (.832, -.333, .200), (.832, -.348, .052)], C(.036, 24), tube, (1, 0, 0)),
           K.sweep('arm_hand', [(.815, -.362, .040), (.900, -.325, .040), (.965, -.300, .038)], C(.032, 24), tube, (0, 0, 1))]
    for a in arm[1:]:
        K.join(arm[0], a)
    parts.append(arm[0])
    parts += [K.move(B('grip2', (-.0, -.022, .006), (.055, .022, .050), black, .004, 2), (.966, -.300, 0), (0, 0, 23)),
              K.move(B('grip2_a', (.0552, .014, .018), (.105, .026, .034), black, .003, 1), (.966, -.300, 0), (0, 0, 23)),
              K.move(B('grip2_b', (.0552, -.034, .018), (.100, -.018, .034), black, .003, 1), (.966, -.300, 0), (0, 0, 23)),
              K.move(B('clamp', (-.055, -.012, .010), (.030, .012, .030), orange, .004, 1), (.352, -.560, 0), (0, 0, 60))]
    # Toys in a bowl, tubs, phone, the controller, cables.
    parts.append(K.move(K.revolve('bowl', [(0, .0004), (.045, .0004), (.075, .040), (.072, .040), (.043, .004), (0, .004)],
                                  M('headphones_bowl', (.45, .46, .46), .4), 32), (.812, -.690, 0)))
    ball = lambda r: [(0, -r), *[(r*cos(a), r*sin(a)) for a in np.linspace(-pi/2, pi/2, 9)[1:-1]], (0, r)]
    toys = (((.782, -.655, .058), .030, (.86, .40, .03)), ((.838, -.665, .056), .028, (.86, .38, .03)),
            ((.815, -.712, .060), .026, (.45, .10, .25)), ((.770, -.735, .052), .024, (.80, .09, .05)),
            ((.548, -.745, .0248), .0245, (.72, .07, .04)))
    parts += [K.move(K.revolve(f'toy_{i}', ball(r), M(f'headphones_toy{i}', c, .4), 24), p) for i, (p, r, c) in enumerate(toys)]
    parts += [K.move(B('pear', (-.045, -.022, .0004), (.045, .022, .040), M('headphones_pear', (.80, .74, .45), .5), .018, 4),
                     (.712, -.700, 0),
                     (0, 0, 50)), K.move(B('green', (-.055, -.040, .0004), (.055, .040, .030), M('headphones_green', (.05, .48, .20), .5), .012, 3),
                     (.700, -.790, 0), (0, 0, 20)),
              K.move(B('phone', (-.085, -.022, .0004), (.085, .022, .014), black, .004, 2), (.590, -1.040, 0), (0, 0, -20)),
              B('crate', (.86, -1.12, .0004), (1.10, -.84, .13), blue, .010, 2),
              B('crate_top', (.85, -1.13, .1302), (1.11, -.83, .150), tub, .006, 2),
              B('crate_2', (.95, -1.10, .1502), (1.10, -.90, .30), tub, .012, 2)]
    hand = [B('pad', (-.055, -.028, .0004), (.055, .028, .042), black, .014, 3),
            K.move(B('stick', (-.022, -.022, .0004), (.022, .022, .100), black, .010, 3), (-.040, .055, 0)),
            K.move(B('plug', (-.022, -.030, .0004), (.022, .030, .034), black, .004, 1), (-.010, .115, 0))]
    parts += [K.move(p, (.650, -.560, 0), (0, 0, -20)) for p in hand]
    wires = ([(1.010, .190, .0035), (1.030, .150, .0035), (1.050, .040, .0035), (.985, -.060, .0035), (1.010, -.160, .0035),
              (1.000, -.235, .0035)], [(.700, -.500, .0035), (.760, -.470, .0035), (.790, -.440, .0035),
              (.740, -.400, .0035), (.700, -.430, .0035), (.745, -.480, .0035 + .007), (.800, -.500, .0035)],
             [(.590, -.450, .0035), (.545, -.420, .0035), (.500, -.355, .0035), (.420, -.330, .0035), (.372, -.330, .0035)])
    parts += [K.sweep(f'wire_{i}', K.smooth(w, 6), C(.0030, 8), black, (0, 0, 1)) for i, w in enumerate(wires)]
    parts.append(K.move(B('usb', (-.018, -.006, .0004), (.018, .006, .008), black, .002, 1), (1.003, .212, 0), (0, 0, 110)))
    # The room at +y.
    parts += [B('drawers', (.10, .62, ground+.0002), (.58, 1.25, -.10), grey, .004, 1),
              B('drawers_red', (.10, .6195-.004, -.30), (.58, .6195, -.12), M('headphones_dark_red', (.38, .05, .04), .5)),
              B('drawers_top', (.08, .61, -.0998), (.60, 1.27, -.080), black, .003, 1)]
    parts += [B(f'shelf_{i}', (.74, .75, z), (1.05, 1.25, z+.02), white, .004, 1) for i, z in enumerate((-.62, -.36, -.12))]
    parts += [B(f'shelf_post_{i}', (x-.01, y-.01, ground+.0002), (x+.01, y+.01, -.1202),
                alu) for i, (x, y) in enumerate(((.725, .74), (1.065, .74), (.725, 1.26), (1.065, 1.26)))]
    for i, (x, y, z) in enumerate(((.92, 1.75, .52), (.70, 2.05, .46))):
        parts += [K.sweep(f'tripod_{i}{k}',
                          [(x+.30*cos(a), y+.30*sin(a), ground+.012), (x+.02*cos(a), y+.02*sin(a), z-.10)], C(.010, 8),
                          black, (.1, .2, 1)) for k, a in enumerate((.3, 2.4, 4.5))]
        parts.append(B(f'camera_{i}', (x-.05, y-.07, z-.0998), (x+.05, y+.07, z+.05), black, .006, 1))
    parts += [B('desk', (-1.6, 3.2, -.05), (.5, 3.9, -.02), M('headphones_oak', (.42, .26, .12), .5), .003, 1),
              B('desk_side_a', (-1.55, 3.25, ground+.0002), (-1.50, 3.85, -.0502), black),
              B('desk_side_b', (.38, 3.25, ground+.0002), (.43, 3.85, -.0502), black),
              B('screen', (-1.3, 4.9, .10), (.0, 4.95, .85), black, .01, 1),
              B('picture', (-1.27, 4.894, .13), (-.03, 4.8995, .82), M('headphones_screen', (.45, .68, .78), .4, emit=1.2)),
              B('carton', (-.75, 2.75, ground+.0002), (-.2, 3.15, -.42), M('headphones_carton', (.36, .21, .11), .85), .003, 1),
              B('chair_seat', (.0, 2.3, -.30), (.45, 2.75, -.24), M('headphones_chair', (.10, .24, .42), .8), .02, 2),
              B('chair_back', (.0, 2.7502, -.22), (.45, 2.80, .18), M('headphones_chair', (.10, .24, .42), .8), .02, 2),
              B('chair_post', (.21, 2.51, ground+.0502), (.25, 2.55, -.3002), alu),
              B('chair_foot', (.0, 2.49, ground+.0002), (.46, 2.57, ground+.05), alu, .01, 1)]
    return K.cut_up(parts)


@K.model
def shirt_heap(r=.125, height=.050, seed=3):
    """A crumpled grey shirt as one stiff, low heap with folds, lying on z = 0."""
    cloth = K.material('headphones_shirt', (.40, .41, .42), .95)
    g = np.random.default_rng(seed)
    k = 60
    a = np.arange(k)*2*pi/k
    fold = sum(g.uniform(.03, .09)*np.sin(n*a+g.uniform(0, 6.28)) for n in (2, 3, 5, 7, 9))
    twist = sum(g.uniform(.03, .10)*np.sin(n*a+g.uniform(0, 6.28)) for n in (3, 4, 6, 8))
    loops = []
    for u, z in ((.90, 0), (.98, .004), (1., .012), (.93, .022), (.80, .032), (.62, .041), (.42, .047), (.20, .050)):
        s = r*u*(1+fold*(1-.4*z/.05)+twist*(z/.05)*u)
        loops.append([(float(s[i]*cos(a[i])), float(s[i]*sin(a[i])*.8), z*height/.050) for i in range(k)])
    return [K.loft('shirt', loops, cloth)]


@K.model
def headphones(R=.113, thick=.019, wide=.035, left=43., right=0.):
    """Black over-ear headphones with silver yokes, as one stiff body: x from the left to the right end of the band, y along its width, z up from the cups to its top, origin between the band's ends.
    left, right: how far the cups are swivelled about z, in degrees."""
    M = K.material
    skin, shell = M('headphones_band_black', (.030, .030, .032), .55), M('headphones_cup_black', (.040, .041, .044), .45)
    silver, pad = M('headphones_yoke_silver', (.62, .63, .65), .30, .6), M('headphones_ear_pad', (.020, .020, .022), .8)
    c = -.0628
    a = np.linspace(radians(33.8), radians(146.2), 47)
    w, t = wide/2, thick/2
    # The band's section: along its width in steps of 5 mm, rounded edges, a groove between shell and padding.
    ys = np.linspace(-w+.005, w-.005, 6)
    out = [(y, t-.0010*(y/w)**2) for y in ys]+[(w-.0015, t-.0025), (w, .0015), (w-.0012, 0.), (w, -.0015), (w-.0020, -t+.0025)]
    sect = out+[(y, -t+.0010*(y/w)**2) for y in ys[::-1]]+[(-w+.0020, -t+.0025), (-w, -.0015), (-w+.0012, 0.), (-w, .0015), (-w+.0015, t-.0025)]
    loops = []
    for i, q in enumerate(a):
        k = 1-.12*(abs(2*i/(len(a)-1)-1)**6)
        loops.append([(float((R+d*k)*cos(q)), float(y*k), float(c+(R+d*k)*sin(q))) for y, d in sect])
    ob = K.loft('headphones', loops, skin)

    def cup(s, turn):
        """Cup with its yoke round (s*74 mm, 0, -90 mm), swivelled about z."""
        ring = lambda x, ay, az, n=40: [(s*x, ay*cos(b), az*sin(b)) for b in np.arange(n)*2*pi/n][::int(s)]
        ps = [K.loft('shell', [ring(x, ay, az) for x, ay, az in ((-.004, .0430, .0490), (.004, .0460, .0520),
                                    (.012, .0445, .0505), (.0190, .0370, .0430), (.0235, .0260, .0310))], shell),
              K.loft('disc', [ring(x, r, r) for x, r in ((.0230, .0245), (.0252, .0245), (.0258, .0235))], silver)]
        ps.append(K.loft('ear_pad', [ring(x, ay, az) for x, ay, az in ((-.0035, .0440, .0500), (-.008, .0480, .0540),
                (-.018, .0480, .0540), (-.0250, .0420, .0480), (-.0262, .0340, .0400), (-.0240, .0270, .0330),
                (-.0120, .0250, .0310))], pad))
        arc = [(s*.0245, .0520*cos(b), .0550*sin(b)) for b in np.linspace(0, pi, 25)]
        ps.append(K.sweep('yoke', [(s*.0215, .0520, -.004)]+arc+[(s*.0215, -.0520, -.004)],
                          [(p*.0016, q*.0045) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))], silver, (1, 0, 0)))
        ps += [K.sweep(f'pivot_{i}', [(s*.004, e*.0440, 0), (s*.012, e*.0500, 0), (s*.0225, e*.0528, -.001)],
                       K.circle(.0032, 8), silver, (0, 0, 1)) for i, e in enumerate((-1, 1))]
        return [K.move(p, (s*.074, 0, -.090), (0, 0, turn)) for p in ps]
    parts = cup(1, right)+cup(-1, left)
    for s in (1, -1):
        parts.append(K.sweep(f'strap_{s}',
                             [(s*.0925, 0, .003), (s*.0955, 0, -.012), (s*.0940, 0, -.026), (s*.0880, 0, -.037)],
                             [(p*.0018, q*w*.80) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))], silver, (1, 0, 0)))
    for p in parts:
        K.join(ob, p)
    ob.name = 'headphones'
    return [ob]


@K.model
def dark_flat_box(size=(.170, .180, .010), rgb=(.035, .032, .032)):
    """A dark flat thing with round corners."""
    x, y, z = size
    return [K.extrude('flat', K.rounded_rect((-x/2, -y/2), (x/2, y/2), .008), 0, z, K.material('headphones_flat', rgb, .4), .002, 2)]
