"""Trolley and umbrella. Sizes are read off films to about 5 %, what is guessed is said at each model."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, lathe_workshop as lathe

# ---- scanner trolley (HoloAssist R098-1Aug-Navvis): fork leg with a hole, big wheel with a plug-in axle
HOLE_Z, HOLE_R, AXLE_R, AXLE_L, HUB = .235, .00675, .00635, .036, .047


def _along_x(ob, xyz=(0, 0, 0)):
    return K.move(ob, xyz, (0, 90, 0))                   # z -> x


def _wheel(tag=''):
    """Parts of a wheel of 300, tyre 44 wide, white dished cover; its middle at the origin, axle along +x."""
    rubber, white = K.material('trolley_tyre', (.05, .05, .055), .8), K.material('trolley_cover', (.86, .87, .88), .35)
    grey = K.material('trolley_hub', (.55, .56, .58), .4, .6)
    out = [(.150, 0), (.1494, .007), (.1475, .013), (.144, .0180), (.140, .0207), (.1355, .0218), (.131, .0220),
           (.1265, .0220), (.122, .0216), (.117, .0200), (.113, .0170)]  # the tyre's outline: tread, shoulder, flat side
    prof = [(r, z) for r, z in out]+[(r, -z) for r, z in out[:0:-1]]
    tyre = _along_x(K.revolve('tyre'+tag, prof, rubber, 160))
    cover = _along_x(K.revolve('cover'+tag, [(0, -.018), (.095, -.018), (.1165, -.010), (.1165, .012), (.105, .020),
            (.060, .034), (.030, HUB-.004), (.027, HUB), (0, HUB)], white, 64))
    return [tyre, cover]


@K.model
def trolley_wheel():
    """Wheel with its plug-in axle: 12.7 mm thick, 36 mm out of the hub, a groove for the balls near its end. Thickness of the axle: 10 to 13 in the film, the usual half inch is taken."""
    steel = K.material('trolley_steel', (.62, .62, .64), .25, .9)
    r, a = AXLE_R, HUB-.004
    axle = _along_x(K.revolve('axle', [(0, a), (r, a), (r, HUB+.024), (r-.0012, HUB+.0255), (r-.0012, HUB+.0275),
            (r, HUB+.029), (r, HUB+AXLE_L-.001), (r-.0010, HUB+AXLE_L), (0, HUB+AXLE_L)], steel, 40))
    return _wheel()+[axle]


@K.model
def trolley():
    """Lower frame of the scanner trolley, lying with its legs up on the carpet. The leg's inner face is x = 0, its hole at y = 0, z = HOLE_Z; the other wheel is on already."""
    white, black = K.material('trolley_frame', (.90, .90, .88), .4), K.material('trolley_black', (.03, .03, .035), .5)
    dark = K.material('trolley_label', (.10, .10, .11), .6)
    leg = K.box('leg', (0, -.044, .02), (.041, .044, .270), white, .003, 2)
    K.cut(leg, _along_x(K.revolve('bore',
                                  [(0, -.001), (HOLE_R+.0010, -.0005), (HOLE_R, .0005), (HOLE_R, .0372), (0, .0372)],
                                  K.material('trolley_bore', (.35, .35, .37), .4, .6), 40), (0, 0, HOLE_Z)))
    parts = [leg]
    for k in (-1, 0, 1):
        parts.append(K.box(f'slot_{k}', (.011, k*.020-.005, .2695), (.029, k*.020+.005, .2706), black))
    parts.append(K.box('plate', (-.420, -.050, .020), (.034, .050, .045), white, .003, 2))
    parts.append(K.box('sill', (-.400, -.062, .020), (-.130, -.050, .070), white, .002, 2))
    parts.append(K.box('sign', (-.215, -.0630, .030), (-.140, -.0615, .062), dark))
    for i, x in enumerate((-.112, -.255)):
        parts.append(K.move(K.revolve(f'roll_{i}', [(0, -.045), (.012, -.045), (.0145, -.042), (.0145, .042), (.012, .045), (0, .045)], black, 32),
                            (x, .004, .0595), (90, 0, 0)))
    for i, x in enumerate((-.225, -.150)):
        parts.append(K.box(f'clamp_{i}', (x-.008, -.010, .044), (x+.008, .030, .085), black, .002, 2))
    parts.append(K.box('bar', (-.235, .010, .080), (-.140, .018, .092), black, .002, 2))
    lever = K.box('lever', (.010, -.118, .205), (.026, -.040, .214), black, .003, 2)
    parts.append(lever)
    parts.append(K.box('leg2', (-.420, -.044, .02), (-.386, .044, .270), white, .003, 2))
    for ob in _wheel('_2'):
        parts.append(K.move(ob, (-.386-.034-HUB-.001, 0, HOLE_Z)))
    parts.append(K.box('floor', (-1.2, -1.2, .0002), (1.0, 1.0, .0195), K.material('trolley_carpet', (.16, .155, .15), .95)))
    return parts


# ---- short umbrella with a loop for a handle, and a shirt on a hanger (HiFi-UMI-2K hang_the_umbrella_on_the_coat_rack__0152_21)
LOOP = [(.000, -.0105), (.012, -.0085), (.024, -.0085), (.034, -.0130), (.0405, -.0240), (.0475, -.0390), (.0550, -.0545),
        (.0600, -.0680), (.0585, -.0790), (.0480, -.0880), (.0300, -.0940), (.008, -.0970)]  # middle of the bar: x, z


@K.model
def loop_umbrella():
    """Short umbrella, closed and wrapped, upright; origin at the top of its handle, z up. The handle's shaft is 26 thick; a bar of 14 makes a loop beside it towards +x, 80 wide and high in all, whose window is 20 wide at the top and 40 below.
    The cloth is stiff here; its shoulder is drawn as low as a hook's ball presses it (in the film the free window is about as wide as the ball, 24)."""
    dark, cloth = K.material('trolley_handle', (.10, .105, .11), .5), K.material('trolley_cloth', (.045, .048, .058), .7)
    seam = K.material('trolley_seam', (.02, .02, .022), .8)
    shaft = K.revolve('shaft',
                      [(0, -.105), (.013, -.105), *[(.013, -.100+.0055*k) for k in range(16)], (.0115, -.0085), (.008, -.0040), (0, -.0018)],
                      dark, 32)
    path = K.smooth([(x, 0, z) for x, z in LOOP], 4)
    K.join(shaft, K.sweep('loop', path, K.circle(.007, 16), dark, (0, 1, 0)))
    rows = [(-.0450, .0150), (-.0465, .0165), (-.0620, .0190), (-.0800, .0280), (-.0980, .0325), (-.1500, .0325),
            (-.1800, .0345), (-.2350, .0330), (-.2750, .0250), (-.2980, .0160), (-.3000, .0140)]
    loops = []
    for z in [-.0450, -.0465, *np.linspace(-.054, -.295, 49), -.2985, -.3000]:
        w = np.interp(-z, [-q[0] for q in rows], [q[1] for q in rows])
        f = .035*np.interp(-z, [.06, .09, .105, .145, .17, .2], [0, 1, .0, .0, 1, 1.])          # wrinkles, none where the hand holds
        loops.append([(w*(1+f*cos(5*a+z*60)+.5*f*cos(3*a-z*90))*cos(a), w*(1+f*cos(5*a+z*60)+.5*f*cos(3*a-z*90))*sin(a),
                       z) for a in (2*pi*n/64 for n in range(64))])
    tip = K.revolve('tip', [(0, -.312), (.005, -.311), (.006, -.306), (.006, -.290), (0, -.290)], seam, 20)
    return [shaft, K.loft('cloth', loops[::-1], cloth), tip]


@K.model
def shirt_on_hanger():
    """The coat stand's wooden hanger with a long-sleeved shirt on it: cream, blue sleeves, red collar. The shirt is stiff, a slab of 6 behind the wood. Frame as wide_hanger."""
    from models.coat_racks import wide_hanger
    parts, joints = wide_hanger()
    cream, blue = K.material('shirt_on_hanger', (.88, .86, .80), .85), K.material('trolley_sleeve', (.58, .62, .84), .85)
    red = K.material('trolley_collar', (.75, .10, .08), .8)
    half = [(.075, .030), (.235, -.055), (.225, -.170), (.225, -.620), (0, -.625)]
    body = [*half, *[(-x, y) for x, y in half[-2::-1]], (-.055, .005), (0, -.012), (.055, .005)]
    a, b = -.023, -.017
    parts.append(K.extrude('shirt', body[::-1], a, b, cream))
    for s in (-1, 1):
        o = [(.150, -.010), (.240, -.056), (.330, -.440), (.270, -.460), (.226, -.180)]
        parts.append(K.extrude(f'sleeve_{s}', [(s*x, y) for x, y in (o[::-1] if s > 0 else o)], a-.001, b+.001, blue))
    ring = [(-.078, .034), (-.055, .005), (0, -.012), (.055, .005), (.078, .034), (.060, -.008), (0, -.030), (-.060, -.008)]
    parts.append(K.extrude('collar', ring[::-1], a-.0015, b+.0015, red))
    return parts, joints


# ---- small table and thin cloth (HiFi-UMI-2K spread_the_tablecloth__0225_583)
TOP, TOP_Z = (.73, .65), .72


@K.model
def trolley_table():
    """White plastic table, .73 x .65 by where the gloves held its edges, corners round; its height is guessed."""
    white, grey = K.material('trolley_top', (.88, .89, .90), .45), K.material('trolley_legs', (.55, .56, .58), .5, .3)
    x, y = TOP[0]/2, TOP[1]/2
    top = K.extrude('top', K.rounded_rect((-x, -y), (x, y), .035), TOP_Z-.030, TOP_Z, white, .003, 2)
    return [top]+[K.box(f'leg_{i}', (a*(x-.09)-.015, b*(y-.09)-.015, 0), (a*(x-.09)+.015, b*(y-.09)+.015, TOP_Z-.031), grey) for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]


# ---- trumpet with an empty first valve casing, and its valve (YouTube nTpZ0CgPCB0, CC BY). Scale: the piston is 17.0 mm thick (standard part), everything else from full-size frames at 94 to 104 s, +- .5 mm.
# Heights from the valve's shoulder (top of the piston) when it is seated: rim of the casing 31.5, ledge 3.5 (28 below the rim), floor of the groove 0, end of the piston -53.
BORE, WIDE, RIM, LEDGE, GROOVE, SEAT = .0085+.000101, .0091, .0315, .0035, 25., .098     # bore: .075 mm of air all round (its 40 corners lie .026 further out than its flats); really about .03


@K.model
def trumpet_valve():
    """Trumpet valve, origin in the middle of its shoulder, z up: piston with ports, spring barrel with a slot, white guide on a spring (it slides up in the slot), cap, stem, finger button. The guide looks to -y."""
    monel, brass = K.material('trolley_monel', (.36, .36, .35), .45, .7), K.material('trolley_brass', (.55, .42, .18), .4, .8)
    silver, pearl = K.material('trolley_silver', (.50, .48, .44), .35, .8), K.material('trolley_pearl', (.75, .73, .64), .3)
    wire, white = K.material('trolley_wire', (.30, .28, .25), .4, .8), K.material('trolley_guide', (.85, .90, .90), .5)
    dark = K.material('trolley_port', (.02, .05, .05), .7)
    piston = K.revolve('piston', [(0, -.053), (.0079, -.053), (.0085, -.0524), (.0085, -.0004), (.0081, 0), (0, 0)], monel, 40)
    for a, z in ((-5, -.033), (-80, -.013), (100, -.022)):                # the ports, as shallow hollows
        K.cut(piston, K.move(K.move(K.revolve(f'port{a}', [(0, .0045), (.0057, .0045), (.0057, .012), (0, .012)], dark, 12), (0, 0, 0), (90, 0, 0)),
                             (0, 0, z), (0, 0, a)))
    barrel = K.revolve('barrel', [(.0066, -.001), (.0075, -.001), (.0075, .034), (.0066, .034)], brass, 48)
    K.cut(barrel, K.box('slot', (-.0023, -.009, .0002), (.0023, -.004, .026), dark))
    K.cut(barrel, K.move(K.revolve('key', [(0, .004), (.0030, .004), (.0030, .009), (0, .009)], dark, 20), (0, 0, .026), (90, 0, 0)))
    n = 9*14
    spring = K.sweep('spring', [(.0050*cos(2*pi*i/14), .0050*sin(2*pi*i/14), .0045+.029*i/n) for i in range(n+1)], K.circle(.0005, 6), wire, (0, 0, 1))
    arc = [(x, -(.00895**2-x*x)**.5) for x in (-.00195, -.0013, -.00065, 0, .00065, .0013, .00195)]      # round outside, .12 of air to the wall above the ledge: a flat box jammed there with its corners
    guide = K.extrude('guide', [(-.00195, -.0052), *arc, (.00195, -.0052)], .0, .0030, white, .0002, 1)
    cap = K.revolve('cap', [(.0092, .0320), (.0104, .0320), (.0104, .0332), (.0112, .0342), (.0118, .0360), (.0118, .0395),
                            (.0108, .0418), (.0060, .0430), (0, .0430), (0, .0341), (.0092, .0341)], silver, 48)
    stem = K.revolve('stem', [(0, .0425), (.0030, .0425), (.0030, .0560), (0, .0560)], silver, 24)
    button = K.revolve('button',
                       [(0, .0554), (.0080, .0554), (.0089, .0564), (.0090, .0590), (.0089, .0618), (.0084, .0636), (.0070, .0642), (0, .0644)],
                       silver, 48)
    face = K.revolve('face', [(0, .0640), (.0066, .0640), (.0062, .0647), (0, .0650)], pearl, 32)
    return [piston, barrel, spring, cap, stem, button, face, guide], dict(guide=dict(joint='slide', axis=[0., 0., 1.], limits=[0., .022], q0=0.))


@K.model
def trumpet():
    """The middle of a trumpet, upright and fixed on a wooden stand. The empty casing stands at the origin, its valve's shoulder comes to z = SEAT; the two others follow towards +x every 25 mm. The groove looks GROOVE degrees to the right of -y."""
    silver, brass = K.material('trolley_silver', (.50, .48, .44), .35, .8), K.material('trolley_inside', (.42, .34, .20), .45, .8)
    wood, felt = K.material('trolley_wood', (.52, .36, .20), .6), K.material('trolley_felt', (.05, .05, .06), .9)
    pearl = K.material('trolley_pearl', (.75, .73, .64), .3)
    s = SEAT
    out = [(.0109, -.064), (.0109, .016), (.0100, .0165),
           *[q for k in range(4) for q in ((.0098, .0180+.003*k), (.0101, .0195+.003*k))], (.0098, RIM-.0006), (.0096, RIM)]
    case = K.revolve('case', [(r, z+s) for r, z in out]+[(WIDE+.0003, RIM+s), (WIDE, RIM-.0004+s), (WIDE, LEDGE+s),
            (BORE+.0002, LEDGE+s), (BORE, LEDGE-.0002+s), (BORE, -.061+s), (.004, -.061+s), (.004, -.064+s)], brass, 40)
    K.paint(case, silver, lambda p, n: p[0]**2+p[1]**2 > .0095**2)
    groove = K.move(K.box('groove', (-.0021, -WIDE-.00002, 0), (.0021, -.0060, LEDGE+.002), brass), (0, 0, s), (0, 0, GROOVE))
    K.cut(case, groove)
    parts = [case]
    for i, x in ((2, .025), (3, .050)):
        body = K.revolve(f'case{i}', [(0, -.064), (.0109, -.064), (.0109, .030), (0, .030)], silver, 48)
        cap = K.revolve(f'cap{i}', [(0, .0300), (.0104, .0300), (.0104, .0332), (.0112, .0342), (.0118, .0360),
                                    (.0118, .0395), (.0108, .0418), (.0060, .0430), (0, .0430)], silver, 48)
        stem = K.revolve(f'stem{i}', [(0, .0425), (.0030, .0425), (.0030, .0560), (0, .0560)], silver, 24)
        button = K.revolve(f'button{i}',
                           [(0, .0554), (.0080, .0554), (.0089, .0564), (.0090, .0590), (.0089, .0618), (.0084, .0636), (.0070, .0642), (0, .0644)],
                           silver, 48)
        face = K.revolve(f'face{i}', [(0, .0640), (.0066, .0640), (.0062, .0647), (0, .0650)], pearl, 32)
        parts += [K.move(ob, (x, 0, s)) for ob in (body, cap, stem, button, face)]
    tube = lambda name, r, pts: K.sweep(name, K.smooth(pts, 5), K.circle(r, 20), silver, (0, 1, 0))
    parts.append(tube('lead', .0058, [(-.17, -.0205, s+.006), (-.05, -.0205, s+.006), (.05, -.0205, s+.006), (.17, -.0205, s+.006)]))
    parts.append(tube('bell', .0075, [(-.17, .0205, s+.014), (-.05, .0205, s+.014), (.05, .0205, s+.014), (.17, .0205, s+.014)]))
    for i, x in enumerate((-.085, .125)):
        parts.append(K.box(f'post{i}', (x-.010, -.034, .0145), (x+.010, .034, s-.002), wood, .002, 2))
        parts.append(K.box(f'pad{i}', (x-.008, -.032, s-.003), (x+.008, .032, s+.0045), felt))
    parts.append(K.box('base', (-.16, -.06, 0), (.18, .06, .015), wood, .003, 2))
    return parts


# ---- six clear blue bottles and a carton on a slanted stand (Xense/pack_6_cosmetic_bottles_into_carton, Apache-2.0)
W_IN, L_IN, DEEP, WALL, LEAN = .109, .165, .140, .003, 30.          # the carton inside, its board, how far it leans towards the arm


@K.model
def square_bottle():
    """Square bottle with round corners, narrower at its foot: 40 at the foot, 53 at the shoulder 85 to 92 mm up, 128 high in all; red cap of 25. Full of water. Origin in the middle of its foot."""
    blue, red = K.material('trolley_blue', (.35, .55, .78), .08, clear=.55), K.material('trolley_red', (.72, .10, .16), .35)
    def ring(w, z, r):
        w = w/2
        return [(x, y, z) for x, y in K.rounded_rect((-w, -w), (w, w), r, 5)]
    rows = [(.036, 0, .010), (.040, .002, .012), (.0433, .025, .013), (.0466, .050, .014), (.0500, .072, .015),
            (.0526, .085, .016), (.0530, .089, .016), (.0520, .0925, .016), (.0440, .0965, .016), (.0300, .0995, .0145)]
    body = K.loft('body', [ring(*q) for q in rows], blue)
    neck = K.revolve('neck', [(0, .0990), (.0105, .0990), (.0105, .1075), (0, .1075)], blue, 32)
    cap = K.revolve('cap',
                    [(0, .1070), (.0120, .1070), (.0125, .1078), *[(.0125, .1078+.0045*k) for k in range(1, 4)], (.0123, .1260), (.0112, .1276), (0, .1280)],
                    red, 40)
    return [body, neck, cap]


@K.model
def brown_carton():
    """Open carton of brown board, fixed on a stand of aluminium bars. Origin: the middle of its inner floor, the opening along +z, its low side towards -y (the scene leans it). Four flaps on creases, standing open."""
    card, inside = K.material('trolley_card', (.50, .34, .19), .85), K.material('trolley_card_in', (.36, .24, .13), .9)
    alu = K.material('trolley_alu', (.62, .63, .64), .4, .7)
    x, y, w = W_IN/2, L_IN/2, WALL
    parts = [K.box('floor', (-x-w, -y-w, -w), (x+w, y+w, 0), card), K.box('left', (-x-w, -y, 0), (-x, y, DEEP), card),
             K.box('right', (x, -y, 0), (x+w, y, DEEP), card),
             K.box('front', (-x-w, -y-w, 0), (x+w, -y, DEEP), card), K.box('back', (-x-w, y, 0), (x+w, y+w, DEEP), card)]
    for ob in parts:
        K.paint(ob, inside, lambda p, n: abs(p[0]) < x+.0005 and abs(p[1]) < y+.0005 and p[2] > -.0005)
    joints = {}
    for name, at, turn, wide in (('flap_right', (x+w/2, 0), 0, L_IN), ('flap_back', (0, y+w/2), 90, W_IN),
                                 ('flap_left', (-x-w/2, 0), 180, L_IN), ('flap_front', (0, -y-w/2), 270, W_IN)):
        f = K.box(name, (-w/2, -wide/2+.002, .0015), (w/2, wide/2-.002, .054), card)              # upright; folds outwards about its own -y ... +y edge
        c, s = cos(turn*pi/180), sin(turn*pi/180)
        K.move(f, rot=(0, 0, turn))
        f.location = (*at, DEEP)
        parts.append(f)
        joints[name] = dict(joint='hinge', axis=[-s, c, 0.], limits=[-.35, 2.97], angle=58.)
    for i, sx in enumerate((-1, 1)):
        parts.append(K.box(f'rail{i}', (sx*.040-.015, -y-.004, -.0345), (sx*.040+.015, y+.004, -w-.0003), alu, .002, 1))
    return parts, joints


@K.model
def aluminium_stand():
    """Two slanted frames of aluminium bars that carry the carton. Origin on the table under the middle of the carton's inner floor, which is .165 above it."""
    alu, dark = K.material('trolley_alu', (.62, .63, .64), .4, .7), K.material('trolley_slot', (.12, .12, .13), .6)
    c, s = cos(LEAN*pi/180), sin(LEAN*pi/180)
    low = lambda y: .165+y*s/c-.0355/c-.0003             # under the carton's rails
    parts = []
    for i, sx in enumerate((-1, 1)):
        x = sx*.040
        for k, (y0, y1) in enumerate(((-.055, -.025), (.065, .095))):
            parts.append(K.extrude(f'leg{i}{k}', [(y0, .0301), (y1, .0301), (y1, low(y1)), (y0, low(y0))], x-.015, x+.015, alu, axes='yzx'))
        parts.append(K.box(f'foot{i}', (x-.015, -.10, 0), (x+.015, .13, .030), alu))
    return parts


# ---- preserving jar with a hinged glass lid (HD-EPIC P02-20240211-120927, 2616 to 2621.5 s; only watched, nothing of the film is in here)
@K.model
def preserve_jar():
    """Jar of 95 mm with jam, its glass lid open on the wire hinge and lying upside down beside it: rim 72, raised middle 54 wide and 3.4 high with a rounded edge. Origin: on the table under the middle of the open lid;
    the jar stands at x = .082. Sizes from the width of a finger in the film, +- 8 %; the wire is drawn as far as it carries something."""
    glass, jam, wire = K.material('trolley_glass', (.90, .97, .95), .06, clear=.93), K.material('trolley_jam', (.55, .10, .07), .35), K.material('trolley_wire', (.66, .66, .65), .25, .85)
    m = lambda q: [(x/1000, z/1000) for x, z in q]
    X = .082
    at = lambda ob: K.move(ob, (X, 0, 0))
    parts = [at(K.revolve('jar', m([(0, 0), (35, 0), (39, 4), (39, 73), (33.5, 83), (33.5, 88), (36, 89.5), (36, 95), (29.5, 95), (29.5, 82), (36, 72), (36, 5), (0, 5)]), glass, 64)),
             at(K.revolve('jam', m([(0, 5.2), (35.7, 5.2), (35.7, 71.8), (29.2, 81.8), (0, 81.8)]), jam, 48)),
             at(K.revolve('band', m([(33.6, 84.5), (35.4, 84.5), (35.4, 86.5), (33.6, 86.5)]), wire, 48))]
    pin = K.revolve('pin', m([(0, -17), (1.3, -17), (1.3, 17), (0, 17)]), wire, 16)
    parts.append(K.move(pin, (.041, 0, .0945), (90, 0, 0)))
    for s in (-1, 1):
        parts.append(K.box(f'arm{s}', (.0400, s*.0155-.0011, .0845), (.0475, s*.0155+.0011, .0945), wire))
        parts.append(K.box(f'clip{s}', (X+.0345, s*.012-.0011, .050), (X+.0425, s*.012+.0011, .0865), wire))
    parts.append(K.box('clasp', (X+.0403, -.0131, .0478), (X+.0425, .0131, .0500), wire))
    lid = K.revolve('disc', m([(0, -7.8), (34, -7.8), (36, -6), (36, 0), (27, 0), (27, 2.6), (26.2, 3.4), (0, 3.4)]), glass, 56)
    ears = [K.box(f'ear{s}', (.034, s*.010-.0025, -.0045), (.0395, s*.010+.0025, -.0005), glass) for s in (-1, 1)]
    cover = K.group('lid', [K.move(q, (-.041, 0, 0)) for q in (lid, *ears)])
    cover.location = (.041, 0, .095)
    return [*parts, cover], dict(lid=dict(joint='hinge', axis=[0., 1., 0.], limits=[-.5, pi], q0=0.))


@K.model
def lid_rest():
    """Block of wood of 46 x 52 x 87 under the open lid: it does what the other hand does in the film."""
    return [K.box('block', (-.023, -.026, 0), (.023, .026, .0870), K.material('trolley_beech', (.62, .46, .30), .6), .002, 2)]


# ---- quick-change tool post of a lathe, 40 teeth (PeerTube a2LhkWxg6TDunijHNKd5eV, 40 to 60 s; only watched, nothing of the film is in here). Millimetres; origin on the post's axis, holder towards +x.
def _polar(r, a):
    return (r*cos(a*pi/180)/1000, r*sin(a*pi/180)/1000)


def _lathe_metals():
    return K.material('trolley_lathe_dark', (.13, .13, .135), .38, .7), K.material('trolley_lathe_bright', (.60, .60, .60),
                      .3, .9), K.material('trolley_lathe_black', (.05, .05, .055), .45, .4)


@K.model
def lathe_slide():
    """Upper slide of a lathe, 60 high, with two T-slots open at its front end (+x): neck 12, below its 8 thick lips 20 wide and 9 high; a round well at the end of each. Origin on its top, over the middle of the first slot; the second lies at y = 40. Widths read off full-size frames, the depth is a guess."""
    dark, bright, black = _lathe_metals()
    m = lambda q: [(r/1000, z/1000) for r, z in q]
    slide = K.box('slide', (-.200, -.052, -.026), (.050, .072, 0), dark, .0012, 2)
    for i, y in enumerate((0, .040)):
        K.cut(slide, K.box(f'neck{i}', (-.140, y-.006, -.012), (.06, y+.006, .01), dark))
        K.cut(slide, K.box(f'under{i}', (-.140, y-.010, -.017), (.06, y+.010, -.008), black))
        K.cut(slide, K.move(K.revolve(f'well{i}', m([(0, -17), (14, -17), (14, 10), (0, 10)]), black, 32), (-.140, y, 0)))
    return lathe.slide(slide)


@K.model
def lathe_turret():
    """The toothed post: 80 across the teeth, 65 high, teeth 2 deep, 9 degrees each, a collar of 34 on top. Its bolt hangs loose in it, 17 up and down, held by its nut: a foot of 28 x 18 x 5 below, which goes into a T-slot. Origin at the middle of the underside, foot along x. Sizes against the holder's stamped length of 75, +- 7 %."""
    dark, bright, black = _lathe_metals()
    def ring(z, most=99.):
        out = []
        for k in range(40):
            for d, r in ((-3.24, 38.), (-1.576, 40.), (1.576, 40.), (3.24, 38.)):
                rr = min(r, most)
                out.append((*_polar(rr, 9*k+(d if r < 39 or rr == r else np.sign(d)*(1.576+(40-rr)*.832))), z/1000))
        return out
    m = lambda q: [(r/1000, z/1000) for r, z in q]
    post = K.loft('post', [ring(0), ring(30), ring(30.01, 37.8), ring(33, 37.8), ring(33.01), ring(64.4), ring(65, 39.4)], bright)
    K.cut(post, K.revolve('pocket', m([(0, -5), (17.5, -5), (17.5, 18), (0, 18)]), black, 40))
    collar = K.revolve('collar', m([(0, 64.5), (17, 64.5), (17, 73.5), (16.5, 74), (0, 74)]), bright, 48)
    hole = K.move(K.revolve('hole', m([(0, 64.8), (3.6, 64.8), (3.6, 65.1), (0, 65.1)]), black, 24), (.026, .004, 0))
    q = .0005                                            # the nut stands this far above the collar in the model's own position
    bolt = K.group('bolt', [K.box('foot', (-.014, -.009, -.016+q), (.014, .009, -.011+q), dark, .0008, 1),
                            K.revolve('neck', m([(0, -12), (5, -12), (5, 17.5), (0, 17.5)]), dark, 24),
                            K.extrude('nut', [_polar(13, 60*k+10) for k in range(6)], .074+q, .087, dark, .0008, 1),
                            K.revolve('stud', m([(0, 86.5), (6, 86.5), (6, 89.4), (5.4, 90), (0, 90)]), dark, 24)])
    return lathe.turret(post, collar, hole, bolt), dict(bolt=dict(joint='slide', axis=[0., 0., 1.], limits=[-q, .0168], q0=.0156))


@K.model
def lathe_clamp():
    """The clamp round the post, loose: a band of 3, open towards +x, 1.5 of air to the teeth, a rod of 6 with a round head at each end (46 from the axis, 42 degrees to each side), the eccentric's knob at the back. Origin on the slide."""
    dark, bright, black = _lathe_metals()
    a = [40.5+4.5*k for k in range(21)]                  # 40.5 .. 130.5
    outer = [_polar(44.4, q) for q in a]
    lug = [(-.052+.011*cos(q*pi/180), .011*sin(q*pi/180)) for q in range(110, 251, 14)]
    full = outer+lug+[_polar(44.4, 360-q) for q in reversed(a)]
    inner = [_polar(41.5, q) for q in np.arange(319.5, 40.4, -4.5)]
    m = lambda q: [(r/1000, z/1000) for r, z in q]
    parts = [K.extrude('band', full+inner, .0005, .058, black)]
    for i, q in enumerate((42, -42)):
        x, y = _polar(46, q)
        parts.append(K.move(K.revolve(f'rod{i}',
                m([(0, .5), (3, .5), (3, 68), (2.7, 69.3), (1.9, 70.4), (.9, 71), (0, 71.1)]), black, 28), (x, y, 0)))
    parts.append(K.move(K.revolve('knob', m([(0, 57), (8.5, 57), (8.5, 77), (7.5, 78), (5, 78), (5, 76.5), (0, 76.5)]), black, 40), (-.052, 0, 0)))
    parts.append(K.move(K.revolve('dot', m([(0, 76.4), (3, 76.4), (3, 77), (0, 77)]), K.material('trolley_gold', (.75, .58, .22), .35, .6), 20),
                        (-.052, 0, 0)))
    return lathe.clamp(parts)


@K.model
def tool_post_holder():
    """Tool holder, 75 long and 60 high, without a tool: toothed hollow at its back, beside it on each side an upright bore of 7, open to the back, for the clamp's rods. The foot of its height screw lies on the post when it is down. Origin on the post's axis, at its bottom."""
    dark, bright, black = _lathe_metals()
    H = .060
    def loop(z, o):
        half = [(70., 37.5)]
        half += [(1000*x, 1000*y) for x, y in (_polar(44.9, q) for q in (56.63, 53, 49.5, 46.2))]
        cx, cy = 46*cos(42*pi/180), 46*sin(42*pi/180)
        half += [(cx+3.5*cos(q*pi/180), cy+3.5*sin(q*pi/180)) for q in np.linspace(42+90+18.3, 42-90-18.3, 17)[1:-1]]
        half.append(tuple(1000*q for q in _polar(44.9, 37.8)))
        t = [(37.8, 40.4), (36-1.584, 40.4), (36-3.32, 38.3)]
        for k in (27, 18, 9): t += [(k+3.32, 38.3), (k+1.584, 40.4), (k-1.584, 40.4), (k-3.32, 38.3)]
        t += [(3.32, 38.3), (1.584, 40.4)]
        half += [tuple(1000*q for q in _polar(r+o, d)) for d, r in t]
        return [(x/1000, y/1000, z) for x, y in half+[(x, -y) for x, y in reversed(half)]]
    body = K.loft('body', [loop(0, .5), loop(.0005, 0), loop(H, 0)], dark)
    K.cut(body, K.box('slot', (.046, -.05, .013), (.080, .05, .033), black))
    parts = [body]
    for i, (x, y) in enumerate(((.061, .026), (.061, -.002), (.061, -.028))):
        q = [(x+.0062*cos(b*pi/180)*1.2, y+.0062*sin(b*pi/180)*1.2) for b in (45, 135, 225,
              315)]
        p = [(x+.0035*cos(b*pi/180), y+.0035*sin(b*pi/180)) for b in (45, 135, 225, 315)]
        parts.append(K.loft(f'screw{i}', [[(*c, .0325) for c in q], [(*c, H+.009) for c in q], [(*c, H+.0125) for c in p]], bright))
    foot = K.extrude('foot',
                     [(.026, -.020), (.036, -.022), (.052, -.002), (.052, .012), (.040, .012), (.036, -.004), (.026, -.008)],
                     H, H+.007, black, .0008, 1)
    parts.append(foot)
    parts.append(K.move(lathe.adjustment_head('nut',
            [(0, .0665), (.0078, .0665), (.0078, .0745), (.0066, .0755), (.0035, .0755), (.0035, .0790), (.0028, .0797), (0, .0797)],
            black), (.045, .005, 0)))
    parts.append(K.move(lathe.adjustment_head('slotted', [(0, .0665), (.0045, .0665), (.0045, .0690), (0, .0690)], bright), (.031, -.0145, 0)))
    return lathe.holder(parts)


@K.model
def steel_bench():
    """Steel bench of 1.30 x .70, its top at z = 0; .74 high."""
    top, leg = K.material('steel_bench', (.23, .27, .24), .6, .1), K.material('trolley_bench_leg', (.12, .16, .15), .6)
    return [K.box('top', (-.65, -.35, -.030), (.65, .35, 0), top, .003, 2)]+[K.box(f'leg{i}{j}', (x-.025, y-.025, -.7398),
                  (x+.025, y+.025, -.0295), leg) for i, x in enumerate((-.60, .60)) for j, y in enumerate((-.30, .30))]


# ---- small moka pot, unscrewed (EPIC-KITCHENS P22_14, 118 to 138 s, CC BY-NC; only watched, nothing of the film is in here). Eight-sided, 62 across the flats at the foot. Proportions from the film, the size from the hand, +- 10 %; pitch and depth of the thread are guesses.
MOKA_RIM, MOKA_PLATE = .062, .0015                       # height of the kettle's rim; thickness of the funnel's edge, which lies on it


def _eight(half, z, turn=22.5):
    return [(half/cos(pi/8)*cos((45*k+turn)*pi/180), half/cos(pi/8)*sin((45*k+turn)*pi/180), z) for k in range(8)]


def _moka_metals():
    return K.material('trolley_moka', (.72, .72, .73), .32, .85), K.material('trolley_moka_neck', (.62, .62, .63), .3,
                      .9), K.material('trolley_bakelite', (.035, .035, .04), .35)


@K.model
def moka_kettle():
    """Lower part: kettle with its neck of 47 and an outside thread, 4 mm a turn. Origin in the middle of its underside, a flat towards +y, the safety valve at +x."""
    from models.threads import ridge
    alu, neck, black = _moka_metals()
    m = lambda q: [(r/1000, z/1000) for r, z in q]
    body = K.loft('body', [_eight(.0300, 0), _eight(.0310, .0015), _eight(.0292, .046), _eight(.0255, .0515)], alu)
    K.cut(body, K.revolve('inside', m([(0, 4), (26, 4), (24.5, 44), (20.5, 50), (20.5, 60), (0, 60)]), neck, 48))
    collar = K.revolve('neck', m([(20.5, 49.5), (23.5, 49.5), (23.5, 61.6), (23.1, 62), (20.9, 62), (20.5, 61.6)]), neck, 96)
    valve = K.move(K.revolve('valve', m([(0, -3), (4.5, -3), (4.5, 3), (2.6, 3.6), (2.6, 6), (0, 6)]), neck, 20), (.0305, 0, .032), (0, 90, 0))
    return [body, collar, valve, ridge('thread', .0235, .0014, .0022, .004, 1.75, 0., MOKA_RIM+MOKA_PLATE-.010, neck, face=MOKA_RIM)]


@K.model
def moka_funnel():
    """The funnel with its coffee (a solid disc): a basket of 40 with an edge of 46.4, a tube of 8 below. Origin in the middle of the underside of its edge."""
    alu, neck, black = _moka_metals()
    m = lambda q: [(r/1000, z/1000) for r, z in q]
    bowl = K.revolve('bowl',
                     m([(0, -48), (4, -48), (4, -24), (19.4, -16), (19.9, -15.4), (19.9, 0), (23.2, 0), (23.2, 1.5), (18.9, 1.5), (18.9, -15), (0, -15)]),
                     alu, 72)
    coffee = K.revolve('coffee', m([(0, -15.2), (18.8, -15.2), (18.8, 0), (18, .4), (0, .8)]), K.material('trolley_coffee', (.09, .05, .03), .95), 48)
    return [bowl, coffee]


@K.model
def moka_pot():
    """Upper part: collar with an inside thread and its .6 mm rubber gasket ring, eight-sided can that widens to 66, spout at -x, black handle at +x, lid (shut and fast) with its knob. Origin in the middle of the underside of its rubber gasket, which lies on the funnel's edge."""
    from models.threads import ridge
    alu, neck, black = _moka_metals()
    gasket_mat = K.material('trolley_moka_gasket', (.90, .89, .84), .7)
    m = lambda q: [(r/1000, z/1000) for r, z in q]
    r = 23.5+1.9
    collar = K.revolve('collar', m([(r, -11.5), (27.6, -11.5), (28.2, -10.5), (28.2, 2), (26, 5), (0, 5), (0, .6), (r, .6)]), neck, 96)
    gasket = K.revolve('gasket', m([(19.5, 0), (24.5, 0), (24.5, .62), (19.5, .62)]), gasket_mat, 96)
    can = K.loft('can', [_eight(.0245, .004), _eight(.0330, .058), _eight(.0326, .0590)], alu)
    lid = K.loft('lid', [_eight(.0325, .0588), _eight(.0325, .0606), _eight(.006, .0665), _eight(.005, .0668)], alu)
    knob = K.revolve('knob', m([(0, 66), (3.5, 66), (3.5, 69), (6.5, 71), (6.5, 77), (5, 79), (0, 79)]), black, 28)
    spout = K.loft('spout', [[(-.024, -.002, .030), (-.024, .002, .030), (-.0285, .002, .030), (-.0285, -.002, .030)],
                             [(-.024, -.012, .058), (-.024, .012, .058), (-.043, .0025, .058), (-.043, -.0025, .058)]], alu)
    handle = K.sweep('handle',
                     K.smooth([(.030, 0, .054), (.045, 0, .055), (.058, 0, .049), (.060, 0, .034), (.056, 0, .016), (.053, 0, .008)], 5),
                     [(-.0035, -.006), (.0035, -.006), (.0035, .006), (-.0035, .006)], black, (0, 0, 1))
    return [collar, gasket, can, lid, knob, spout, handle, ridge('thread', r/1000, -.0014, .0022, .004, 1.75, 0., -.010, neck)]


# ---- memory modules on a mainboard (HoloAssist R129-25Aug-RAM): standard module 133.35 x 31.25 x 1.27, four slots 9.5 apart, the board's upper face is z = 0
DIMM_Z, DIMM_PITCH = .0061, .0095


@K.model
def dimm(chips=1, rgb=(.04, .25, .085)):
    """A memory module: 133.35 x 31.25 x 1.27, eight chips on its +y side, notches for the latches 12 to 15.5 above its lower edge. Origin in the middle of the lower edge."""
    green, chip = K.material('trolley_pcb', rgb, .4), K.material('trolley_chip', (.025, .024, .025), .5)
    white = K.material('trolley_label2', (.82, .82, .80), .6)
    pcb = K.box('pcb', (-.066675, -.000635, 0), (.066675, .000635, .03125), green)
    for s in (-1, 1):
        K.cut(pcb, K.box('notch', (s*.066-.0018, -.001, .012), (s*.066+.0018, .001, .0155), green))
    K.bisect(pcb, (-.066675, -.000635, 0), (.066675, .000635, .03125), (.004, .00127, .0039))
    K.bisect(pcb, (-.066675, -.000635, .02825), (.066675, .000635, .03125), (.002, .00127, .00075))      # finer where the fingers pinch it
    K.paint(pcb, K.material('trolley_fingers', (.93, .65, .16), .3, .6), lambda p, n: p.z < .0039)
    parts = [pcb]
    for x in (-54, -40, -26, -12, 12, 26, 40, 54):
        parts.append(K.box('chip', ((x-5)/1000, .0006, .010), ((x+5)/1000, .00175, .023), chip, .0002, 1))
    parts.append(K.box('sticker', (-.020, -.00072, .012), (.022, -.0006, .027), white))
    return parts


@K.model
def dimm_board():
    """Mainboard in its open case with four memory slots, the slots along x. Slot 0 is at y = 0 beside the fan of the processor's cooler (+y), slots 1 to 3 follow towards -y, the drive cage stands beyond them.
    Each slot has a latch at both ends (`a0`...: near end, -x; `b0`...: far end, +x) on a pin 4 above the board, under the module's end: so pulling at the module does not open its hook. Its toe lies under the module and lifts it 3 when the latch is pressed down outwards.
    The latch's outline and the height of cooler and cage are guesses from the film."""
    pcb, black = K.material('trolley_board', (.03, .07, .13), .5), K.material('trolley_slot', (.03, .03, .035), .5)
    ivory, white = K.material('trolley_slot2', (.80, .79, .72), .5), K.material('trolley_latch', (.88, .87, .82), .45)
    steel, brass = K.material('trolley_case', (.60, .61, .62), .35, .8), K.material('trolley_sink', (.80, .74, .62), .35, .7)
    fan, gold = K.material('trolley_fan', (.025, .025, .028), .5), K.material('trolley_can', (.70, .71, .72), .3, .8)
    b = lambda n, lo, hi, m, r=0: K.box(n, np.array(lo)/1000, np.array(hi)/1000, m, r/1000, 2)
    parts = [b('board', (-150, -72, -1.6), (105, 160, 0), pcb), b('floor', (-190, -230, -9), (165, 215, -7.5), steel)]
    parts += [b('back', (163, -230, -9), (165, 215, 60), steel), b('sink', (-46, 43, 3), (50, 105, 100), brass, 1),
              b('foot', (-46, 18, 0), (50, 105, 3), fan)]
    frame = b('fan', (-46, 18, 3), (50, 43, 98), fan, 1.5)
    K.cut(frame, K.move(K.revolve('hole', [(0, -.02), (.044, -.02), (.044, .002), (0, .002)], fan, 48), (.002, .020, .0505), (90, 0, 0)))
    hub = K.move(K.revolve('hub', [(0, 0), (.017, 0), (.017, .020), (0, .020)], fan, 32), (.002, .041, .0505), (90, 0, 0))
    parts += [frame, hub]
    for i in range(7):
        a = 2*pi*i/7
        ring = [(.016, a), (.043, a-.05), (.043, a+.55), (.016, a+.45)]
        parts.append(K.extrude('blade', [(.002+q*cos(w), .0505+q*sin(w)) for q, w in ring], .030, .032, fan, axes='xzy'))
    cage = b('cage', (-10, -200, -7), (160, -80, 112), steel, 1)
    for z in (18, 48, 78):
        K.cut(cage, b('bay', (-12, -190, z), (120, -78, z+22), steel))
        parts.append(b('disk', (0, -188, z+1), (118, -90, z+20), fan, 1))
    parts.append(cage)
    joints = {}
    for i in range(4):
        y, m = -9.5*i, (black, ivory)[i % 2]
        parts.append(b('base', (-62, y-3.3, 0), (62, y+3.3, 3), m))
        for s in (-1, 1):
            parts += [b('rest', *zip(*[sorted((s*51.5, s*55.5)), (y-2, y+2), (3, 6.1)]), m),
                      b('wall', *zip(*[(-62, 62), sorted((y+s*2.3, y+s*3.3)), (3, 13)]), m),
                      b('lip', *zip(*[(-62, 62), sorted((y+s*.8, y+s*2.3)), (9.9, 13)]), m)]
            for t in (-1, 1):
                parts.append(b('cheek', *zip(*[sorted((s*62, s*75)), sorted((y+t*2.7, y+t*3.3)), (0, 13)]), m))
        for s, name in ((-1, 'a'), (1, 'b')):
            out = [(-6.5, -1), (2, -1), (7, 4.5), (7, 14), (12, 20.5), (11, 22.8), (9.2, 22.8), (3.4, 17), (.2, 17),
                   (.2, 15.3), (3, 14.8), (3, 1.7), (-6.5, 1.7)]
            clip = K.extrude(f'{name}{i}', np.array(out)/1000, -.0024, .0024, white, axes='xzy')
            K.move(clip, rot=(0, 0, 90*(1-s)))
            clip.location = (.0645*s, y/1000, .004)
            parts.append(clip)
            joints[f'{name}{i}'] = dict(joint='hinge', axis=[0., float(s), 0.], limits=[0., .52], q0=0.)
    r = np.random.default_rng(3)
    for i in range(46):                                  # small parts of the board
        x, y = (r.uniform(-140, -88), r.uniform(-65, 150)) if i % 2 else (r.uniform(-80, 95), r.uniform(-66, -40))
        if i % 3:
            u, v = r.uniform(1, 3), r.uniform(1, 3)
            parts.append(b('smd', (x-u, y-v, 0), (x+u, y+v, 1.4), [white, fan, gold][i % 3]))
        else:
            parts.append(K.move(K.revolve('can', [(0, 0), (.003, 0), (.003, .0065), (.0025, .007), (0, .007)], gold, 20), (x/1000, y/1000, 0)))
    yellow, dark = K.material('trolley_wire1', (.85, .68, .08), .5), K.material('trolley_wire2', (.03, .03, .035), .5)
    for i in range(8):
        d, h = 2.6*(i % 4), 2.6*(i//4)
        parts.append(K.sweep('wire', K.smooth([(.118+d/1000, .20, .030+h/1000), (.120+d/1000, .10, .034+h/1000),
                (.122+d/1000, .02, .037+h/1000), (.126+d/1000, -.05, .032+h/1000),
                (.140+d/1000, -.075, .020+h/1000)], 6), [(.0012*cos(q*pi/4),
                .0012*sin(q*pi/4)) for q in range(8)], [yellow, dark][i % 3 > 0], (0, 0, 1)))
    return parts, joints


# ---- data logger "eLogUp" (HardwareX paper's film, OSF 96zv2, 10 to 258 s; only watched, nothing of the film is in here). Radio board and card board: Arduino MKR, 25 wide, two rows of 14 pins 2.54 apart, rows 20.32 apart (their drawing).
# White board, tube, lid by proportion to them, +- 8 %. Guesses: holes .9 wide with mouths of 1.3 for pins of .64, the four springing pins of a board (really 28 contacts in the holes spring), the tube's length, the lid's play .3.
PIN, ROW, PCB, SOCKET, LEG = 2.54, 10.16, 1.6, 8.5, 8.2      # mm: pitch, half the distance of the rows, board, height of a socket, pins below their board
BENT = (2, 11)                                               # the pins of a row that spring


def _mm(name, lo, hi, mat, r=0.):
    return K.box(name, [min(a, b)/1000 for a, b in zip(lo, hi)], [max(a, b)/1000 for a, b in zip(lo, hi)], mat, r/1000, 1)


def _three(x, y, a, z, turn=0.):
    """A regular triangle, `a` from its middle to its corners, one corner towards +x, or turned by so many radians."""
    return [((x+a*np.cos(q+turn))/1000, (y+a*np.sin(q+turn))/1000, z/1000) for q in 2*np.pi/3*np.arange(3)]


def _sockets(z, black):
    """Both rows of sockets on a board whose upper face is at z: a lid .6 thick with 14 holes over a hollow, as in real ones, whose contacts stand in the hollow. The holes have three sides, .49 from the middle (.60 at the mouth), and the
    corners of the pins point at their middles: play .13 to every side. So no two walls that a pin is close to face each other: with square holes the engine takes ten times finer steps while a plugged board moves."""
    parts, half = [], 14*PIN/2+.27
    for s in (-1, 1):
        c = _mm('strip', (-half, s*ROW-1.25, z-.2), (half, s*ROW+1.25, z+SOCKET), black)
        K.cut(c, K.group('holes', [K.loft('hole',
                [_three((i-6.5)*PIN, s*ROW, 2*a, z+SOCKET+v) for a, v in ((.49, -.9), (.49, -.6), (.60, 0), (.60, 1))],
                black) for i in range(14)]))
        K.cut(c, _mm('hollow', (-half+.3, s*ROW-1.05, z-1), (half-.3, s*ROW+1.05, z+SOCKET-.6), black))
        parts.append(c)
    return parts


def _pins(gold):
    """Two rows of 14 pins of .62 below z = 0, their ends taper to .3. The four at the corners are .05 longer: on a table the board stands on them alone, which is a tenth of the contacts.
    The third and the twelfth of each row are flat, bent inwards and spring (bodies `pa`, `pb`): they press on the inner wall of their holes and hold the board."""
    heights = lambda i: ((.17, -LEG-.05*(i in (0, 13))), (.36, -LEG+.6), (.36, .3))
    pin = lambda i, s: K.loft('pin', [_three((i-6.5)*PIN, s*ROW, a, z, np.pi/3) for a, z in heights(i)], gold)
    def flat(i, s):
        x = (i-6.5)*PIN
        ring = lambda x, w, lo, hi, z: [(a/1000, b/1000, z/1000) for a, b in ((x-w, s*(ROW-lo)), (x+w, s*(ROW-lo)),
                (x+w, s*(ROW-hi)), (x-w, s*(ROW-hi)))][::s]
        return K.loft('pin', [ring(x+.08, .06, .16, .02, -LEG), ring(x+.12, .08, .24, .06, -LEG+.7),
                              ring(x+.28, .10, .64, .44, -LEG+3), ring(x+.28, .10, .64, .44, -.05)], gold)
    parts = [K.group('pins', [pin(i, s) for s in (-1, 1) for i in range(14) if i not in BENT])]+[K.group(n,
                     [flat(i, s) for i in BENT]) for n, s in (('pa', -1), ('pb', 1))]
    return parts, {n: dict(joint='slide', axis=[0., float(s), 0.], limits=[0., .0007], q0=0.) for n, s in (('pa', -1), ('pb', 1))}


def _mkr_metals():
    return (K.material('trolley_mkr', (.012, .055, .20), .45), K.material('trolley_strip', (.018, .018, .020), .5),
            K.material('trolley_pin', (.80, .62, .25), .3, .9), K.material('trolley_contact', (.55, .56, .58), .35, .8),
            K.material('trolley_can2', (.72, .73, .74), .3, .8), K.material('trolley_jst', (.86, .85, .80), .5),
            K.material('trolley_ic', (.022, .022, .025), .45))


def _mkr(x1, name):
    blue, black, gold, metal, can, jst, ic = _mkr_metals()
    pcb = K.extrude(name, [(a/1000, b/1000) for a, b in K.rounded_rect((-28.8, -12.5), (x1, 12.5), 2, 3)], 0, PCB/1000, blue)
    K.bisect(pcb, (-.0288, -.0125, 0), (x1/1000, .0125, 1), (.005, .005, 1))
    parts = _sockets(PCB, black)
    legs, joints = _pins(gold)
    parts += [pcb, *legs]
    return parts, joints


@K.model
def radio_board():
    """Arduino MKR WAN 1310: origin in the middle of its two rows of pins on the lower face, the end with the USB socket towards +x (38.8), the other end at -28.8."""
    blue, black, gold, metal, can, jst, ic = _mkr_metals()
    parts, joints = _mkr(38.8, 'radio')
    z = PCB
    parts += [_mm('can', (-16, -6.5, z), (-5, 6.5, z+2.2), can, .3), _mm('usb', (33.5, -4, z), (39.6, 4, z+2.7), can, .4),
              _mm('hole', (39.4, -3.2, z+.6), (39.7, 3.2, z+2.1), ic), _mm('jst', (20, 4.2, z), (28, 11, z+6), jst, .3),
              _mm('jst2', (27, -11.6, z), (33, -7, z+4), jst, .3),
              _mm('ic', (2, -5, z), (10, 3, z+.9), ic), _mm('ic', (-3, 1, z), (1, 6, z+.9), ic),
              _mm('ic', (13, -4, z), (17, 0, z+.8), ic), _mm('coil', (19, -6, z), (23, -2, z+1.6), black),
              _mm('plug', (-26.5, -8, z), (-23.5, -5, z+1.6), gold)]
    return parts, joints


@K.model
def card_board():
    """Arduino MKR MEM shield: like the radio board, but with the slot for a memory card at the +x end (35.8) and rows of holes between the sockets."""
    blue, black, gold, metal, can, jst, ic = _mkr_metals()
    parts, joints = _mkr(35.8, 'card')
    z, dot = PCB, K.material('trolley_dot', (.62, .55, .32), .4, .5)
    parts += [_mm('slot', (22, -7.5, z), (35.2, 6.5, z+1.5), can, .2),
              _mm('card', (32, -5.5, z+.3), (37.4, 5.0, z+1.1), ic), _mm('ic', (16.5, -4, z), (20.5, 2, z+.9), ic)]
    parts += [_mm('dot', (x-.7, y-.7, z), (x+.7, y+.7, z+.05),
                  dot) for x in [(i-6.5)*PIN for i in range(12)] for y in (-6.35, -3.81, -1.27, 1.27, 3.81, 6.35)]
    return parts, joints


@K.model
def white_board():
    """White carrier board, 104 x 58: origin in the middle of its two rows of sockets on the LOWER face; its free end with the logo at +x (49), at -x the round coin cell, a green terminal and the small clock board, plugged in, that stands over the corner."""
    blue, black, gold, metal, can, jst, ic = _mkr_metals()
    white, term = K.material('trolley_white', (.80, .82, .84), .4), K.material('trolley_term', (.02, .06, .42), .4)
    light, green = K.material('trolley_term2', (.03, .22, .55), .4), K.material('trolley_term3', (.05, .42, .20), .4)
    pcb = K.extrude('carrier', [(a/1000, b/1000) for a, b in K.rounded_rect((-55, -29), (49, 29), 5, 4)], 0, PCB/1000, white)
    K.bisect(pcb, (-.055, -.029, 0), (.049, .029, 1), (.004, .0058, 1))
    parts = _sockets(PCB, black)
    z = PCB
    parts.append(pcb)
    for s in (-1, 1):
        ob = _mm('terminal', (-26, s*21, z-.1), (46, s*29, z+10), term, .3)
        K.bisect(ob, (-.026, -1, z/1000), (.046, 1, z/1000+.010), (.0024, 1, .002))
        K.paint(ob, ic, lambda p, n, s=s: s*p.y > .0289 and .0036 < p.z < .0076 and round((1000*p.x+26)/2.4-.5) % 2 == 0)
        parts.append(ob)
        if s > 0: parts.append(_mm('terminal2', (-41, 21, z-.1), (-26.2, 29, z+10), light, .3))
        for i in range(14):
            x = -24.8+4.8*i
            parts.append(_mm('screw', (x-1.5, s*23.5, z+9.9), (x+1.5, s*26.5, z+10.05), can))
    parts += [_mm('terminal3', (-54, -20, z-.1), (-46.5, 14, z+9), green, .3),
              K.move(K.revolve('holder', [(0, 0), (.0115, 0), (.0115, .0030), (0, .0030)], ic, 32), (-.0335, .001, z/1000)),
              K.move(K.revolve('coin', [(0, .0025), (.0100, .0025), (.0100, .0052), (.0096, .0056), (0, .0056)], can, 40), (-.0335, .001, z/1000))]
    parts += [_mm('clock_socket', (-55, 16, z-.1), (-52, 29, z+8.5), black),
              _mm('clock', (-62, 13, z+8.5), (-45, 34, z+10), ic),
              _mm('clock_ic', (-58, 18, z+10), (-51, 24, z+11.5), black)]
    parts += [_mm('smd', (x-1.4, y-1, z), (x+1.4, y+1, z+1), ic if (x+y) % 2 else gold) for x, y in ((-12, 3), (-12, -4),
                  (0, 0), (8, 4), (8, -3), (14, 3), (14, -4), (43, 12), (43, 9))]
    ink = K.material('trolley_ink', (.15, .18, .25), .6)
    parts += [_mm('ink', (-21, s*7.4-.15, z), (21, s*7.4+.15, z+.03), ink) for s in (-1, 1)]+[_mm('logo', (41, -5, z), (46, 3, z+.03), ink)]
    return parts


@K.model
def logger_tube():
    """Dark green tube, open above: 118 outside, 112 inside, 141 high, 138 deep; a bead 16 below the rim. The yellow battery (50 x 80 x 8) stands fixed at its wall on the +x side."""
    green, inside = K.material('trolley_green', (.012, .12, .045), .35), None
    tube = K.revolve('tube', [(a/1000, b/1000) for a, b in [(0, .5), (54, .5), (57, 0), (59, 1), (59, 40), (59, 80),
                               (59, 122), (61.5, 123), (61.5, 125), (59, 126), (59, 130), (59, 135), (59, 139.5),
                               (57.8, 141), (56.7, 141), (56, 140.3), (56, 120), (56, 90), (56, 60), (56, 30), (56, 3),
                               (30, 3), (0, 3)]], green, 64)
    gold, label = K.material('trolley_kapton', (.75, .62, .03), .3, clear=.5), K.material('trolley_label3', (.80, .82, .84), .5)
    red = K.material('trolley_red', (.60, .02, .02), .5)
    return [tube, _mm('battery', (41, -25, 3), (49, 25, 83), gold, 1),
            _mm('sticker', (40.9, -19, 9), (41.1, 19, 74), label), _mm('plug', (40, 12, 83), (46, 19, 90), red)]


@K.model
def logger_lid():
    """The tube's lid: a floor 2.5 thick with a skirt 14 deep below (.3 play round the tube) and a rim that stands 9.5 above its sunk outer face. Origin at the lower face of the floor."""
    green, dark = K.material('trolley_green2', (.02, .22, .10), .35), K.material('trolley_sunk', (.012, .035, .020), .35)
    q = [(0, 0), (30, 0), (59.3, 0), (59.3, -5), (59.3, -9), (59.3, -12.5), (60.3, -13.7), (61.5, -14), (62.6, -13.7),
         (63, -13), (63, -5), (63, 3), (63, 7), (63, 11.5), (62.5, 12), (59.8, 12), (59.3, 11.5), (59.3, 7), (59.3, 2.5),
         (30, 2.5), (0, 2.5)]
    ob = K.revolve('lid', [(a/1000, b/1000) for a, b in q], green, 64)
    K.paint(ob, dark, lambda p, n: n.z > .9 and p.z < .004)
    return [ob]


@K.model
def logger_table():
    """Wooden table, top at z = 0, .74 high, with the wooden block (40 high) that the white board lies on; the block's middle at (-.011, 0). Four arms with low lips keep the board in its place, .55 of play to every side."""
    wood, block = K.material('trolley_beech', (.52, .30, .15), .45), K.material('trolley_block', (.70, .56, .36), .6)
    leg = K.material('trolley_bench_leg', (.12, .16, .15), .6)
    return [K.box('top', (-.60, -.42, -.030), (.60, .42, 0), wood, .003, 2), K.box('block', (-.050, -.026, 0), (.028, .026, .040), block, .001, 1)]+[
            _mm('arm', lo, hi, block) for lo, hi in (((-40, 25, 34), (20, 32, 39.9)), ((-40, -32, 34), (20, -25, 39.9)),
                ((-61, -10, 34), (-49, 10, 39.9)), ((27, -8, 34), (49, 8, 39.9)))]+[
            _mm('lip', lo, hi, block) for lo, hi in (((-40, 29.55, 35), (20, 31.9, 41.2)),
                ((-40, -31.9, 35), (20, -29.55, 41.2)), ((-60.9, -9.9, 35), (-58.55, 9.9, 41.2)),
                ((46.55, -7.9, 35), (48.9, 7.9, 41.2)))]+[K.box(f'leg{i}{j}', (x-.025, y-.025, -.7398),
                (x+.025, y+.025, -.0295), leg) for i, x in enumerate((-.55, .55)) for j, y in enumerate((-.37, .37))]
