"""Lids and boxes, and what goes in. Things that the rooms of earlier packages did not have."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.dining_room import _towel


@K.model
def flat_jar_lid(r=.0220, h=.0080):
    """Flat round lid of grey metal, 44 mm wide, 8 high; closed below (its underside is never seen). Stands on z = 0, mesh points every 4 mm round its rim."""
    grey = K.material('jar_lid_grey', (.40, .41, .40), .34, .75)
    lid = K.revolve('lid',
                    [(0, 0), (r-.0012, 0), (r, .0010), (r, .0035), (r, h-.0030), (r, h-.0010), (r-.0008, h), (r-.0020, h), (r-.0026, h-.0005), (0, h-.0005)],
                    grey, 36)
    K.join(lid, K.move(K.revolve('dot', [(0, h-.0004), (.0006, h-.0004), (.0006, h-.0002), (0, h-.0002)], K.material('jar_lid_dot', (.62, .62, .60), .4), 8),
                       (.004, .003, 0)))
    return [lid]


@K.model
def towel_things(t=.0045):
    """What lies on the brown table and its towel in TRI+52ca9b6a+2023-10-25-15h-20m-21s and does not move, origin under the arm, z = 0 the wood: mug, measuring cup, red bowl with a coffee filter leaning on a roll of
    blue tape, spoons, beaker, clip, glass beads, aluminium frame, controller, ball, candle holders, screwdriver, green pouch, clock radio, striped cloth, paper, toaster oven, a cable."""
    from models.wall_tap import heap
    M = K.material
    black, white = M('dining_black', (.035, .035, .04), .35), M('controller', (.84, .84, .85), .4)
    alu, plate, steel = M('dining_alu', (.74, .75, .77), .35, .7), M('dining_plate', (.05, .055, .065), .3), M('spoon_steel', (.75, .75, .76), .25, .8)
    pale, red = M('dining_pale', (.88, .88, .86), .6), M('bowl_red', (.86, .13, .07), .4)
    parts = []

    def put(x, y, z, turn, *obs):
        parts.extend(K.move(o, (x, y, z), (0, 0, turn)) for o in obs)
    # mug and measuring cup, their handles towards the arm and to the mug
    brown = M('mug_brown', (.115, .06, .055), .12)
    mug = K.revolve('mug', [(0, .0002), (.034, .0002), (.038, .004), (.0405, .045), (.0405, .088), (.0375, .088), (.0365, .008), (0, .008)], brown, 48)
    K.paint(mug, M('mug_rim', (.42, .37, .36), .3), lambda c, n: c.z > .070 and n.z > -.5 and np.hypot(c.x, c.y) > .037)
    K.join(mug, K.sweep('ear',
                        K.smooth([(.039, 0, .072), (.056, 0, .073), (.0655, 0, .055), (.060, 0, .034), (.038, 0, .022)], 6),
                        K.rounded_rect((-.007, -.0045), (.007, .0045), .003, 3), brown, (0, 1, 0)))
    put(.4437, -.2291, t, 168, mug)
    cup = K.revolve('scoop', [(0, .0002), (.034, .0002), (.045, .043), (.0425, .043), (.032, .003), (0, .003)], black, 48)
    K.join(cup, K.sweep('handle', [(.0425, 0, .040), (.065, 0, .040), (.104, 0, .037)],
                        K.rounded_rect((-.0085, -.002), (.0085, .002), .0015, 2), black, (0, 1, 0)))
    put(.3167, -.2597, t, 40, cup, K.box('tag', (.060, -.0065, .0408), (.082, .0065, .0425), M('dining_tag', (.62, .66, .42), .6)))
    # tape, the red bowl leans on it, a paper filter in the bowl
    put(.5850, -.2400, t, 0, K.revolve('tape', [(.036, .0002), (.052, .0002), (.052, .024), (.036, .024)], M('tape_blue', (.17, .24, .50), .6), 40))
    bowl = K.revolve('red_bowl', [(0, .0002), (.045, .0002), (.075, .050), (.0725, .050), (.043, .004), (0, .004)], red, 48)
    n = 96
    ring = lambda q, z, w: [((q+w*(1 if (k//3) % 2 else -1))*cos(2*pi*k/n), (q+w*(1 if (k//3) % 2 else -1))*sin(2*pi*k/n), z) for k in range(n)]
    filt = K.loft('filter', [ring(.040, .0045, 0), ring(.0700, .054, .0024), ring(.0760, .068, .0030),
                             ring(.0750, .068, .0030), ring(.0690, .054, .0024), ring(.039, .0060, 0)], pale)
    parts.extend(K.move(o, (.5900, -.2550, t+.0250), (24, -6, 0)) for o in (bowl, filt))
    # spoons: one with a red handle against the tape, one from the tape over the beaker
    flat = K.rounded_rect((-.0042, -.0011), (.0042, .0011), .001, 2)
    parts.append(K.sweep('spoon', [(.5623, -.0429, t+.0022), (.570, -.075, t+.006), (.580, -.130, t+.020), (.584, -.176, t+.0270)], flat, steel, (1, 0, 0)))
    parts.append(K.sweep('spoon_red', [(.5665, -.0600, t+.0055), (.576, -.105, t+.0155)],
                         K.rounded_rect((-.0050, -.0014), (.0050, .0014), .001, 2), M('spoon_red', (.45, .07, .05), .35),
                         (1, 0, 0)))
    parts.append(K.sweep('spoon_2',
                         [(.4800, -.1500, t+.0030), (.4950, -.1720, t+.007), (.525, -.2070, t+.0250), (.545, -.2240, t+.0290)],
                         flat, steel, (1, -.6, 0)))
    glass = M('beaker', (.78, .74, .66), .12)
    parts.append(K.move(K.move(K.revolve('beaker',
            [(0, 0), (.0190, 0), (.0215, .062), (.0232, .066), (.0232, .070), (.0205, .070), (.0195, .060), (0, .004)],
            glass, 32), rot=(90, 0, 14)), (.4560, -.0830, t+.0236)))
    parts.append(heap('clip',
                      [(.5313+.013*(1+.35*sin(5*a))*cos(a), -.0640+.013*(1+.35*cos(4*a))*sin(a)) for a in np.linspace(0, 2*pi, 30, endpoint=False)],
                      M('clip', (.13, .08, .09), .5), lambda x, y, s: .015*min(1, 2.5*s), 30, 5, t+.0002))
    bead = M('bead', (.72, .80, .78), .08)
    for i, (x, y, z) in enumerate(((.4218, -.0044, t), (.4505, -.0540, t), (.6829, -.1201, 0))):
        put(x, y, z, 0,
            K.revolve(f'bead_{i}', [(0, .0002), (.0045, .0004), (.0082, .0040), (.0088, .0070), (.0075, .0110), (.0040, .0136), (0, .0142)], bead, 20))
    # the end of a cable
    parts.append(K.sweep('cable',
                         K.smooth([(x, y, t+.0025) for x, y in ((.2500, .3650), (.3500, .3180), (.4050, .2750), (.3950, .2280), (.3520, .1950))], 5),
                         K.oval(0, 0, .0021, .0021, .0021, 2., 8), black, (0, 0, 1)))
    put(.3520, .1950, t, 219, K.box('plug', (0, -.0055, .0002), (.021, .0055, .0095), black, .001, 1),
        K.box('plug_tip', (.0212, -.0045, .0025), (.034, .0045, .0070), steel))
    # frame of aluminium profile, seen from its narrow end
    f = [K.box('foot', (0, 0, .0002), (.490, .080, .040), alu, .002, 2)]
    for i, x in enumerate((.002, .448)):
        f.append(K.box(f'upright_{i}', (x, .004, .0402), (x+.040, .076, .2680), alu, .002, 2))
        f += [K.box(f'groove_{i}{j}', (x-.0004, y-.004, .045), (x+.0404, y+.004, .264),
                    M('dining_groove', (.30, .31, .33), .5)) for j, y in enumerate((.022, .058))]
    f.append(K.box('plate', (-.002, .002, .2682), (.492, .078, .2742), plate, .001, 1))
    for i, x in enumerate((.165, .330)):
        f.append(K.box(f'holder_{i}', (x-.045, .012, .2744), (x+.045, .068, .320), plate, .003, 2))
    f.append(K.move(K.revolve('knob',
                              [(0, .150), (.020, .154), (.036, .178), (.034, .200), (.014, .222), (.012, .2679), (0, .2679)],
                              M('knob_blue', (.30, .62, .78), .5), 28), (.330, .040, 0)))
    f.append(K.move(K.revolve('roll_arm', [(0, .150), (.012, .150), (.012, .2679), (0, .2679)], M('roll_wood', (.60, .40, .28), .6), 16), (.165, .040, 0)))
    f.append(K.move(K.move(K.revolve('roll', [(0, -.055), (.017, -.055), (.017, .055), (0, .055)], M('roll_wood', (.60, .40, .28), .6), 24), rot=(0, 90, 0)),
                    (.165, .040, .131)))
    put(.5540, .3130, t+.0002, -60, *f)
    # beyond it on the wood
    put(.8181, -.1401, 0, 0, K.revolve('ball', [(.0325*sin(a), .0327-.0325*cos(a)) for a in np.linspace(0, pi, 17)], M('tennis', (.74, .80, .25), .9), 32))
    dish = [K.revolve('ring', [(0, .0002), (.036, .0002), (.044, .012), (.044, .030), (.038, .030), (.036, .010), (0, .010)], white, 40),
            K.sweep('grip', [(.040, 0, .020), (.052, 0, .070), (.050, 0, .110)], K.oval(0, 0, .0155, .0085, .0085, 2., 14), white, (0, 1, 0))]
    put(.7500, -.2000, 0, -70, *dish)
    ring = K.revolve('ring_2', [(.036, -.010), (.045, -.012), (.047, .010), (.040, .013)], white, 40)
    grip = K.sweep('grip_2', [(.050, 0, -.004), (.085, 0, .004), (.130, 0, .012)], K.oval(0, 0, .0135, .0135, .0135, 2., 14), white, (0, 1, 0))
    put(1.120, -.090, .040, 70, *[K.move(o, rot=(40, 0, 0)) for o in (ring, grip)])
    for i, (x, y) in enumerate(((.9288, -.4253), (.8487, -.4606))):
        put(x, y, 0, 0, K.revolve(f'holder_c{i}', [(0, .0002), (.018, .0002), (.032, .016), (.034, .030), (.028, .048), (.018, .054), (0, .054)], plate, 28))
    parts.append(K.sweep('screwdriver', [(.800, -.250, .010), (.845, -.330, .0125), (.878, -.388, .0125)],
                         K.oval(0, 0, .0095, .0095, .0095, 2., 12), M('driver_orange', (.93, .30, .06), .45), (1, 0, 0)))

    def crumple(name, x, y, a, b, h, m):
        return heap(name,
                    [(x+a*(1+.18*sin(3*q+x*40))*cos(q), y+b*(1+.15*cos(4*q))*sin(q)) for q in np.linspace(0, 2*pi, 40, endpoint=False)],
                    m, lambda u, v, s: h*min(1, 2.2*s)*(1+.25*sin(60*u)*cos(55*v)))
    parts += [crumple('pouch', .728, -.400, .046, .036, .022, M('dining_green', (.36, .72, .50), .6)), crumple('tissue', .960, -.150, .060, .045, .030, pale)]
    put(1.055, .140, 0, 20, K.box('block', (-.030, -.025, .0002), (.030, .025, .030), M('fabric_tan', (.72, .58, .42), .9), .008, 2))
    put(1.585, .110, 0, -8, K.box('paper', (-.130, -.110, .0002), (.130, .110, .003), M('controller', (.84, .84, .85), .4)))
    put(.880, .215, 0, 140, K.box('sachet', (-.110, -.019, .0002), (.110, .019, .012), M('sachet', (.05, .55, .42), .4), .004, 2))
    line = [(1.300, .440), (1.180, .470), (1.010, .470), (.985, .420), (1.020, .330), (1.080, .200), (1.120, .100), (1.190, .110), (1.250, .280)]
    cloth = heap('towel', [(p[0], p[1]) for p in K.smooth([(*p, 0) for p in line], 4, True)],
                 M('towel_stripes', (1, 1, 1), .95, image=_towel(K.TEX/'counter_towel_stripes.jpg')),
                 lambda x, y, s: .055*(1-(1-min(1, 2.*s))**2.6)*(1+.12*sin(38*x+9*y))+.007*sin(70*x-25*y)*min(1, 3*s))
    K.box_uv(cloth, .16)
    parts.append(cloth)
    o = [K.box('oven', (0, -.200, .016), (.270, .200, .235), M('oven_white', (.88, .88, .88), .35), .010, 3),
         K.box('oven_glass', (-.0042, -.075, .045), (-.0002, .185, .190), M('oven_glass', (.075, .07, .065), .12), .001, 1),
         K.box('oven_bar', (-.020, -.060, .197), (-.0002, .170, .210), M('oven_white', (.88, .88, .88), .35), .004, 2)]
    o += [K.move(K.revolve('oven_knob', [(0, 0), (.021, 0), (.018, .016), (0, .018)], pale, 24), (-.0002, -.135, z), (0, -90, 0)) for z in (.075, .165)]
    o += [K.box('oven_foot', (x, y, .0002), (x+.025, y+.025, .0158), plate) for x in (.02, .22) for y in (-.18, .155)]
    put(1.440, -.475, 0, -24, *o)
    return parts


@K.model
def lids_red_spatula(r=.0080, thin=.0062, edge=.0012):
    """round_red_spatula (its straight edge towards -y) with a blade that gets thinner towards its edge, as silicone blades do: 10 mm in the middle, 2.4 mm at the edge. With the evenly thick one it
    stays standing on its edge."""
    from models.white_cookware import round_red_spatula
    wood, red = K.material('handle_wood', (.72, .55, .37), .6), K.material('silicone_red', (.42, .035, .045), .55)
    along = [0, .0008]+list(np.arange(.005, .2101, .005))+[.232]
    half = [thin+(r-thin)*min(x, .217)/.217 if x < .22 else .0040 for x in along]
    handle = K.loft('handle', [[(x, h*cos(a), (r if x > .22 else h)+h*sin(a)) for a in 2*pi*np.arange(16)/16] for x, h in zip(along, half)], wood)
    line = K.smooth([(.2110, -.0100), (.2240, -.0170), (.2380, -.0280), (.2550, -.0345), (.2780, -.0345), (.3020, -.0265),
                     (.3160, -.0110), (.3215, .0080), (.3225, .0240)], 4)+[(.3205, .0290), (.3150, .0312), (.2950,
                     .0318), (.2700, .0322), (.2480, .0310), (.2330, .0240), (.2220, .0150), (.2110, .0100)]
    line = [(float(p[0]), -float(p[1])) for p in line][::-1]
    cx, cy = .262, -.002
    ring = lambda s, z: [(cx+(x-cx)*s, cy+(y-cy)*s, r+z) for x, y in line]
    prof = [(.30, .0050), (.62, .0044), (.84, .0030), (.96, .0019), (1., edge)]
    blade = K.loft('blade', [ring(s, -z) for s, z in prof]+[ring(s, z) for s, z in prof[::-1]], red)
    whole = K.join(handle, blade)
    whole.name = 'spatula'
    return [whole]


@K.model
def flat_pump_bottle(w=.078, d=.046, shoulder=.111, top=.1810):
    """Flat clear bottle of hand gel with a clear pump: its width along x, the nozzle towards +y, standing on z = 0. The pump does not move. The engine has no clear things: it is drawn pale. The head, where the jaws hold it, has mesh points every 3 mm."""
    gel, label = K.material('soap_gel', (.62, .68, .74), .18), K.material('soap_gel_label', (.42, .06, .08), .5)
    clear = K.material('soap_pump', (.70, .73, .75), .25)
    ring = lambda a, b, q, z: [(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), q, 8)]
    a, b = w/2, d/2
    body = K.loft('bottle', [ring(a-.003, b-.003, .015, 0), ring(a-.0008, b-.0008, .017, .0010), ring(a, b, .018, .0035),
                             ring(a, b, .018, .050), ring(a, b, .018, shoulder-.022),
                             ring(a-.003, b-.0015, .018, shoulder-.012), ring(a-.013, b-.006, .0165, shoulder-.0035),
                             ring(.0165, .0155, .0150, shoulder)], gel)
    K.paint(body, label, lambda c, n: abs(n.y) > .7 and .050 < c.z < shoulder-.022)
    z = shoulder
    neck = K.revolve('neck', [(0, z-.004), (.0140, z-.004), (.0140, z+.004), (.0150, z+.0045), (.0150, z+.021),
                              (.0120, z+.0245), (.0105, z+.032), (.0085, z+.0335), (.0055, z+.0340), (.0055, top-.0150),
                              (0, top-.0150)], clear, 40)
    path = [(0, y, h) for y, h in ((-.0082, top-.0085), (-.0060, top-.0085), (-.0030, top-.0083), (0, top-.0082),
             (.0030, top-.0082), (.0060, top-.0083), (.0090, top-.0085), (.0140, top-.0092), (.0200, top-.0103),
             (.0260, top-.0125), (.0320, top-.0160), (.0370, top-.0205), (.0400, top-.0250))]
    size = [(.0076, .0074), (.0082, .0082), (.0082, .0082), (.0082, .0082), (.0082, .0080), (.0080, .0074), (.0074, .0064),
            (.0064, .0054), (.0056, .0048), (.0050, .0044), (.0046, .0040), (.0044, .0038), (.0042, .0036)]
    head = K.loft('head', [[(u, y, h+v) for u, v in K.rounded_rect((-p, -q), (p, q), min(p, q)*.6, 4)] for (_, y, h), (p, q) in zip(path, size)], clear)
    stem = K.revolve('stem', [(0, top-.030), (.0062, top-.030), (.0066, top-.0120), (0, top-.0120)], clear, 32)
    return [K.join(K.join(K.join(body, neck), stem), head)]


@K.model
def clear_tub(size=(.336, .197), base=(.290, .160), height=.116, wall=.0024, rim=.0068, r=.028, pack=(.092, -.036)):
    """clear_box without the toys; a small cream packet lies in it (one piece with it, its middle at `pack`)."""
    from models.motions import _tub
    clear = K.material('box_clear_pale', (.88, .89, .88), .22)
    (a, b), (c, d) = (size[0]/2, size[1]/2), (base[0]/2, base[1]/2)
    lip = rim-wall
    box = _tub((c, d), (a-lip, b-lip), 0, height-.0002, r, clear)
    K.join(box, K.extrude('rim', K.rounded_rect((-a, -b), (a, b), r+lip, 8), height-.0045, height, clear))
    K.cut(box, _tub((c-wall, d-wall), (a-rim, b-rim), wall, height+.0002, r-wall, clear))
    return [K.join(box, K.move(K.box('packet', (-.030, -.020, 0), (.030, .020, .030), K.material('soap_cream', (.80, .74, .60), .6), .0015, 1),
                               (*pack, wall-.0006)))]


@K.model
def board_spray(r=.0244, height=.1911, collar=.0143, neck=.1443):
    """Spray bottle for white boards: dark green below, a pale and a dark label, a violet-blue shoulder, white pump in three steps: a collar 16 mm high, which is what the jaws hold, a thinner middle, a cap.
    Mesh points every 3 mm along the collar."""
    dark, label = K.material('spray_moss', (.12, .16, .07), .3), K.material('spray_pale', (.40, .42, .46), .5)
    night, violet = K.material('spray_ink', (.045, .05, .16), .3), K.material('spray_violet', (.16, .15, .62), .35)
    white = K.material('spray_cap', (.84, .85, .86), .35)
    n, c, z = neck, collar, height
    s = K.revolve('spray', [(0, .0002), (r-.002, .0002), (r, .0022), (r, .030), (r, .070), (r, n-.026), (r, n-.013),
                            (r-.0012, n-.0075), (r-.0040, n-.0030), (r-.0075, n-.0006),
                            (c, n)]+[(c, n+q) for q in (.003, .006, .009, .012, .0148)]
                  + [(c-.0008, n+.0157), (.0113, n+.0160), (.0112, n+.0290), (.0102, n+.0302), (.0098, z-.0015), (.0085, z), (0, z)], dark, 48)
    K.paint(s, label, lambda c, m: .030 < c.z < .070 and m.z < .5)
    K.paint(s, night, lambda c, m: .070 < c.z < n-.026 and m.z < .5)
    K.paint(s, violet, lambda c, m: n-.026 < c.z < n)
    return [K.paint(s, white, lambda c, m: c.z > n+.0001)]


@K.model
def cup_lid(r=.0410, height=.0150):
    """White plastic lid of a paper cup, lying on z = 0."""
    return [K.revolve('cup_lid', [(0, .0002), (r, .0002), (r+.0010, .0015), (r, .0050), (r-.0035, .0060), (r-.0045, height),
                                  (r-.0075, height), (r-.0085, height-.0040), (0, height-.0040)], K.material('cup_lid',
                                  (.84, .84, .84), .4), 56)]


@K.model
def lids_box_lid(size=(.334, .202), height=.017, edge=.0140, r=.024):
    """box_lid with an even lower side. The real one has a groove for the box's rim there, which cannot be seen in the video; with the thick edge of box_lid alone, the edge catches on the box's corners when the lid is pressed and slid."""
    from models.motions import box_lid
    lid, (a, b) = box_lid(size, height, edge, r)[0], (size[0]/2, size[1]/2)
    return [K.join(lid, K.extrude('plate',
                                  K.rounded_rect((-a+edge-.0015, -b+edge-.0015), (a-edge+.0015, b-edge+.0015), r-edge+.0015, 10),
                                  0, height-.0040, lid.data.materials[0]))]
