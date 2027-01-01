"""Case and fittings. Sizes come from pictures of HoloAssist (CDLA-Permissive-2.0) and others, named at each model; nothing of the films is in here."""
from math import cos, pi, radians, sin


from models import kit as K


def _room(x0, x1, y0, y1, g, h, floor, wall, light):
    """Floor (its top at g), four walls, a ceiling at h and two lamps: without lamps the pictures are black."""
    f, w = K.material('actuator_floor', floor, .9), K.material('actuator_wall', wall, .8)
    p = [K.box('floor', (x0-.1, y0-.1, g-.05), (x1+.1, y1+.1, g), f),
         K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.05), w),
         K.box('wall_n', (x0, y1, g+.0002), (x1, y1+.1, h-.0002), w),
         K.box('wall_s', (x0, y0-.1, g+.0002), (x1, y0, h-.0002), w),
         K.box('wall_e', (x1+.0002, y0-.1, g+.0002), (x1+.1, y1+.1, h-.0002), w), K.box('wall_w', (x0-.1, y0-.1, g+.0002), (x0-.0002, y1+.1, h-.0002), w)]
    lamp = K.material('actuator_lamp', (1., .98, .95), .5, emit=light)
    return p+[K.box(f'lamp_{i}', (x-.6, y-.6, h-.012), (x+.6, y+.6, h-.0004),
                    lamp) for i, (x, y) in enumerate((((x0+x1)/2-.8, (y0+y1)/2-.4), ((x0+x1)/2+.8, (y0+y1)/2+.4)))]


@K.model
def case_room(back=.75, floor=(.16, .16, .17), wall=(.86, .85, .82), light=4., high=2.4):
    """A plain room, its floor at 0, a wall `back` m behind the origin (+y)."""
    return _room(-2.2, 2.2, -2.6, back, 0, high, floor, wall, light)


# --- t70: the case of a camera backpack with its lens caps (HoloAssist R115-10Aug-Navvis-Part1, 420 to 425 s)
CAP, HOLLOW, DEEP = .0380, .0386, .006                    # radius of cap and hollow, depth of the hollow
SEATS = [(-.122, -.074), (.122, -.074), (0, -.105), (-.157, -.195), (.157, -.195)]       # the taken hollows, seen from the free one
PLATE, WALLS = .100, .080                                 # the plate's top above the case's foot, the foam's top above the ledge


@K.model
def black_cap(r=CAP, tall=.022):
    """Black push-on lens cap, 76 across, 22 high, open below, wall 2.5; a raised face with an oval badge."""
    black = K.material('black_cap', (.055, .055, .06), .45)
    b = K.revolve('cap', [(0, tall-.0028), (r-.0025, tall-.0028), (r-.0025, 0), (r-.0012, 0), (r-.0003, .0004), (r, .0013),
                          (r, .0075), (r, .0125), (r, .0175), (r-.0004, tall-.0016), (r-.0022, tall-.0004),
                          (r-.0060, tall-.0004), (r-.0062, tall-.0009), (r-.0068, tall-.0009), (r-.0070, tall), (0, tall)], black, 48)
    badge = K.extrude('badge', [(.021*cos(2*pi*k/28), .0068*sin(2*pi*k/28)) for k in range(28)], tall-.0005, tall+.0004,
                      K.material('actuator_badge', (.72, .72, .70), .5))
    return [K.join(b, badge)]


def _both(points):
    """An outline that is the same on the left and on the right, counterclockwise, from its right half (x > 0, from the back to the front)."""
    return [(-x, y) for x, y in points]+[(x, y) for x, y in reversed(points)]


@K.model
def cap_case():
    """Open flight case, 660 x 560, the foam in it with light flock: a tub 95 deep, on its floor a sunk plate with six round hollows, joined by finger grooves as deep as they are. Origin: middle of the free
    hollow, at the case's foot. The hollows are as wide as the caps in the pictures (+-1.5): .6 of play is a guess, because real foam gives way and this does not."""
    grey, light = K.material('actuator_foam', (.27, .27, .28), .95), K.material('actuator_flock', (.80, .78, .73), .95)
    black, metal = K.material('actuator_shell', (.05, .05, .055), .6), K.material('actuator_rim', (.45, .45, .47), .35, .8)
    top = PLATE+.015+WALLS
    foam = K.box('foam', (-.318, -.352, .012), (.318, .188, top), grey)
    tub = K.extrude('tub', _both([(.048, .130), (.050, .096), (.086, .094), (.128, .150), (.190, .143), (.222, .098),
                                  (.214, .058), (.242, .055), (.274, -.072), (.247, -.085),
                                  (.285, -.290)]), PLATE+.015, top+.01, light)
    K.cut(foam, tub)
    K.cut(foam, K.extrude('plate', _both([(.176, .072), (.187, .062), (.243, -.262), (.232, -.274)]), PLATE, PLATE+.03, light))
    e = .0015
    for i, (x, y) in enumerate([(0, 0), *SEATS]):
        h = HOLLOW
        K.cut(foam, K.move(K.revolve('hollow',
                                     [(0, -DEEP), (h, -DEEP), (h, -e), (h+.13*e, -e/2), (h+.5*e, -.13*e), (h+e, 0), (h+e, .01), (0, .01)],
                                     light, 64), (x, y, PLATE)))
    def groove(a, b):
        dx, dy = b[0]-a[0], b[1]-a[1]
        l = (dx*dx+dy*dy)**.5
        w, u, v = .014, (dx/l, dy/l), (-dy/l, dx/l)
        o = [(a[0]-w*v[0], a[1]-w*v[1])]
        o += [(b[0]+w*(sin(pi*k/12)*u[0]-cos(pi*k/12)*v[0]), b[1]+w*(sin(pi*k/12)*u[1]-cos(pi*k/12)*v[1])) for k in range(13)]
        o += [(a[0]+w*v[0], a[1]+w*v[1])]
        K.cut(foam, K.extrude('groove', o, PLATE-DEEP+.00002, PLATE+.01, light))
    s = SEATS
    for a, b in (((0, 0), s[0]), ((0, 0), s[1]), (s[2], s[3]), (s[2], s[4])):
        l = ((b[0]-a[0])**2+(b[1]-a[1])**2)**.5
        groove(a, (b[0]+(b[0]-a[0])/l*.046, b[1]+(b[1]-a[1])/l*.046))
    shell = K.box('shell', (-.330, -.364, 0), (.330, .200, top-.004), black, .012, 3)
    K.cut(shell, K.box('in', (-.3185, -.3525, .0115), (.3185, .1885, .4), black))
    rim = K.extrude('rim', K.rounded_rect((-.3295, -.3635), (.3295, .1995), .014), top-.0035, top+.006, metal)
    K.cut(rim, K.extrude('in', K.rounded_rect((-.3205, -.3545), (.3205, .1905), .008), top-.02, top+.02, metal))
    # the lid, open, leans back
    lid = K.box('lid', (-.330, 0, 0), (.330, .110, .420), black, .012, 3)
    K.cut(lid, K.box('in', (-.316, -.01, .014), (.316, .010, .406), black))
    lining = K.box('lining', (-.3155, .001, .0145), (.3155, .0095, .4055), grey)
    K.cut(lining, K.extrude('window',
                            [(-.12, .06), (.12, .06), (.22, .16), (.22, .32), (.14, .36), (-.14, .36), (-.22, .32), (-.22, .16)],
                            -.02, .005, light, axes='xzy'))
    for p in (lid, lining):
        K.move(p, (0, .206, top+.004), (-12, 0, 0))
    return [foam, shell, rim, lid, lining]


# --- two glass beads, a fish slice, a white toaster oven (DROID TRI+52ca9b6a+2023-10-24-14h-12m-14s, CC BY 4.0)
RISE = 33.                                                # degrees by which neck and handle climb from the blade


@K.model
def glass_bead(r=.0100, tall=.0105):
    """Flattened clear glass bead for vases, 20 across, 10.5 high, its under side flat in the middle. The material's name makes it massive clear glass (models/transparent_materials.json)."""
    low = [(r*(.52+.48*sin(a)), .0040*(1-cos(a))) for a in [pi/2*k/6 for k in range(7)]]
    top = [(r*cos(a), .0040+(tall-.0040)*sin(a)) for a in [pi/2*k/7 for k in range(1, 7)]]
    return [K.revolve('gem', [(0, 0), (r*.26, 0), *low, *top, (0, tall)], K.material('jug_pet', (.93, .95, .95), .04), 32)]


@K.model
def steel_fish_slice(thick=.0010):
    """Steel fish slice, 33 cm long: blade 115 x 78 x 1 with four slots and a rounded front, twisted neck, flat orange handle 105 x 20 x 14 (solid). Origin at the blade's heel, blade flat on z = 0
    towards +x; neck and handle climb by 33 degrees towards -x."""
    steel, orange = K.material('actuator_steel', (.62, .62, .63), .28, .85), K.material('actuator_orange', (.93, .23, .03), .42)
    half = [(-.004, .0045), (.004, .010), (.013, .028), (.024, .036), (.040, .039), (.060, .039), (.080, .039),
            (.094, .0375), (.104, .032), (.1105, .022), (.1140, .011)]
    o = [(x, -y) for x, y in half]+[(.1150, 0)]+[(x, y) for x, y in reversed(half)]
    blade = K.extrude('blade', o, 0, thick, steel)
    for y in (-.0225, -.0075, .0075, .0225):
        K.cut(blade, K.extrude('slot', K.rounded_rect((.034, y-.0022), (.092, y+.0022), .0021, 4), -.01, .01, steel))
    def ring(x, w, h, n=16, turn=0.):                     # x along the handle's axis from the heel, backwards
        out = []
        for k in range(n):
            a = 2*pi*k/n
            c, s = cos(a), sin(a)
            u, v = w*abs(c)**.6*(1 if c > 0 else -1), h*abs(s)**.6*(1 if s > 0 else -1)
            u, v = u*cos(turn)-v*sin(turn), u*sin(turn)+v*cos(turn)
            e = radians(RISE)
            out.append((-x*cos(e)+v*sin(e), u, x*sin(e)+v*cos(e)+.0020))
        return out
    neck = K.loft('neck',
                  [ring(-.0035, .0044, .0013)]+[ring(.004+.0050*k, .0034, .0024, turn=.55*k*(k < 21)) for k in range(22)]+[ring(.114, .0034, .0024)],
                  steel)
    row = [(.1080, .0062, .0045), (.1105, .0082, .0060),
           (.1150, .0092, .0068)]+[(x, .0100, .0070) for x in [.120+.005*k for k in range(17)]]+[(.2060, .0100, .0068),
           (.2120, .0092, .0060), (.2150, .0070, .0042)]
    grip = K.loft('grip', [ring(*q) for q in row], orange)
    return [blade, neck, grip]


@K.model
def bead_oven(w=.360, d=.250, h=.222, panel=.074):
    """White toaster oven, its glass door folded down before it on the table's side; knobs at the right of who stands before it. Origin on the table under the middle of its front, which looks along -x. On its top,
    at the back on the knobs' side, a blue roll with a small black pan."""
    white, dark = K.material('actuator_white', (.87, .87, .85), .35), K.material('actuator_dark', (.10, .085, .07), .6)
    glass, wire = K.material('actuator_door_glass', (.13, .10, .08), .12), K.material('actuator_wire', (.45, .45, .44), .3, .8)
    a, t = w/2, .012
    p = [K.box('bottom', (0, -a, .014), (d, a, .034), white, .002, 1),
         K.box('top', (0, -a, h-t), (d, a, h), white, .005, 3), K.box('left', (0, a-t, .0342), (d, a, h-t-.0002), white),
         K.box('right', (0, -a, .0342), (d, -a+panel, h-t-.0002), white),
         K.box('back', (d-t, -a+panel+.0002, .0342), (d, a-t-.0002, h-t-.0002), dark)]
    p += [K.box(f'foot_{i}', (x-.012, y-.012, 0), (x+.012, y+.012, .0138),
                dark) for i, (x, y) in enumerate(((.03, a-.03), (.03, -a+.03), (d-.03, a-.03), (d-.03, -a+.03)))]
    lo, hi = -a+panel+.002, a-t-.002
    p += [K.box(f'wire_{i}', (.018, y-.0012, .083), (d-t-.002, y+.0012, .0854),
                wire) for i, y in enumerate([lo+.012+(hi-lo-.024)*k/12 for k in range(13)])]+[K.box('bar',
                (.013, lo+.002, .082), (.0178, hi-.002, .0868), wire)]
    # the door: a dark pane, level, a white rail at its free edge that reaches down to the table
    pane = K.box('pane', (-.158, lo, .0360), (-.003, hi, .0420), glass, .001, 1)
    rail = K.box('rail', (-.176, lo-.004, .0300), (-.1582, hi+.004, .0470), white, .0025, 2)
    bow = K.extrude('bow',
                    [(lo+.03, .0298), (hi-.03, .0298), (hi-.045, .013), (hi-.075, .0025), (hi-.11, 0), (lo+.11, 0), (lo+.075, .0025), (lo+.045, .013)],
                    -.172, -.163, white, axes='yzx')
    p += [pane, rail, bow]
    for i, q in enumerate((.070, .150)):
        p += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.0185, 0), (.0175, .014), (.0165, .0155), (0, .0155)], white, 32),
                     (-.0002, -a+panel/2, q),
                     (0, -90, 0)), K.move(K.box(f'mark_{i}', (-.0165, -.004, .0157), (.0165, .004, .0225), white, .001, 1),
                     (-.0002, -a+panel/2, q), (0, -90, 0))]
    blue, black = K.material('actuator_blue', (.10, .20, .55), .5), K.material('actuator_black', (.03, .03, .035), .5)
    c = (.170, -.105)
    p += [K.move(K.revolve('roll', [(.040, h+.0002), (.066, h+.0002), (.066, h+.036), (.040, h+.036)], blue, 48), (*c,
                           0)), K.move(K.revolve('pan',
                           [(0, h+.0364), (.045, h+.0364), (.050, h+.0400), (.052, h+.062), (.049, h+.062), (.047, h+.0410), (0, h+.0400)],
                           black, 40), (*c, 0))]
    return p


@K.model
def case_wood_table(lo=(-.30, -.75), hi=(1.35, .60), thick=.03, rgb=(.20, .085, .04), ground=-.74, light=4.):
    """A plain table with its top at 0, four legs, in a plain room, a wall behind it (+x)."""
    from models.dining_corner import _cherry
    top = K.material('actuator_cherry', rough=.65, image=_cherry(K.TEX/'counter_cherry.jpg'))
    p = [K.box_uv(K.box('top', (*lo, -thick), (*hi, 0), top, .003, 1), .55)]
    p += [K.box(f'leg_{i}', (x-.03, y-.03, ground+.0002), (x+.03, y+.03, -thick-.0002),
                K.material('actuator_leg', rgb, .5)) for i, (x, y) in enumerate((x, y) for x in (lo[0]+.08, hi[0]-.08) for y in (lo[1]+.08, hi[1]-.08))]
    return p+_room(-2.4, hi[0]+.05, -2.4, 2.4, ground, 1.7, (.42, .38, .33), (.72, .74, .78), light)


@K.model
def screw_table(x0=-.55, x1=.40, y0=-.42, y1=.48, high=.74):
    """White laboratory table with a dark grey edge, in a plain dark room; the table's top is z = 0."""
    white, dark = K.material('actuator_lab_top', (.80, .78, .75), .4), K.material('actuator_lab_edge', (.13, .14, .14), .5)
    p = [K.box('top', (x0, y0, -.028), (x1, y1, 0), white, .002, 1),
         K.box('edge_w', (x0-.03, y0, -.030), (x0-.0002, y1, .001), dark, .002, 1),
         K.box('edge_e', (x1+.0002, y0, -.030), (x1+.03, y1, .001), dark, .002, 1),
         K.box('foot', (x0+.15, y0+.25, -high+.0002), (x1-.15, y1-.15, -.0282), dark)]
    p += [K.box('screen', (-.60, .62, -high+.0002), (.36, .66, .42), K.material('actuator_black_panel', (.02, .02, .025), .35), .004, 1)]
    return p+_room(-2.2, 2.2, -2.6, 1.2, -high, 1.7, (.30, .30, .31), (.70, .71, .72), 4.)


# --- the last screw of a cast aluminium box (Unitree G1_Dex1_Install_The_Aluminum_Box episode 0, Apache-2.0)
@K.model
def m4_screw(length=.012, r=.0035, high=.0038, flats=.00315):
    """M4 x .7 socket head screw; origin under its head, +z towards the tip, as engine/threads.py wants it."""
    from models.metric_thread import metric_stud
    black = K.material('actuator_black_steel', (.10, .10, .11), .35, .7)
    head = K.revolve('head', [(0, -high), (r-.0003, -high), (r, -high+.0003), (r, 0), (0, 0)], black, 36)
    mouth = K.revolve('mouth', [(0, -high-.001), (.0022, -high-.001), (.0022, -high), (.0016, -high+.0004), (0, -high+.0004)], black, 36)            # the usual small countersink of the socket
    return [*metric_stud(d=.004, pitch=.0007, length=length, sectors=30, tol=15e-6),
            K.cut(K.cut(head, mouth), K.extrude('hex', K.hexagon(flats), -high-.001, -high+.0024, black))]


@K.model
def aluminium_box(half=.050, high=.044, lid=.006, at=.041, sink=.00475, open_at=(1, -1)):
    """Grey cast box, 100 x 100 x 50 with its lid on, a sunk hole in each corner (sink 9.5 wide, 4 deep, then 4.6 through the lid); three have their screw in, the one at `open_at` has an M4 x 0.7 tapped insert below its counterbore seat."""
    from math import sqrt
    from models.metric_thread import metric_nut, tooth
    grey, black = K.material('actuator_cast', (.36, .39, .43), .55, .2), K.material('actuator_black_steel', (.10, .10, .11), .35, .7)
    box = K.box('casting', (-half, -half, 0), (half, half, high), grey, .003, 2)
    top = K.box('lid',
                (-half, -half, high+.0001), (half, half, high+lid), grey, .0012, 2)
    p = []
    for x in (-1, 1):
        for y in (-1, 1):
            c = (x*at, y*at, 0)
            top = K.cut(top, K.move(K.extrude('sink', K.circle(sink, 40), high+.002, high+.02, grey), c))
            if (x, y) == tuple(open_at):
                top = K.cut(top,
                            K.move(K.extrude('through', K.circle(.0023, 32), high-.01, high+.01, grey), c))
                box = K.cut(box,
                            K.move(K.extrude('bore', K.circle(.0048, 40), .020, high+.01, grey), c))
                nut_body, _ = metric_nut(d=.004, pitch=.0007, height=.0105, flats=.0078, play=.000105, sectors=12)
                r = .004 / 2. - 3. * sqrt(3.) * .0007 / 16. + .000105
                th = tooth(r, .0007, .0105, True, nut_body.data.materials[0], 12, d=.004, play=.000105, face=-.002)
                p.append(K.move(nut_body, (x*at, y*at, high), (180, 0, 0)))
                p.append(K.move(th, (x*at, y*at, high), (180, 0, 0)))
            else:
                h = K.revolve('head',
                              [(0, high+.0022), (.0035, high+.0022), (.0035, high+.0057), (.0032, high+.0060), (0, high+.0060)],
                              black,
                              32)
                p.append(K.move(K.cut(h, K.extrude('hex', K.hexagon(.00315), high+.0036, high+.02, black)), c))
    return [box, top, *p,
            K.box('tape', (-half+.012, -.009, high+lid+.0001), (-half+.030, .009, high+lid+.0003), K.material('actuator_red', (.70, .04, .03), .5))]


@K.model
def screw_rack(high=.020):
    """Small green rack on a wooden foot with a row of blind holes, 9 deep, for screws, 44 x 14."""
    green, wood = K.material('actuator_rack', (.02, .30, .13), .5), K.material('actuator_rack_foot', (.55, .36, .20), .6)
    b = K.box('rack', (-.022, -.007, .0042), (.022, .007, high), green, .0006, 1)
    for x in (-.015, 0, .015): b = K.cut(b, K.move(K.extrude('hole', K.circle(.0023, 24), .0110, .03, green), (x, 0, 0)))
    return [b, K.box('foot', (-.026, -.010, 0), (.026, .010, .0040), wood, .0006, 1)]
