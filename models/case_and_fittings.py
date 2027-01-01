"""Case and fittings. Sizes come from pictures of HoloAssist (CDLA-Permissive-2.0) and others, named at each model; nothing of the films is in here."""
import math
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


# --- t64: a wall cupboard with spice jars (HD-EPIC P01-20240203-184214, 452 to 454 s, CC BY-NC 4.0: NON-COMMERCIAL)
def _feet(ob, step, low=.0003):
    """Of the lowest ring only every `step`-th point stands on the ground: a jar touches the shelf in a few places."""
    v = sorted((p for p in ob.data.vertices if p.co.z < 1e-5 and (p.co.x**2+p.co.y**2) > 1e-6), key=lambda p: math.atan2(p.co.y, p.co.x))
    for i, p in enumerate(v):
        if i % step:
            p.co.z = low
    return ob


@K.model
def glass_spice_jar(r=.0220, tall=.107, lid=.0215, high=.024, cap=(.93, .42, .05), label=(.90, .55, .20), fill=(.42, .20, .08), neck=.018, square=False):
    """Glass spice jar with a screw lid, r and tall in m, the lid's radius and height; a paper label round it. The glass is drawn solid in the colour of what is in it."""
    m = K.material(f'actuator_jar_{int(fill[0]*99)}_{int(fill[1]*99)}', fill, .15)
    c = K.material(f'actuator_lid_{int(cap[0]*99)}_{int(cap[1]*99)}_{int(cap[2]*99)}', cap, .45, .7 if cap[0] == cap[1] == .7 else 0.)
    l = K.material(f'actuator_label_{int(label[0]*99)}_{int(label[1]*99)}_{int(label[2]*99)}', label, .6)
    s, t = tall-high, .004
    if square:
        def ring(h, z, q):
            return [(x, y, z) for x, y in K.rounded_rect((-h, -h), (h, h), q, 4)]
        levels = [(r-.0020, 0, .005), (r, .0030, .006)]+[(r, z, .006) for z in (.012, .024, .036, .048, .060)]+[(r, s-.012, .006), (r-.004, s-.004, .008), (neck, s-.002, .012), (neck, s+.004, .012)]
        body = K.loft('jar', [ring(h, z, min(q, h-.0004)) for h, z, q in levels], m)
        for p in body.data.vertices:                      # it stands on its four corners
            if p.co.z < 1e-5 and abs(abs(p.co.x)-abs(p.co.y)) > .004:
                p.co.z = .0003
        top = K.loft('cap', [ring(h, z, .005) for h, z in ((lid-.0008, s+.0005), (lid, s+.0015), (lid, s+high/2), (lid, tall-.0015), (lid-.0015, tall))], c)
        K.paint(body, l, lambda q, n: .014 < q.z < s-.014 and abs(n.z) < .2)
        return [body, top]
    zs = [z for z in (.012, .022, .032, .042, .052, .062, .072) if z < s-.018]
    body = _feet(K.revolve('jar', [(0, .0012), (r-.006, .0012), (r-.004, 0), (r-.0012, .0006), (r, .0030)]+[(r, z) for z in zs]+[(r, s-.014), (r-.0025, s-.006), (neck, s-.001), (neck, s+.004), (0, s+.004)], m, 32), 4)
    K.paint(body, l, lambda q, n: zs[0]-.001 < q.z < zs[-1]+.001 and abs(n.z) < .2)
    top = K.revolve('cap', [(0, s+.0005), (lid-.0010, s+.0005), (lid, s+.0015), (lid, s+high*.35), (lid, s+high*.68), (lid, tall-.0018), (lid-.0016, tall), (0, tall)], c, 48)
    return [body, top]


@K.model
def wall_cupboard(wide=.430, deep=.290, gap=.280, door=.46):
    """White wall cupboard with dark blue front frame and its door open to the left, two compartments. The lower shelf's top is z = 0, its front edge y = 0, the compartment's left wall x = 0; what is farther back has larger y."""
    white, blue = K.material('actuator_board', (.86, .84, .81), .55), K.material('actuator_navy', (.045, .065, .13), .5)
    t, up = .018, .62
    p = [K.box('shelf', (0, 0, -t), (wide, deep, 0), white),
         K.box('shelf_2', (.0002, .012, gap), (wide-.0002, deep, gap+t), white, .001, 1),
         K.box('left', (-t, 0, -t), (-.0002, deep, up), white),
         K.box('right', (wide+.0002, 0, -t), (wide+t, deep, up), white),
         K.box('back', (-t, deep+.0002, -t), (wide+t, deep+.008, up), white), K.box('top', (-t, 0, up+.0002), (wide+t, deep, up+t), white)]
    p += [K.box('rail_low', (-.045, -.022, -.060), (wide+.045, -.0002, -.0085), blue, .002, 1),
          K.box('stile_r', (wide+.004, -.022, -.0083), (wide+.045, -.0002, up+t), blue, .002, 1),
          K.box('pelmet', (-t, -.0001, -.060), (wide+t, deep, -t-.0002), blue)]
    p.append(K.move(K.box('door', (0, -.020, -.058), (door, 0, up+.01), white, .003, 1), (-.022, -.012, 0), (0, 0, -98)))
    p.append(K.box('hinge', (-.0205, -.016, .055), (-.0005, .030, .085), K.material('actuator_steel', (.62, .62, .63), .28, .85), .002, 1))
    return p


@K.model
def cupboard_things(wide=.430):
    """What stands far back in the cupboard and on its upper shelf; nothing of it is in reach of the hand's way."""
    c = lambda n, rgb, r=.5: K.material(f'actuator_{n}', rgb, r)
    b = lambda n, lo, hi, m, r=.003: K.box(n, lo, hi, m, r, 1)
    def tin(n, x, y, z, r, h, m, lid=None):
        o = [K.move(K.revolve(n, [(0, 0), (r-.001, 0), (r, .001), (r, h-.018), (0, h-.018)], m, 32), (x, y, z))]
        return o+[K.move(K.revolve(n+'_lid', [(0, h-.0178), (r-.002, h-.0178), (r-.002, h-.001), (r-.003, h), (0, h)], lid or m, 32), (x, y, z))]
    p = [b('box', (.012, .205, .0002), (.085, .280, .115), c('box_red', (.75, .20, .10))), b('bag', (.095, .215, .0002), (.205, .285, .125), c('bag_brown', (.55, .36, .22)), .02)]
    p += tin('red_jar', .285, .255, .0002, .024, .100, c('red_jar', (.55, .05, .06)), c('yellow', (.85, .62, .10)))+tin('green_jar', .392, .250, .0002, .025, .100, c('dark_jar', (.20, .13, .08)), c('green_lid', (.30, .50, .15)))
    z = .2982
    p += tin('coffee', .110, .115, z, .058, .205, c('coffee', (.40, .26, .14)), c('red_cap', (.80, .04, .12)))+tin('bottle', .200, .120, z, .030, .160, c('bottle', (.45, .38, .32)), c('cream', (.88, .70, .40)))
    p += [b('packet', (.245, .060, z), (.262, .150, z+.190), c('packet', (.80, .80, .86)), .004), b('tub', (.290, .080, z), (.405, .200, z+.075), c('olives', (.48, .45, .16)), .008), b('tub_lid', (.286, .076, z+.0752), (.409, .204, z+.084), c('lid_white', (.86, .87, .88)), .003), b('green_bag', (.012, .06, z), (.045, .14, z+.10), c('green_bag', (.30, .52, .10)), .01)]
    return p


@K.model
def case_kitchen(back=.299, low=-1.40, high=1.10, light=4.):
    """A plain kitchen: worktop with units 50 cm below the wall cupboard, pale tiles, a tall white fridge at the left behind the door."""
    white, wood, tile = K.material('actuator_unit', (.10, .13, .20), .5), K.material('actuator_worktop', (.55, .36, .20), .45), K.material('actuator_tile', (.80, .77, .72), .3)
    p = _room(-1.9, 1.9, -2.8, back, low, high, (.36, .33, .30), (.80, .77, .72), light)
    return p+[K.box('units', (-.45, back-.58, low+.0002), (1.6, back-.0002, -.5402), white), K.box('worktop', (-.45, back-.61, -.540), (1.6, back-.0002, -.500), wood, .003, 1), K.box('fridge', (-1.15, back-.62, low+.0002), (-.56, back-.0002, .35), K.material('actuator_fridge', (.88, .88, .88), .3), .02, 2)]


# --- a stool taken to pieces, its small parts in a zip bag (HoloAssist z014, 94 to 121 s). The seat is taken as 320 mm across; the rest follows from it
SEAT, SEAT_T = .160, .008


@K.model
def white_stool_seat(r=SEAT, t=SEAT_T, ring=.095, hole=.016, n=8):
    """White round seat of a stool, upside down: a plate with eight holes of 32 mm, each with a low collar, and three short pegs."""
    white = K.material('actuator_seat', (.90, .89, .86), .35)
    p = K.revolve('seat', [(0, 0), (r-.004, 0), (r-.001, .001), (r, .003), (r, t+.0015), (r-.001, t+.0025), (r-.003, t+.0025), (r-.004, t), (0, t)], white, 96)
    at = [(ring*cos(pi*(k+.5)*2/n), ring*sin(pi*(k+.5)*2/n)) for k in range(n)]
    for x, y in at: p = K.join(p, K.move(K.revolve('collar', [(0, .001), (hole+.003, .001), (hole+.003, t+.0008), (hole+.002, t+.0015), (0, t+.0015)], white, 48), (x, y, 0)))
    for x, y in at: p = K.cut(p, K.move(K.extrude('drill', K.circle(hole, 48), -.01, .02, white), (x, y, 0)))
    for a in (180, 60, -60): p = K.join(p, K.move(K.revolve('peg', [(0, .001), (.004, .001), (.004, t+.010), (.003, t+.011), (0, t+.011)], white, 24), (.130*cos(radians(a)), .130*sin(radians(a)), 0)))
    return [p]


@K.model
def stool_frame(half=.150, tall=.440, r=.011, bend=.055):
    """Two white tubes, each bent to an upside-down U and crossed at the top: four legs on the corners of a square of 30 cm. The upper tube goes over the lower one; they are fixed here."""
    white = K.material('actuator_tube', (.90, .90, .89), .3)
    def tube(n, a, h):
        c, s, d = cos(radians(a)), sin(radians(a)), half*2**.5
        side = [(-d, .0002)]+[(-d, h*k/6) for k in range(1, 6)]+[(-d+bend-bend*cos(pi/2*k/8), h-bend+bend*sin(pi/2*k/8)) for k in range(9)]
        line = side+[(0, h)]+[(-x, z) for x, z in side[::-1]]
        return K.sweep(n, [(x*c, x*s, z) for x, z in line], K.circle(r, 20), white, up=(-s, c, 0))
    return [tube('low', 45, tall-2*r-.0004), tube('high', 135, tall)]


@K.model
def case_bolt(length=.030, d=.006, head=.0065, high=.004):
    """Zinc plated machine screw with a low round head, lying along x, its head at -x; the thread is not cut."""
    zinc = K.material('actuator_zinc', (.68, .69, .70), .28, .9)
    r = d/2; o = K.revolve('bolt', [(0, 0), (r-.0006, 0), (r, .0008), (r, length), (head, length), (head, length+.0015), (head-.0010, length+.0030), (head-.0028, length+high), (0, length+high)], zinc, 32)
    return [K.move(o, (length/2, 0, head), (0, -90, 0))]


@K.model
def part_strip(a=.024, b=.013, r=.0022):
    """Dark strip of small parts still joined, lying as a loop."""
    dark = K.material('actuator_strip', (.06, .09, .085), .5)
    n = 28; line = [(a*cos(2*pi*k/n), b*sin(2*pi*k/n)*(1+.25*cos(4*pi*k/n)), r) for k in range(n-1)]
    return [K.sweep('strip', line, K.circle(r, 10), dark, up=(0, 0, 1))]


@K.model
def white_cap(r=.009, tall=.007, hole=.003):
    """White plastic washer with a high rim."""
    return [K.revolve('cap', [(hole, 0), (r-.0005, 0), (r, .0005), (r, tall-.0005), (r-.0005, tall), (r-.002, tall), (r-.002, .0025), (hole, .0025), (hole, 0)][:-1]+[(hole, 0)], K.material('actuator_white_part', (.92, .91, .88), .45), 32)]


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


# --- t81: a big double open-ended spanner and its place in a foam mat (Neocambrian-UMI-1000, episode 11875, CC BY-NC 4.0: NON-COMMERCIAL)
@K.model
def case_spanner(thick=.0080, head=.0105):
    """Double open-ended spanner 24 x 27 (DIN 3110: 247 long, heads 52 and 57 wide): shaft 24 x 8, heads 10.5 thick, jaws turned by 15 degrees. Lies along y, middle of its under side at 0; one solid."""
    from sims.spanner_in_foam.spanner_in_foam import HEADS, SHAFT
    steel = K.material('actuator_chrome', (.60, .60, .61), .26, .95)
    z0 = (head-thick)/2; y0, y1 = HEADS[1][0], HEADS[0][0]
    o = K.bevel(K.box('shaft', (-SHAFT, y0, z0), (SHAFT, y1, z0+thick), steel), .0016, 2)
    for i, (y, r, jaw, turn) in enumerate(HEADS):
        s = 1 if y > 0 else -1; e = .0014
        d = K.move(K.revolve('head', [(0, 0), (r-e-.0006, 0), (r-.0004, e), (r, e+.0008), (r, head-e-.0008), (r-.0004, head-e), (r-e-.0006, head), (0, head)], steel, 72), (0, y, 0))
        neck = K.extrude('neck', [(-SHAFT, y-s*r*1.25), (SHAFT, y-s*r*1.25), (r*.80, y-s*r*.55), (r*.5, y), (-r*.5, y), (-r*.80, y-s*r*.55)][::s], z0*.6, head-z0*.6, steel)
        o = K.join(K.join(o, neck), d)
        a = K.circle(jaw/2, 32); a = [(x, -.004+min(0, q)) for x, q in a if q <= 1e-9]                  # the jaw's round ground, then straight out
        a = sorted(a); u = a+[(jaw/2, .06), (-jaw/2, .06)]
        slot = K.move(K.extrude('slot', u, -.01, .03, steel), (0, y, 0), (0, 0, (0 if s > 0 else 180)+turn)); o = K.cut(o, slot)
    return [o]


@K.model
def case_foam_mat(size=(.340, .290), thick=.024):
    """Dark grey foam mat with the pocket for the big spanner (its walls are left to the elastic foam: the hole here is wider by that) and the other tools, let in and fixed. Origin under the pocket's middle; top at `thick`."""
    from sims.spanner_in_foam.spanner_in_foam import DEPTH, HEADS, WALL, contour
    foam = K.material('actuator_mat', (.085, .085, .09), .9); x0 = -.105
    m = K.box('mat', (x0, -size[1]/2, 0), (x0+size[0], size[1]/2, thick), foam)
    m = K.cut(m, K.extrude('hole', [tuple(p) for p in contour(WALL+.0002)], thick-DEPTH, thick+.01, foam)); p = [m]
    for i, (y, r, jaw, turn) in enumerate(HEADS):         # the post in each jaw
        s = 1 if y > 0 else -1; w = jaw/2-.0012
        post = K.extrude('post', [(-w, .004), (w, .004), (w, r-.006), (w*.6, r-.0025), (-w*.6, r-.0025), (-w, r-.006)], thick-DEPTH+.0002, thick, foam)
        p.append(K.move(post, (0, y, 0), (0, 0, (0 if s > 0 else 180)+turn)))
    steel, orange, black, green = K.material('actuator_chrome', (.60, .60, .61), .26, .95), K.material('actuator_orange', (.93, .23, .03), .42), K.material('actuator_rod', (.03, .03, .03), .4), K.material('actuator_green', (.02, .38, .12), .3)
    top = thick+.0002
    p += [K.box('t_grip', (-.098, .070, top), (-.034, .086, top+.007), orange, .003, 2), K.box('t_rod', (-.0685, -.085, top), (-.0635, .0698, top+.003), black, .001, 1), K.box('bolt', (-.078, .108, top), (-.055, .120, top+.005), steel, .002, 1)]
    for n, x, l, w in (('small', .066, .125, .0065), ('middle', .118, .155, .0070)):
        q = K.box(n, (x-w, -l/2+.01, top), (x+w, l/2-.01, top+.003), steel, .0008, 1)
        for s in (-1, 1):
            c = K.move(K.extrude('c', K.circle(w*2.1, 28), top, top+.004, steel), (x, s*(l/2-w), 0)); c = K.cut(c, K.move(K.box('j', (-w, -.002 if s > 0 else -.03, 0), (w, .03 if s > 0 else .002, .1), steel), (x, s*(l/2-w), 0), (0, 0, 15))); q = K.join(q, c)
        p.append(q)
    p += [K.box('driver_rod', (.1685, .012, top), (.1725, .090, top+.003), steel, .0008, 1), K.box('driver', (.162, -.065, top), (.179, .0118, top+.006), green, .0025, 2)]
    return p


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
