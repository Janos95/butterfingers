"""Things from HD-EPIC kitchens (measured in the films with their published camera poses; no pictures in here)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T


def _tiled(path, tile=(.2025, .1015), joint=.003, px=1000):
    """White wall tiles in running bond, grey joints. One repeat: two tiles wide, two rows high."""
    w, h = int(2*tile[0]*px), int(2*tile[1]*px)
    y, x = np.mgrid[0:h, 0:w]/px
    row = (y//tile[1]).astype(int)
    u, v = (x+row*tile[0]/2) % tile[0], y % tile[1]
    gap = (u < joint) | (v < joint)
    return T._save(path, np.where(gap[..., None], np.array([.33, .33, .34]), np.array([.86, .87, .88])))


@K.model
def narrow_kitchen(wall=.216, front=-.165, left=-.75, right=.95, ground=-.90):
    """P01's kitchen: a narrow oak worktop (38 cm deep) along a wall of white tiles, 20 x 10 cm; z = 0 is the worktop. Room and cupboard are guesses."""
    from models.room import ceiling, lamps
    oak = K.material('fuse_oak', (.78, .60, .42), .4, image=T.wood(K.TEX/'wood.jpg'))
    white, floor = K.material('fuse_white', (.80, .80, .79), .8), K.material('fuse_floor', (.42, .41, .40), .6)
    tile = K.material('fuse_tiles', rough=.15, image=_tiled(K.TEX/'fuse_tiles.png'))
    parts = [K.box_uv(K.box('worktop', (left, front, -.04), (right, wall-.0005, 0), oak, .003, 2), .6),
             K.box('cupboard', (left+.01, front+.03, ground+.0005), (right-.01, wall-.0005, -.0405), white)]
    back = K.box('tiles', (left-.8, wall, -.05), (right+.8, wall+.01, .62), tile)
    uv = back.data.uv_layers.new(name='UVMap').data
    for f in back.data.polygons:
        for li in f.loop_indices:
            p = back.data.vertices[back.data.loops[li].vertex_index].co
            uv[li].uv = (p.x+.0521)/.405, (p.z-.0245)/.203
    x0, x1, y0, h = left-.8, right+.8, -2.4, 1.6
    parts += [back, K.box('wall_back', (x0-.2, wall+.0101, ground), (x1+.2, wall+.2, h), white),
              K.box('wall_left', (x0-.2, y0, ground), (x0-.0005, wall, h), white),
              K.box('wall_right', (x1+.0005, y0, ground), (x1+.2, wall, h), white),
              K.box('wall_front', (x0-.2, y0-.2, ground), (x1+.2, y0-.0005, h), white),
              K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, wall+.2, ground), floor), ceiling(x0, x1, y0, wall, h)]
    return K.cut_up(parts)+lamps([(-.6, -.7), (.7, -.7), (0., -1.7)], h)


@K.model
def food_bin(size=(.23, .20), high=.19):
    """The brown caddy with a lid that stands left of the food processor."""
    a, b = size[0]/2, size[1]/2
    brown, bag = K.material('fuse_brown', (.24, .18, .15), .45), K.material('fuse_bag', (.72, .80, .74), .5)
    body = K.loft('body', [[(x*s, y*s, z) for x, y in K.rounded_rect((-a, -b), (a, b), .03)] for z, s in ((0, .80), (.004, .82), (.15, .96))], brown)
    rim = K.loft('bag', [[(x*s, y*s, z) for x, y in K.rounded_rect((-a, -b), (a, b), .03)] for z, s in ((.1505, 1.0), (.170, 1.03))], bag)
    lid = K.loft('lid', [[(x*s, y*s, z) for x, y in K.rounded_rect((-a, -b), (a, b), .03)] for z, s in ((.1705, 1.03), (.180, 1.03), (high, .90))], brown)
    return [body, rim, lid]


# The food processor, seen from the worktop: rim of the bowl at RIM, radius 89; its floor 105 lower; a clear chimney in the middle, 29 mm wide, up to 44 below the rim; from it the black drive with ribs and a steel pin.
RIM, FLOOR, CHIMNEY = .307, .202, .263
UP = [(-.0445, .0102), (-.040, .0097), (-.034, .0091), (-.028, .0085), (-.022, .0074), (-.016, .0060), (-.010, .0060),
      (-.004, .0059), (.0010, .0057), (.0018, .0052)]  # height from the rim, how far the ribs reach
CORE, COLLAR = .0036, -.0142                             # the drive's round core at the top; the hub's collar with the slots for the ribs begins here (from the rim), below it the hub is a wide smooth tube
RIBS, RIB, DEEP, PLAY = 4, .0026, .0022, .0004                 # number, width, depth of the ribs; play on every side


def _star(z, r, wide, core, n=RIBS):
    """A cross-section with n ribs that reach r, on a core."""
    out = []
    for k in range(n):
        a = 2*pi*k/n
        b = np.arcsin(min(.95, wide/2/core))
        for rad, t in ((core, -b), (None, -1), (None, 1), (core, b)):
            if rad is None:
                x, y = r, t*wide/2
                out.append((x*cos(a)-y*sin(a), x*sin(a)+y*cos(a), z))
            else:
                out.append((core*cos(a+t), core*sin(a+t), z))
        for u in (.25, .5, .75):
            t = b+(2*pi/n-2*b)*u
            out.append((core*cos(a+t), core*sin(a+t), z))
    return out


@K.model
def black_processor():
    """Food processor without its lid: black base with a knob, clear bowl, drive. Measured in four pictures (+-2): bowl, chimney, height of the drive and of its pin, width of the drive (+-1). Guessed: that it has four ribs, and their depth."""
    black, grey = K.material('fuse_black', (.035, .035, .038), .25), K.material('fuse_dark', (.13, .125, .12), .35)
    steel = K.material('fuse_steel', (.80, .80, .81), .18, .95)
    clear = K.material('fuse_clear', (.80, .84, .88), .06, clear=.93)
    foot = K.loft('base', [[(x*s, y*s-.004, z) for x, y in K.rounded_rect((-.088, -.088), (.088, .094), .055, 10)] for z, s in ((0, .93),
            (.004, .95), (.05, .97), (.110, .94), (.150, .90))], grey)
    collar = K.revolve('collar', [(0, .1505), (.081, .1505), (.088, .158), (.089, .172), (.086, .186), (.080, .1935), (0, .1935)], black, 72)
    knob = K.revolve('knob', [(0, 0), (.020, 0), (.020, .010), (.018, .016), (0, .016)], black, 32)
    K.move(knob, rot=(90, 0, 0))
    K.move(knob, (0, -.0868, .070))
    grip = K.box('knob_bar', (-.003, -.1100, .052), (.003, -.1031, .088), steel, .001, 2)
    wall = [(0, .1940), (.0790, .1940), (.0800, .1950)]
    wall += [(.0800+.009*(z-.195)/(RIM-.195), z) for z in np.linspace(.210, RIM-.001, 9)]+[(.0885, RIM), (.0868, RIM), (.0862, RIM-.001)]
    wall += [(.0770+.0092*(z-FLOOR)/(RIM-FLOOR), z) for z in np.linspace(RIM-.012, FLOOR+.004, 9)]+[(.0755, FLOOR+.001),
            (.073, FLOOR), (.055, FLOOR), (.035, FLOOR), (.019, FLOOR), (.0165, FLOOR+.002), (.0147, FLOOR+.006)]
    wall += [(.0145, z) for z in np.linspace(FLOOR+.018, CHIMNEY-.001, 6)]+[(.0138, CHIMNEY), (.0125, CHIMNEY), (.0125, .1965), (0, .1965)]
    bowl = K.revolve('bowl', wall, clear, 72)
    loop = [(.0862, .291), (.110, .297), (.128, .291), (.135, .270), (.132, .245), (.118, .226), (.100, .219), (.0815, .216)]
    handle = K.sweep('handle', K.smooth([(x, 0, z) for x, z in loop], 5), K.rounded_rect((-.011, -.0055), (.011, .0055), .0045, 4), clear, up=(0, 1, 0))
    K.move(handle, rot=(0, 0, 9))
    shaft = K.revolve('drive', [(0, .1970), (.0110, .1970), (.0110, .240), (.0110, CHIMNEY-.0015), (.0104, CHIMNEY-.0005), (0, CHIMNEY-.0005)], black, 40)
    drive = K.loft('ribs', [_star(RIM+h, r, RIB, max(CORE, r-DEEP) if h < -.017 else CORE) for h, r in UP], black)
    pin = K.revolve('pin', [(0, RIM+.0010), (.0022, RIM+.0010), (.0022, RIM+.006), (.0022, RIM+.0115), (.0014, RIM+.0128), (0, RIM+.0130)], steel, 20)
    return [foot, collar, knob, grip, bowl, handle, K.join(shaft, drive), pin]


HUB = .097                                               # how far below the rim its foot is when it sits


def _crescent(r0, r1, a0, a1, wide, n=14):
    """Outline of a curved blade: the outer edge runs from the hub outwards to its tip at r1, the inner edge back."""
    out, back = [], []
    for i in range(n+1):
        t = i/n
        a = np.radians(a0+(a1-a0)*t)
        r = r0+(r1-r0)*sin(t*pi/2)**.8
        out.append((r*cos(a), r*sin(a)))
        q = max(r-wide*(1-t**3)-.0004, r0*.93 if t < .5 else 0)
        back.append((q*cos(a), q*sin(a)))
    return out+back[::-1]


@K.model
def processor_blade():
    """The knife of the food processor: a black hub, 104 high, with a slim neck to hold it by, and two steel blades, 144 from tip to tip. Outside +-2 from the film; the inside is the drive's shape and .4 of play. z = 0 is its foot."""
    black, steel = K.material('fuse_black', (.035, .035, .038), .25), K.material('fuse_blade_steel', (.80, .80, .82), .22, .9)
    p, seat = PLAY, CHIMNEY-RIM+HUB                      # the shoulder that comes to lie on the chimney
    body = [(.0152, 0), (.036, 0), (.0365, .001), (.0365, .006), (.0345, .008), (.0345, .015), (.0315, .017), (.0305, .030),
            (.027, .040), (.0215, .045), (.0208, .047), (.0190, .058), (.0172, .070), (.0155, .0795), (.0145, .081),
            (.0084, .0815)]
    body += [(.0082, z) for z in (.086, .091, .096, .101, .1055)]+[(.0074, .1065), (.0030, .1065), (.0026, .1055),
            (.0026, HUB+.0024), (0, HUB+.0024),
            (0, seat)]+[(.0152, seat)]+[(.0152, z) for z in np.linspace(seat-.008, .008, 6)]
    ring = [q for q in body if q[0] > 0]                 # a tube: the pin's hole goes through at the top, and below it the socket is cut out
    i = ring.index((.0026, HUB+.0024))
    ring = ring[:i+1]+[(.0026, seat)]+ring[i+1:]
    hub = K.revolve('hub', ring, black, 72)
    lift = HUB                                           # from heights below the rim to heights in the hub, when it sits
    K.cut(hub, K.loft('slots', [_star(lift+h, .0060+p, RIB+2*p, CORE+p) for h in (COLLAR-.002, -.006, .0024)], black))
    K.cut(hub, K.revolve('tube', [(0, -.0545+lift+.002), (.0106+p, -.0545+lift+.002), (.0106+p, -.043+lift),
                                  (.0095+p, -.034+lift), (.0089+p, -.028+lift), (.0078+p, -.022+lift),
                                  (.0066+p, -.0165+lift), (.0064+p, COLLAR+lift), (0, COLLAR+lift)], black, 48))
    low = K.extrude('blade_low', _crescent(.034, .072, 180, 285, .022), -.0016, -.0001, steel)
    high = K.extrude('blade_high', _crescent(.033, .072, 0, 105, .022), .0095, .0110, steel)
    return [hub, low, high]


@K.model
def processor_disc(r=.0785, hole=.024):
    """A slicing disc of the processor, lying on the worktop: black, with radial ridges."""
    black = K.material('fuse_black', (.035, .035, .038), .25)
    return [K.revolve('disc', [(hole, 0), (r-.002, 0), (r, .002), (r, .008), (r-.002, .010), (.055, .0085), (hole+.004, .010), (hole, .009)], black, 56)]


# ---- The small cutlery stand of HD-EPIC P02-20240211-111822, 1558 s: its front is y = 0 and faces -y (the person), x runs along it, z = 0 is the worktop.
ARM, REACH, WIRE, APART = .2120, .040, .0017, .032        # height of the hooks where they leave the wood, how far they stick out, their radius, their distance


@K.model
def beech_stand(rise=.0035):
    """Beech block, 120 x 30 x 234, on a foot that reaches 30 to the front, with four steel hooks. Measured (+-3): the block, the foot, the hooks' distance, height and length. Guessed: the wire's thickness (3.4) and that the hooks rise a little."""
    wood, steel = K.material('fuse_beech', (.80, .62, .44), .5, image=T.wood(K.TEX/'wood.jpg')), K.material('fuse_hook', (.86, .86, .87), .15, .95)
    block = K.box_uv(K.extrude('block', K.rounded_rect((-.060, .010), (.060, .234), .007, 5), -.030, 0, wood, .0015, 2, axes='xzy'), .3)
    foot = K.box_uv(K.box('foot', (-.060, -.030, 0), (.060, .030, .0099), wood, .0012, 2), .3)
    if max(v.co.y for v in block.data.vertices) < .005:
        K.move(block, (0, .030, 0))
    parts = [block, foot]
    for i in range(4):
        x = (i-1.5)*APART
        path = [(x, -.0001, ARM), (x, -.012, ARM+rise*.3), (x, -.026, ARM+rise*.65), (x, -REACH+.0012, ARM+rise*.97), (x, -REACH, ARM+rise)]
        hook = K.sweep(f'hook_{i}', path[:4], K.circle(WIRE, 12), steel, up=(1, 0, 0))
        parts.append(K.bevel(hook, .0008, 2, 60))
    return parts


SLOT = (.0046, .020, .005)                               # the slot in every handle: width, length, wood above it


def _handle(name, long, wide, thick, slot=SLOT, narrow=.8):
    """Black handle that hangs: z = 0 is the upper end of its slot, y = 0 the middle of its thickness."""
    black = K.material('fuse_handle', (.045, .04, .042), .3)
    top, low = slot[2], slot[2]-long
    a, b = wide/2, wide/2*narrow
    out = [(a*cos(t), top-a*.8*(1-sin(t))) for t in np.linspace(0, pi, 13)]
    out = out+[(-a, top-.03), (-b, low+.012), (-b*.8, low), (b*.8, low), (b, low+.012), (a, top-.03)]
    h = K.extrude(name, out, -thick/2, thick/2, black, .0016, 3, axes='xzy')
    hole = K.extrude('slot', K.rounded_rect((-slot[0]/2, -slot[1]), (slot[0]/2, 0), slot[0]/2-.0002, 6), -.02, .02, black, axes='xzy')
    return K.cut(h, hole)


def _sheet(name, stations, mat, thick=.0014, n=9):
    """Bent sheet steel along z: stations of (z, half width, y of its middle line, how deep it is hollow)."""
    loops = []
    for z, a, y, deep in stations:
        us = np.linspace(-1, 1, n)
        front = [(a*u, y+deep*(1-u*u), z) for u in us]
        back = [(a*u*.98, y+deep*(1-u*u)+thick, z) for u in us[::-1]]
        loops.append(front+back)
    return K.loft(name, loops, mat)


def _steel():
    return K.material('fuse_cutlery', (.80, .80, .82), .2, .9)


@K.model
def table_knife():
    """Butter knife with a black handle: 207 long, the handle 113 x 20 (+-3), a slot of 4.6 x 20 (+-1) in its end; the blade 17.5 wide with a round tip. Guessed: the handle is 8.5 thick."""
    h = _handle('handle', .113, .020, .0085)
    z0, z1, r = -.1081, -.202, .00875
    tip = [(r*cos(t), z1+.012+.012*sin(t)) for t in np.linspace(pi, 2*pi, 13)]
    blade = K.extrude('blade', tip+[(r, z0-.008), (.0062, z0), (-.0062, z0), (-r, z0-.008)], -.0008, .0008, _steel(), .0003, 1, axes='xzy')
    return [h, blade]


@K.model
def hanging_fork():
    h = _handle('handle', .118, .020, .0085)
    z0 = -.1131
    head = _sheet('head', [(z0, .0045, -.001, 0), (z0-.014, .0036, -.0015, .0002), (z0-.024, .0050, -.001, .0006),
                           (z0-.034, .0105, .001, .0012), (z0-.042, .0120, .002, .0014), (z0-.060, .0120, .0015, .0012),
                           (z0-.082, .0112, -.003, .0006)], _steel())
    for x in (-.0058, 0, .0058):
        K.cut(head, K.box('gap', (x-.0013, -.02, z0-.10), (x+.0013, .02, z0-.045), _steel()))
    return [h, head]


@K.model
def hanging_spoon(k=1.):
    """k = 1: a table spoon with a bowl of 36 x 56; .72: a tea spoon."""
    long = .115 if k > .9 else .092
    h = _handle('handle', long, .020 if k > .9 else .0165, .0085 if k > .9 else .0075)
    z0, a, b = SLOT[2]-long-.0001, .018*k, .028*k
    st = [(z0, .0045*k**.5, -.001, 0), (z0-.010*k, .0034*k**.5, -.0015, .0002)]
    c = z0-.018*k-b
    st += [(c+b*np.cos(t), max(a*np.sin(t)**.8, .0034*k**.5 if t < 1 else .002), -.0045-.0015*np.cos(t),
            .0002+.0062*k*np.sin(t)**1.2) for t in np.linspace(.25, pi-.12, 11)]
    return [h, _sheet('bowl', st, _steel())]


TURN_WALL = 25.                                          # how the kitchen's wall stands to the stand (degrees)


@K.model
def grey_sink_corner(wall=.195, ground=-.90):
    """The corner of P02's kitchen: grey worktop, wall behind, sink with a wire drying rack to the left, microwave to the right. All fixed. Rack and microwave +-2 cm; wall, cupboard and room are guesses."""
    from models.room import ceiling, lamps
    top, white = K.material('fuse_grey_top', (.60, .62, .60), .35), K.material('fuse_cream', (.74, .73, .70), .8)
    floor = K.material('fuse_floor', (.42, .41, .40), .6)
    dark, wire = K.material('fuse_tray', (.16, .17, .19), .5), K.material('fuse_wire', (.30, .31, .33), .35, .6)
    steel, glass = K.material('fuse_sink', (.66, .67, .69), .3, .8), K.material('fuse_micro', (.10, .105, .115), .2)
    x0, x1, y0, h = -1.3, 1.3, -2.3, 1.6
    P = [K.box('worktop', (x0, -.43, -.04), (x1, wall-.0005, 0), top, .003, 2),
         K.box('cupboard', (x0+.01, -.40, ground+.0005), (x1-.01, wall-.0005, -.0405), white),
         K.box('wall_back', (x0-.2, wall, ground), (x1+.2, wall+.2, h), white),
         K.box('wall_left', (x0-.2, y0, ground), (x0-.0005, wall-.0005, h), white),
         K.box('wall_right', (x1+.0005, y0, ground), (x1+.2, wall-.0005, h), white),
         K.box('wall_front', (x0-.2, y0-.2, ground), (x1+.2, y0-.0005, h), white),
         K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, wall+.2, ground-.0005), floor), ceiling(x0, x1, y0, wall, h)]
    # the rack: a dark tray and a wire frame; its right side runs from the wall to the front, 7 to 13 cm left of the stand
    rx, ry0, ry1 = -.150, -.195, .125
    P += [K.box('steel_top', (rx-.62, -.36, .0002), (rx+.02, ry1+.03, .004), steel, .001, 1),
          K.box('tray', (rx-.40, ry0, .0045), (rx-.012, ry1, .022), dark, .004, 2)]
    for j, z in enumerate((.052, .100)):
        P.append(K.sweep(f'rim_{j}',
                         [(x, y, z) for x, y in K.rounded_rect((rx-.41, ry0-.01), (rx, ry1+.01), .04, 6)]+[(rx, ry1-.031, z)],
                         K.circle(.002, 6), wire, up=(0, 0, 1)))
    for i, y in enumerate(np.linspace(ry0+.05, ry1-.05, 6)):
        P.append(K.box(f'post_{i}', (rx-.0045, y-.0015, .0225), (rx-.0021, y+.0015, .101), wire))
    for i, x in enumerate(np.linspace(rx-.36, rx-.05, 8)):
        P.append(K.box(f'bar_{i}', (x-.0015, ry1+.0055, .0225), (x+.0015, ry1+.0079, .101), wire))
    P += [K.box('microwave', (.285, -.195, .008), (.66, wall-.02, .262), glass, .006, 2),
          K.box('micro_front', (.279, -.197, .010), (.2845, -.150, .260), steel, .001, 1)]
    P = K.cut_up(P)
    for q in P:
        K.move(q, rot=(0, 0, TURN_WALL))
    return P+lamps([(-.5, -.8), (.6, -.8), (0., -1.7)], h)


@K.model
def glass_jar():
    """Clip-top glass jar with a blue lid, 100 across, 158 high, full of something white. Its glass is drawn solid."""
    teal, blue = K.material('glass_jar', (.42, .62, .64), .12), K.material('fuse_jar_lid', (.16, .52, .60), .15)
    steel = K.material('fuse_hook', (.86, .86, .87), .15, .95)
    return [K.revolve('jar', [(0, 0), (.044, 0), (.048, .004), (.048, .105), (.044, .118), (.044, .126), (0, .126)], teal, 48),
            K.revolve('ring', [(0, .1265), (.050, .1265), (.051, .130), (.050, .134), (0, .134)], steel, 48),
            K.revolve('lid', [(0, .1345), (.051, .1345), (.053, .140), (.050, .150), (.040, .154), (.036, .151), (0, .151)], blue, 48)]


@K.model
def wooden_paper_roll():
    """Kitchen paper on a wooden holder."""
    paper, wood = K.material('fuse_paper', (.88, .88, .87), .9), K.material('fuse_orange_wood', (.70, .42, .20), .4)
    return [K.revolve('foot', [(0, 0), (.064, 0), (.066, .004), (.064, .014), (0, .014)], wood, 48),
            K.revolve('roll', [(.020, .0145), (.057, .0145), (.057, .236), (.020, .236)], paper, 48),
            K.revolve('pole', [(0, .0145), (.0125, .0145), (.0125, .262), (.009, .268), (.0125, .280), (.0125, .292), (.008, .302), (0, .304)], wood, 24)]
