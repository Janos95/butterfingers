"""The white tiled kitchen with a gas range (TRI, October 2023)."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


def _tile_wall(path):
    """Cream glazed tiles, 4 by 4 in one image, light joints."""
    from models import textures as T
    n = 1024
    y, x = np.mgrid[0:n, 0:n]
    r = np.random.default_rng(17).random((4, 4))
    rgb = T._mix([.80, .79, .73], [.88, .87, .82], np.clip(.4*r[y*4//n, x*4//n]+.6*T._noise(n, n, (7, 7), 4), 0, 1))
    h = n/4
    e = np.minimum(np.minimum(x % h, h-1-x % h), np.minimum(y % h, h-1-y % h))
    return T._save(path, T._mix([.66, .64, .57], rgb, np.clip((e-3)/3, 0, 1)))


def _dial_print(path):
    """The letters round the oven dial, black on white; the dial's middle in the middle of the picture, 116 mm wide."""
    from PIL import Image, ImageDraw, ImageFont
    n = 928
    im = Image.new('RGB', (n, n), (226, 228, 226))
    p = ImageDraw.Draw(im)
    big, small = ImageFont.load_default(34), ImageFont.load_default(26)
    for text, a, font in (('OFF', 0, big), ('WM', 38, small), ('200', 62, big), ('250', 77, big), ('300', 92, big),
                          ('350', 107, big), ('400', 122, big), ('450', 138, big), ('500', 153, big), ('BROIL', 180, small),
                          ('CLEAN', -92, small)):
        q = radians(a)                                   # counted to the left from the top, as one sees it
        p.text((n/2-sin(q)*320, n/2-cos(q)*(300 if a in (0, 180) else 310)), text, fill=(38, 38, 40), font=font, anchor='mm')
        if 60 < a < 160:
            p.line([(n/2-sin(q+.13)*245, n/2-cos(q+.13)*245), (n/2-sin(q+.13)*268, n/2-cos(q+.13)*268)], fill=(38, 38, 40), width=4)
    im.save(path)
    return path


DIAL, TILT = (.8674, -.1303, .228), 19.4                 # middle of the dial on the panel; how far the panel leans back


@K.model
def range_kitchen(top=.022, grate=.0400, ground=-.72, wall=.998, turn=8., hood=.73, upper=.694, nubs=0., door=False):
    """A white gas range in a row of white cupboards under a tiled wall. x points into the wall, y to the left as one stands before it, z = 0 the foot of the recorded arm. `top`: the hob, `grate`: top of the four
    grates. On the leaning panel at the back sits the moving part 'dial', the oven's: positive angles turn it to the left, at 0 its mark stands `turn` degrees left of OFF.
    `hood`: front of the range hood; the real one reaches out to .545, where the arm needs room to wait above the stove. `upper`: front of the
    cupboards above the counters (real: .694), for the same reason.
    `nubs`: height of the raised points of the grates on which pans stand (0: none). `door`: dark room behind the open doorway on the left."""
    white, grey = K.material('range_white', (.86, .87, .87), .25), K.material('range_grey', (.40, .42, .44), .4)
    black = K.material('range_iron', (.045, .045, .05), .55)
    paint, cream = K.material('cupboard_white', (.80, .81, .80), .45), K.material('kitchen_wall', (.80, .80, .78), .8)
    tile = K.material('cream_tiles', rough=.2, image=_tile_wall(K.TEX/'cream_tiles17.jpg'))
    floor, lamp = K.material('kitchen_floor', (.42, .40, .37), .5), K.material('hood_lamp', (1., .93, .78), .5, emit=7.)
    glass, ivory = K.material('clock_glass', (.02, .02, .025), .15), K.material('dial_ivory', (.80, .74, .58), .4)
    steel = K.material('knob_steel', (.72, .72, .70), .3, .8)
    a, b, f = -.395, .365, .335                          # the range from right to left, its front
    slope = np.tan(radians(TILT))
    at = lambda z: DIAL[0]+slope*(z-DIAL[2])             # the panel's face
    parts = [K.box('range', (f, a, ground+.10), (.905, b, top), white, .006, 2),
             K.box('range_foot', (f+.05, a+.01, ground+.0002), (.905, b-.01, ground+.0999), black)]
    side = [(at(.150), .150), (at(.283), .283), (at(.283)+.012, .2945), (at(.283)+.030, .2965), (.9900, .2965),
            (.9900, ground+.2), (.9055, ground+.2), (.9055, .150)]
    parts.append(K.extrude('panel', side, a, b, white, axes='xzy'))
    # what is printed or let into the panel: thin plates that stand .4 mm proud
    lean = lambda ob, y, z, out=0.: K.move(ob, (at(z)-out*cos(radians(TILT)), y, z+out*sin(radians(TILT))), (0, TILT, 0))         # built on x = 0, facing -x
    sheet = K.box('dial_print', (-.0004, -.058, -.052), (.0006, .058, .052), K.material('dial_print', rough=.35, image=_dial_print(K.TEX/'dial_print17.png')))
    K.fit_uv(sheet, (.058, -.058), (-.058, .058), (1, 2))
    parts.append(lean(sheet, DIAL[1], DIAL[2]))
    parts += [lean(K.box('clock', (-.0008, -.031, -.0095), (.0006, .031, .0095), glass), .012, .245),
              lean(K.box('clock_frame', (-.0004, -.074, -.028), (.0006, .074, .028), K.material('frame_white', (.90, .90, .87), .35)), .010, .238)]
    parts[-1] = K.cut(parts[-1], lean(K.box('gap', (-.01, -.0312, -.0097), (.01, .0312, .0097), white), .012, .245))
    parts += [lean(K.box(f'key_{i}', (-.0010, -.007, -.005), (.0006, .007, .005), grey), y,
                   z) for i, (y, z) in enumerate(((.066, .250), (.066, .232), (.030, .224), (-.006, .224), (-.048, .250), (-.048, .232)))]
    for u0, u1 in ((.378, .603), (.607, .832)):          # four grates
        for v0, v1 in ((-.349, -.092), (.061, .318)):
            n, m = (u0+u1)/2, (v0+v1)/2
            w, tag = .012, f'{u0:.1f}{v0:.1f}'
            ring = K.box('grate_'+tag, (u0, v0, top+.0002), (u1, v1, grate-.006), black, .003, 1)
            K.cut(ring, K.box('hole', (u0+w, v0+w, top-.01), (u1-w, v1-w, grate+.01), black))
            for k in range(8):
                q = k*pi/4+pi/8
                c, s = cos(q), sin(q)
                r = min((u1-n-.006)/max(abs(c), 1e-6), (v1-m-.006)/max(abs(s), 1e-6))
                bar = K.box('bar', (.040, -.0035, grate-.011), (r, .0035, grate), black, .0015, 1)
                if nubs:                                 # flat on top from 46 to 84 mm, sloping down to the frame
                    bar = K.extrude('bar',
                                    [(.034, grate-.011), (r, grate-.011), (r, grate), (.090, nubs-.001), (.084, nubs), (.046, nubs), (.040, nubs-.002)],
                                    -.0035, .0035, black, axes='xzy')
                K.join(ring, K.move(bar, (n, m, 0), (0, 0, np.degrees(q))))
            parts.append(ring)
            parts.append(K.move(K.revolve('burner_'+tag,
                                          [(0, 0), (.036, 0), (.036, .007), (.030, .008), (.030, .0115), (.027, .0125), (0, .0125)],
                                          black, 40), (n, m, top+.0002)))
    parts += [K.move(K.revolve(f'tap_{i}', [(0, 0), (.021, 0), (.018, .022), (0, .024)], white, 32), (f-.0002, y, top-.075),
                     (0, -90, 0)) for i, y in enumerate((-.32, -.22, -.12, .13, .23, .31))]
    parts += [K.box('oven_door', (f-.022, a+.02, ground+.24), (f-.0002, b-.02, top-.13), white, .006, 2),
              K.box('oven_bar', (f-.052, a+.08, top-.185), (f-.0222, b-.08, top-.160), white, .006, 2)]
    # counters and cupboards on both sides
    for n, (v0, v1) in dict(left=(b+.004, 1.45), right=(-1.25, a-.004)).items():
        parts += [K.box('counter_'+n, (f+.012, v0, -.010), (wall-.0002, v1, top+.004), tile, .003, 1),
                  K.box('cupboard_'+n, (f+.035, v0, ground+.0002), (wall-.0002, v1, -.0102), paint)]
        K.box_uv(parts[-2], .432)
        k = max(1, round((v1-v0)/.42))
        for i in range(k):
            y0, y1 = v0+(v1-v0)*i/k, v0+(v1-v0)*(i+1)/k
            parts += [K.box(f'door_{n}{i}', (f+.017, y0+.006, ground+.12), (f+.0348, y1-.006, -.030), paint, .004,
                            2), K.move(K.revolve(f'pull_{n}{i}', [(0, 0), (.006, 0), (.006, .010), (.014, .016), (.012, .025), (0, .027)], steel, 24),
                            (f+.0168, y1-.05, -.09), (0, -90, 0))]
    # wall, cupboards above, hood
    back = K.box('back_wall', (wall, -2.4, ground), (wall+.10, 1.45, 1.70), tile)
    K.box_uv(back, .432)
    parts.append(back)
    for n, (v0, v1) in dict(left=(b+.030, 1.45), right=(-1.25, a-.030)).items():
        parts.append(K.box('upper_'+n, (upper, v0, .497), (wall-.0002, v1, 1.55), paint, .003, 1))
        k = max(1, round((v1-v0)/.42))
        for i in range(k):
            y0, y1 = v0+(v1-v0)*i/k, v0+(v1-v0)*(i+1)/k
            parts += [K.box(f'upper_door_{n}{i}', (upper-.018, y0+.005, .505), (upper-.0002, y1-.005, 1.54), paint, .004,
                            2), K.move(K.revolve(f'upper_pull_{n}{i}', [(0, 0), (.006, 0), (.006, .010), (.014, .016), (.012, .025), (0, .027)], steel, 24),
                            (upper-.0182, y0+.045, .56), (0, -90, 0))]
    parts += [K.box('hood', (hood, a-.020, .650), (wall-.0002, b+.020, .800), white, .004, 2),
              K.box('hood_lamp', (.79, a+.20, .6440), (.93, b-.20, .6498), lamp),
              K.box('upper_middle', (.694, a-.020, .8002), (wall-.0002, b+.020, 1.55), paint, .003, 1)]
    if door:
        dim = K.material('next_room', (.36, .38, .40), .9, emit=.35)
        parts += [K.box('next_room', (-.75, 1.90, ground), (.45, 1.95, 1.70), dim),
                  K.box('next_room_l', (.4502, 1.5502, ground), (.50, 1.95, 1.70), dim),
                  K.box('next_room_r', (-.80, 1.5502, ground), (-.7502, 1.95, 1.70), dim),
                  K.box('next_room_top', (-.75, 1.5502, 1.7002), (.45, 1.95, 1.75), dim),
                  K.box('next_room_floor', (-.75, 1.5502, ground-.06), (.45, 1.95, ground-.0002), dim)]
    parts += [K.box('floor', (-2.3, -2.4, ground-.06), (wall+.1, 1.55, ground-.0002), floor),
              K.box('left_wall', (.30, 1.4502, ground), (wall-.0002, 1.55, 1.70), cream),
              K.box('front_wall', (-2.4, -2.4, ground), (-2.3002, 1.55, 1.70), cream),
              K.box('left_wall_2', (-2.3, 1.4502, ground), (-.62, 1.55, 1.70), cream),
              K.box('right_wall', (-2.3, -2.5, ground), (wall+.1, -2.4002, 1.70), cream),
              K.box('ceiling', (-2.4, -2.5, 1.7002), (wall+.1, 1.55, 1.78), cream),
              K.box('ceiling_lamp', (-1.3, -.9, 1.66), (-.7, .1, 1.70), K.material('tube17', (1., .97, .92), .5, emit=9.), .004, 1)]
    # the dial, built with z along its axle: a flat skirt and a ridge across it
    r = .0255
    skirt = K.revolve('dial', [(0, .0012), (r-.001, .0012), (r, .0025), (r-.0008, .0085), (r-.004, .0100), (0, .0085)], ivory, 72)
    # 11 mm wide on top, 13 where the jaws hold it, wider at the foot; points every 4 mm, so that the jaws cannot sink in between them
    half = [(.0092, .0070), (.0074, .0105), (.0065, .0145), (.0062, .0180), (.0060, .0210), (.0058, .0240), (.0056, .0266), (.0052, .0276), (.0044, .0280)]
    ends = [(-.0235, .0008), (-.0229, 0)]
    along = ends+[(-.0229+.0458*k/11, 0) for k in range(1, 11)]+[(-y, d) for y, d in ends[::-1]]
    ridge = K.loft('ridge', [[(x-d, y, z-d) for x, z in half]+[(-x+d, y, z-d) for x, z in half[::-1]] for y, d in along], ivory)
    K.join(skirt, ridge)
    K.join(skirt, K.box('mark', (-.0008, .0140, .0270), (.0008, .0215, .02815), black))
    # y of the drawing is up along the panel, z out of it
    m = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)                  # drawing x -> -y (to the right), y -> z, z -> -x
    c, s = cos(radians(turn)), sin(radians(turn))
    m = np.array([[cos(radians(TILT)), 0, sin(radians(TILT))], [0, 1, 0],
                  [-sin(radians(TILT)), 0, cos(radians(TILT))]]) @ m @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    for v in skirt.data.vertices:
        v.co = tuple(m @ np.array(v.co))
    skirt.name = 'dial'
    skirt.location = DIAL
    parts.append(skirt)
    return parts, dict(dial=dict(joint='hinge', axis=[float(x) for x in m[:, 2]], limits=[-.02, radians(290)], q0=0.))


@K.model
def aluminium_saucepan(r=.0813, height=.090, wall=.0018, handle=.222, root=False, n=96):
    """Worn aluminium saucepan, brown inside, with a flat black handle towards +x. `root`: the handle as seen from near: flared and deep where it meets the pan."""
    out, brown, black = K.material('pan_alu', (.50, .47, .42), .42, .75), K.material('pan_burnt', (.50, .40, .26), .55, .3), K.material('pan_black', (.04, .04, .045), .5)
    pot = K.revolve('saucepan', [(0, 0), (r-.012, 0), (r-.004, .004), (r-.0008, height-.004), (r+.0012, height-.0012), (r+.0008, height), (r-wall, height-.0008), (r-wall-.003, .008), (r-wall-.012, .0030), (0, .0030)], out, n)
    K.paint(pot, brown, lambda c, n: .0025 < c.z < height-.001 and (n.xy.dot(c.xy) < -1e-6 or n.z > .5 and c.z < .02))        # only inside: outside the normal points away from the axis
    grip = K.extrude('pan_handle', [(r-.0014, -.012), (r+.020, -.009), (handle-.012, -.013), (handle, -.008), (handle, .008), (handle-.012, .013), (r+.020, .009), (r-.0014, .012)], height-.022, height-.008, black, .003, 2)
    if root:
        shape = [(-.0014, .0188, .046), (.004, .0160, .044), (.008, .0141, .041), (.012, .0129, .037), (.016, .0122, .032), (.021, .0118, .028), (.026, .0117, .026), (.036, .0116, .024)]
        shape += [(x, .0116+.0016*(x-.036)/.07, .024-.003*(x-.036)/.07) for x in (.090,)]+[(handle-r-.004, .0126, .021), (handle-r, .0085, .017)]
        loops = []
        for x, w, low in shape:                          # points every 4 to 6 mm up and down as well
            z0, z1, c = height-low, height-.008, .0025
            up = [(w-c, z0)]+[(w, z0+c+(z1-z0-2*c)*k/7) for k in range(8)]+[(w-c, z1)]
            loops.append([(r+x, y, z) for y, z in up]+[(r+x, -y, z) for y, z in up[::-1]])
        grip = K.loft('pan_handle', loops, black)
    return [K.join(pot, grip)]


def _stripes(path):
    """The tissue box's paper: wavy upright stripes, brown, grey and beige."""
    from models import textures as T
    n = 768
    y, x = np.mgrid[0:n, 0:n]/n
    u = (x+.055*np.sin(2*pi*y*1.1+.6)+.02*np.sin(2*pi*(2*y+x))) % 1
    rgb = np.empty((n, n, 3))
    rgb[:] = (.66, .60, .54)
    for a, b, c in ((.02, .09, (.20, .15, .14)), (.09, .15, (.42, .41, .42)), (.27, .36, (.34, .33, .35)),
                    (.36, .41, (.24, .17, .15)), (.41, .55, (.74, .67, .58)), (.55, .60, (.36, .27, .24)),
                    (.68, .77, (.45, .44, .45)), (.77, .84, (.22, .17, .16)), (.84, .92, (.60, .50, .42))):
        rgb[(u >= a) & (u < b)] = c
    return T._save(path, rgb)


@K.model
def tissues(size=(.1075, .1060, .1335)):
    """Tissue cube with an oval opening; one white tissue stands out of it and hangs over the +y side."""
    paper = K.material('tissue_paper', rough=.7, image=_stripes(K.TEX/'tissue_stripes17.jpg'))
    white, dark = K.material('tissue_white', (.90, .90, .87), .9), K.material('tissue_dark', (.05, .045, .04), .9)
    a, b, h = size[0]/2, size[1]/2, size[2]
    body = K.box('tissue_box', (-a, -b, 0), (a, b, h), paper, .0015, 2)
    K.box_uv(body, .120)
    slot = lambda k, z0, z1, m: K.extrude('slot', K.oval(0, 0, .036*k, .021*k, .021*k, 2., 40), z0, z1, m)
    K.cut(body, slot(1, h-.030, h+.01, dark))
    parts = [body, slot(.97, h-.029, h-.0285, dark)]
    # the tissue: a crumpled strip 5 mm thick, from the opening up, over the edge and down
    path = [(-.004, h-.026), (-.002, h-.004), (.004, h+.014), (.018, h+.021), (.034, h+.015), (b-.008, h+.0095),
            (b+.0015, h+.0065), (b+.0055, h-.002), (b+.0045, h-.014), (b+.0036, h-.030), (b+.0034, h-.046)]
    path = K.smooth(path, 3)
    n, rng = len(path), np.random.default_rng(5)
    loops = []
    for i, (y, z) in enumerate(path):
        s = i/(n-1)
        w = .013+.030*min(1, s*1.9)-.010*max(0, s-.75)*4*.6
        d = np.array(path[min(i+1, n-1)])-np.array(path[max(i-1, 0)])
        d = np.array([-d[1], d[0]])/np.linalg.norm(d)                       # out of the sheet, away from the box
        up, m = [], 13
        for k in range(m):
            x = w*(2*k/(m-1)-1)
            up.append((x-.012*min(1, 1.5*s), x, .0016+.0011*sin(9*x/w+2.5*s)*(1-.5*s)+.0009*(1+cos(17*x/w-4*s))/2))
        out = [(x, y+d[0]*t, z+d[1]*t) for x, _, t in up]
        inn = [(x, y-d[0]*.0012, z-d[1]*.0012) for x, _, t in up[::-1]]
        loops.append(out+inn)
    parts.append(K.loft('tissue', loops, white))
    return parts


@K.model
def aluminium_lid(r=.0790, knob=.0290, n=112):
    """Aluminium pot lid, 16 cm, with a bead round its skirt and a black knob: a rounded triangle that grows towards its end. z = 0 the skirt's open edge, z up through the knob."""
    alu, black = K.material('lid_alu', (.56, .56, .53), .34, .85), K.material('lid_knob', (.025, .025, .028), .3)
    top = .0235
    side = [(r-.0006, 0), (r, .0008), (r, .0050), (r, .0092), (r+.0011, .0106), (r+.0014, .0122), (r+.0010, .0138),
            (r, .0150), (r-.0002, .0185), (r-.0014, .0214), (r-.0042, top-.0004)]
    face = [(q, top+.0016*(1-(q/r)**2)) for q in (.070, .062, .054, .046, .038, .030, .022, .014, .007)]
    inner = [(0, top+.0004), (.030, top+.0001), (.060, top-.0007), (r-.0060, top-.0018), (r-.0026, top-.0036),
             (r-.0013, .0150), (r-.0013, .0050), (r-.0013, .0004)]
    lid = K.revolve('lid', side+face+[(0, top+.0016)]+inner, alu, n)
    z0, z1 = top+.0012, top+.0016+knob
    def ring(w, z):                                      # a rounded triangle, w from a flat to the corner across; flats with a point every 4 mm
        rho = .19*w
        d = (w-2*rho)/1.5
        out = []
        for k in range(3):
            t = 2*pi*k/3
            c = np.array([d*cos(t), d*sin(t)])
            out += [tuple(c+rho*np.array([cos(t+q), sin(t+q)])) for q in np.linspace(-pi/3, pi/3, 7)]
            p, t2 = np.array(out[-1]), t+2*pi/3
            e = d*np.array([cos(t2), sin(t2)])+rho*np.array([cos(t2-pi/3), sin(t2-pi/3)])
            out += [tuple(p+(e-p)*j/4) for j in (1, 2, 3)]
        return [(x, y, z) for x, y in out]
    width = lambda z: .0136+(.0211-.0136)*(z-z0)/(z1-z0)
    zs = list(np.linspace(z0, z1-.0012, 9))
    grip = K.loft('lid_knob', [ring(width(z), z) for z in zs]+[ring(width(z1)-.0010, z1-.0003), ring(width(z1)-.0030, z1)], black)
    return [K.join(lid, grip)]


@K.model
def white_rack(size=(.426, .298, .118), inset=.026, wall=.0030):
    """White plastic dish basket: walls that lean out, with arched windows, a floor full of holes and, at the -x end, a row of curved ribs that run from the end wall down to the floor."""
    white = K.material('rack_white', (.86, .86, .83), .4)
    a, b, h = size[0]/2, size[1]/2, size[2]
    R = .028
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), max(R-d*.4, .008), 6)]
    foot = .012                                          # height of the floor
    loops = [ring(inset, 0), ring(inset*(1-.5), h*.5), ring(.010, h-.006), ring(.0004, h-.005), ring(0, h-.002),
             ring(.0015, h), ring(.0110, h), ring(.010+wall+.0004, h-.004), ring(inset*.5+wall, h*.5),
             ring(inset+wall, foot), ]
    tub = K.loft('dish_rack', loops, white)              # closed at both ends: the floor is foot thick, hollowed below
    K.cut(tub, K.box('under', (-a+inset+.006, -b+inset+.006, -.01), (a-inset-.006, b-inset-.006, foot-.0035), white))
    tool = None
    def add(ob):
        nonlocal tool
        tool = ob if tool is None else K.join(tool, ob)
    arch = lambda w, z0, z1, n=8: [(-w, z0), (w, z0)]+[(w*cos(pi*k/n), z1-w+w*sin(pi*k/n)) for k in range(n+1)]
    # windows: a wide arch with a rounded tongue standing in it
    for sy in (-1, 1):
        for k in range(6):
            x = -.140+.056*k
            add(K.move(K.extrude('window', arch(.020, .030, .096), sy*(b-inset/2)-.030, sy*(b-inset/2)+.030, white, axes='xzy'), (x, 0, 0)))
    for k in range(4):
        y = -.084+.056*k
        add(K.move(K.extrude('window', arch(.020, .030, .096), a-inset/2-.030, a-inset/2+.030, white, axes='yzx'), (0, y, 0)))
    K.cut(tub, tool)
    tool = None
    for i in range(9):
        for k in range(8):
            x, y = -.010+.0215*i, -.0955+.0260*k+(.013 if i % 2 else 0)
            if y < b-inset-.014:
                add(K.move(K.revolve('hole', [(0, -.01), (.0082, -.01), (.0082, .03), (0, .03)], white, 14), (x, y, 0)))
    K.cut(tub, tool)
    parts = [tub]
    for sy in (-1, 1):                                   # tongues
        for k in range(6):
            tongue = K.extrude('tongue', arch(.009, 0, .044), -.0013, .0013, white, axes='xzy')
            z = .0295
            parts.append(K.move(tongue, (-.140+.056*k, sy*(b-inset*(1-(z+.02)/h)-wall*.5-.0004), z), (sy*-12.4, 0, 0)))
    for k in range(4):
        z = .0295
        parts.append(K.move(K.extrude('tongue', arch(.009, 0, .044), -.0013, .0013, white, axes='yzx'),
                            (a-inset*(1-(z+.02)/h)-wall*.5-.0004, -.084+.056*k, z), (0, 12.4, 0)))
    x0, x1 = -a+.012, -a+.165                            # ribs
    curve = [(x0+(x1-x0)*s, foot+(h-.020-foot)*(1-s)**2.2) for s in np.linspace(0, 1, 15)]
    prof = [(x0, h-.034)]+[(max(x, x0), z) for x, z in curve]
    low = [(x, max(z-.016, foot-.001)) for x, z in curve[::-1]]
    n = 14
    for k in range(n):
        y = -b+inset+.014+(2*b-2*inset-.028)*k/(n-1)
        rib = K.extrude('rib', prof[1:]+low, y-.0014, y+.0014, white, axes='xzy')
        parts.append(rib)
    for i, p in enumerate(parts[1:]):
        p.name = f'rack_{i}'
    return parts


@K.model
def grey_mat(size=(.200, .175, .009)):
    """Grey quilted pot holder."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), .030, 6)]
    return [K.loft('pot_mat', [ring(.003, 0), ring(0, h*.35), ring(.001, h*.8), ring(.006, h)], K.material('mat_grey', (.36, .34, .31), .9))]
