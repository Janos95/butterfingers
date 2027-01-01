"""DROID's RAIL, December 2023, a small meeting room with a round table and whiteboard things on it; September 2023, coloured blocks on a red desk."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.lab_tableware import _weave


def _brown_oak(path):
    """Brown oak veneer, grain along u, a few pale bands along it."""
    n = 2048
    v = np.linspace(0, 1, n, endpoint=False)[:, None]+.05*T._noise(n, n, (5, 2), 4)
    rings = .5+.5*np.sin(2*np.pi*13*v+7*T._noise(n, n, (4, 1), 3))
    streak, pores = T._noise(n, n, (140, 3), 4), T._noise(n, n, (600, 16), 2)
    rgb = T._mix([.67, .535, .375], [.545, .410, .270], np.clip(.40*rings+.75*(streak-.18), 0, 1))
    pale = sum(np.exp(-((v-c+.02*T._noise(n, n, (2, 1), 9))/.006)**2) for c in (.08, .21, .37, .52, .68, .83))
    rgb = rgb+(np.array([.80, .68, .50])-rgb)*np.clip(.75*pale, 0, .75)[..., None]
    return T._save(path, rgb*(1-.13*np.clip((pores-.60)*5, 0, 1))[..., None])


def _foam(path):
    """Charcoal foam with a rough skin; the maker's name pressed into it."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 1024, 400
    g = .20+.16*(T._noise(h, w, (90, 220), 3)-.5)+.15*(T._noise(h, w, (25, 60), 5)-.5)
    im = Image.fromarray((255*np.clip(np.stack([g*1.0, g*1.03, g*1.03], -1), 0, 1)).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([38, 38, w-38, h-38], 14, outline=(9, 9, 10), width=5)
    d.text((w/2, h/2), 'EXPO', fill=(27, 28, 28), font=ImageFont.load_default(170), anchor='mm', stroke_width=2, stroke_fill=(12, 12, 13))
    im.save(path, quality=93)
    return path


@K.model
def round_oak(r=.4430, ground=-.734):
    """Round meeting table, 89 cm wide, brown oak, its top at z = 0, on a white column with a round foot."""
    top, leg = K.material('milk_brown_oak', rough=.36, image=_brown_oak(K.TEX/'milk_brown_oak.jpg')), K.material('leg_white', (.88, .88, .87), .4)
    line = [(0, -.025), (r-.006, -.025), (r-.001, -.021), (r, -.018), (r, -.004), (r-.0012, -.0012), (r-.004, 0), (0, 0)]
    foot = K.revolve('foot',
                     [(0, ground), (.27, ground), (.27, ground+.010), (.05, ground+.026), (.038, ground+.045), (.038, -.05), (.10, -.0251), (0, -.0251)],
                     leg, 64)
    return [K.box_uv(K.revolve('table_top', line, top, 128), .9), foot]


@K.model
def eraser(length=.1190, width=.0490, height=.0280, r=.0035):
    """Whiteboard eraser of charcoal foam, long along x, standing on z = 0; points every 5 mm on its long sides, where the jaws hold it."""
    foam, top = K.material('milk_foam', (.10, .102, .104), .95), K.material('milk_foam_top', rough=.95, image=_foam(K.TEX/'milk_foam_top.jpg'))
    out, base = [], K.subdivide(K.rounded_rect((-length/2, -width/2), (length/2, width/2), r, 3), .0055)
    for z, d in [(0, .0010), (.0010, 0)]+[(z, 0) for z in np.linspace(.0055, height-.0060, 4)]+[(height-.0015, 0), (height, .0015)]:
        out.append([(x*(1-2*d/length), y*(1-2*d/width), z) for x, y in base])
    ob = K.box_uv(K.loft('eraser', out, foam), .1)
    K.paint(ob, top, lambda c, n: n.z > .9)
    uv, slot, me = ob.data.uv_layers['UVMap'].data, len(ob.data.materials)-1, ob.data
    for p in me.polygons:
        if p.material_index == slot:
            for i in p.loop_indices:
                q = me.vertices[me.loops[i].vertex_index].co
                uv[i].uv = q.x/length+.5, q.y/width+.5
    return [ob]


@K.model
def rail_marker(ink='blue', r=.0088, height=.1160):
    """Whiteboard marker standing on z = 0 on its foot, coloured cap up: ink 'blue' or 'orange'."""
    rgb = dict(blue=(.035, .03, .40), orange=(1., .40, .02))[ink]
    cap, white, label = K.material(f'milk_cap_{ink}', rgb, .3), K.material('expo_white', (.86, .86, .85), .30), K.material(f'milk_label_{ink}', rgb, .4)
    c = height-.034
    line = [(0, 0), (r*.80, 0), (r*.96, .0010), (r, .0030), (r, .0170), (r*.975, .0180), (r*.975, c-.0100), (r, c-.0090),
            (r, c-.0006), (r*.97, c), (r, c+.0006), (r, c+.018), (r*.97, height-.0085), (r*.80, height-.0070),
            (r*.74, height-.0010), (r*.64, height), (0, height)]
    pen = K.revolve('marker', line, white, 32)
    K.paint(pen, cap, lambda q, n: q.z > c+.0002)
    K.paint(pen, label, lambda q, n: .0180 < q.z < c-.0100 and abs(n.z) < .3 and q.x > -.004)
    return [pen]


@K.model
def yellow_pencil(length=.181, r=.0036):
    """Yellow six-sided pencil lying along x on z = 0, its point at +x, a green ferrule with a pink rubber at -x."""
    yellow, wood, lead, green, pink = (K.material(f'milk_pencil_{n}', c,
            q) for n, c, q in (('yellow', (.85, .55, .01), .35), ('wood', (.74, .53, .32), .7),
            ('lead', (.03, .03, .03), .5), ('green', (.05, .16, .07), .4), ('pink', (.70, .30, .27), .9)))
    a = length/2
    ring = lambda x, q: [(x, q*cos(pi/3*k), q*sin(pi/3*k)) for k in range(6)]
    ob = K.loft('pencil', [ring(x, q) for x, q in ((-a, r*.85), (-a+.006, r*.9), (-a+.0064, r*.98), (-a+.018, r*.98),
                                (-a+.0184, r), (a-.024, r), (a-.006, r*.30), (a, r*.08))], yellow)
    for m, lo, hi in ((pink, -a-1, -a+.0062), (green, -a+.0062, -a+.0182), (wood, a-.024, a-.006), (lead, a-.006, a+1)):
        K.paint(ob, m, lambda c, n, lo=lo, hi=hi: lo < c.x < hi)
    return [K.move(ob, (0, 0, r*cos(pi/6)))]


@K.model
def staple_puller():
    """Staple puller lying on its side on z = 0: two brown plastic grips that meet at +x, a steel jaw between them. One solid."""
    brown, steel = K.material('milk_puller', (.095, .018, .012), .3), K.material('milk_steel', (.62, .62, .60), .25, .9)
    parts = []
    for s in (1, -1):
        parts.append(K.move(K.extrude('grip', K.rounded_rect((-.026, -.0055), (.020, .0055), .005, 5), 0, .022, brown, .003, 2),
                            (0, s*.0135, 0), (0, 0, -s*17)))
    for s in (1, -1):
        parts.append(K.move(K.box('jaw', (-.020, -.0012, .0035), (.030, .0012, .0185), steel, .0004, 1), (.004, s*.0065, 0), (0, 0, -s*14)))
    ob = parts[0]
    for p in parts[1:]:
        K.join(ob, p)
    ob.name = 'puller'
    return [ob]


@K.model
def grey_small_meeting_room(ground=-.810):
    """Grey carpet, before the arm a wall of grey panels (x = 1.55) with a whiteboard, dark windows at the left, an opening to a dark lab at the right, two chairs with white arms. x and y are the arm's."""
    carpet = K.material('milk_carpet', rough=.98, image=_weave(K.TEX/'milk_carpet.jpg', [.50, .51, .51], [.20, .205, .21], 31))
    panel, board = K.material('milk_panel', (.56, .57, .585), .6), K.material('milk_whiteboard', (.80, .82, .84), .25)
    dark = K.material('milk_dark', (.030, .032, .036), .6)
    seam, frame = K.material('milk_seam', (.02, .02, .022), .7), K.material('milk_frame', (.30, .31, .32), .4)
    lamp, white = K.material('milk_lamp', (1., .98, .95), .5, emit=8.), K.material('milk_ceiling', (.72, .73, .73), .8)
    ink = K.material('milk_ink', (.05, .07, .30), .6)
    x0, x1, y0, y1, h, g = -2.4, 1.55, -3.4, 2.7, 1.9, ground+.0002
    room = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (3.6, y1+.1, ground), carpet, .8, 0), K.box('ceiling', (x0-.1, y0-.1, h), (3.6, y1+.1, h+.08), white)]
    room += [K.box('wall_far', (x1, -1.03, g), (x1+.10, y1, h-.0002), seam),
             K.box('wall_lab', (3.5, y0, g), (3.6, -1.03, h-.0002), dark),
             K.box('wall_back', (x0-.1, y0, g), (x0, y1, h-.0002), panel),
             K.box('wall_left', (x0-.1, y1+.0002, g), (3.6, y1+.1, h-.0002), dark),
             K.box('wall_right', (x0-.1, y0-.1, g), (3.6, y0-.0002, h-.0002), dark),
             K.box('wall_side', (x1+.1002, -1.03, g), (3.4998, -.93, h-.0002), panel)]
    for i, (a, b) in enumerate(((-1.03, -.214), (-.206, .784), (.792, 1.782), (1.790, 2.69))):
        room.append(K.box(f'panel_{i}', (x1-.014, a, ground+.075), (x1-.0002, b, h-.001), panel, .002, 1))
    room += [K.box('board', (x1-.034, -1.02, .090), (x1-.0142, 1.90, 1.30), board, .002, 1)]
    for i, (y, z, w) in enumerate(((.47, .205, .10), (.47, .165, .07), (.47, .130, .10), (.17, .205, .06), (.06, .20, .07), (-.55, .21, .16))):
        room.append(K.box(f'ink_{i}', (x1-.0352, y-w/2, z), (x1-.0342, y+w/2, z+.006), ink))
    room += [K.box(f'post_{i}', (x, y1-.05, g), (x+.05, y1, h-.0004), frame, .003, 1) for i, x in enumerate((-1.6, -.6, .4))]
    room += [K.box('shelf', (.95, 2.25, g), (1.53, 2.69, .95), white, .004, 1)]
    room += [K.box('desk', (2.4, -2.9, ground+.68), (3.3, -1.3, ground+.72), frame, .004, 1),
             K.box('desk_foot', (2.9, -2.8, g), (2.98, -1.4, ground+.6798), dark),
             K.box('screen', (2.85, -2.3, ground+.80), (2.89, -1.75, ground+1.12), seam, .004, 1),
             K.box('screen_foot', (2.80, -2.1, ground+.7202), (2.94, -1.95, ground+.7998), seam)]
    room += [K.box(f'lamp_{i}', (x-.3, y-.3, h-.02), (x+.3, y+.3, h-.0002), lamp, .004,
                   1) for i, (x, y) in enumerate(((.7, .1), (-.8, .8), (-.8, -1.2), (.6, 1.7), (.7, -1.9)))]
    parts = K.cut_up(room)
    net, arm = K.material('milk_net', (.024, .025, .028), .9), K.material('milk_white_arm', (.84, .84, .83), .4)
    tube = K.material('milk_tube', (.55, .56, .57), .3, .6)

    def chair(i, x, y, yaw):
        """Black mesh back, black seat, white arms that run on into the frame; it faces local -y."""
        out = [K.extrude(f'seat_{i}', K.rounded_rect((-.23, -.24), (.23, .20), .06, 6), .415, .455, net, .012, 3)]
        rows = []
        for z, y_, w in ((.52, .235, .195), (.60, .248, .212), (.72, .262, .220), (.82, .280, .215), (.865, .290, .205)):
            u = np.linspace(-1, 1, 13)
            rows.append([(w*a, y_-.035*a*a-.008, z) for a in u]+[(w*a, y_-.035*a*a+.008, z) for a in u[::-1]])
        out.append(K.loft(f'back_{i}', rows, net))
        for s in (1, -1):
            out.append(K.sweep(f'arm_{i}{s}', K.smooth([(s*.285, -.22, .60), (s*.285, -.19, .640), (s*.283, .05, .645),
                    (s*.262, .20, .655), (s*.240, .262, .72), (s*.236, .285, .84)], 5), K.rounded_rect((-.016,
                    -.010), (.016, .010), .005, 3), arm, (1, 0, 0)))
            out.append(K.sweep(f'leg_{i}{s}',
                               K.smooth([(s*.285, -.215, .5895), (s*.285, -.235, .40), (s*.285, -.235, .05), (s*.285, -.19, .012), (s*.285, .22, .012)], 5),
                               K.circle(.0105, 10), tube, (1, 0, 0)))
            out.append(K.box(f'stay_{i}{s}', (s*.258-.0265, -.10, .425), (s*.258+.0125, -.07, .445), tube, .002, 1))
        return [K.move(p, (x, y, g), (0, 0, yaw)) for p in out]
    return parts+chair(0, .74, .72, 37)+chair(1, 1.17, -.64, 208)


@K.model
def octagonal_block(flat=.0370, height=.0388, rgb=(.002, .36, .25)):
    """Eight-sided block, `flat` across its flats (two of them face +-x), standing on z = 0; points every 5 mm on its sides, where the jaws hold it."""
    paint, q, out = K.material('milk_block_' + '_'.join(f'{100*c:.0f}' for c in rgb), rgb, .55), flat/2/cos(pi/8), []
    base = K.subdivide([(q*cos(pi/8+pi/4*k), q*sin(pi/8+pi/4*k)) for k in range(8)], .0055)
    for z, d in [(0, .0006), (.0006, 0)]+[(z, 0) for z in np.linspace(.0055, height-.0055, 6)]+[(height-.0006, 0), (height, .0006)]:
        out.append([(x*(1-2*d/flat), y*(1-2*d/flat), z) for x, y in base])
    return [K.loft('block', out, paint)]


@K.model
def rail_peg(r=.0140, height=.0592, rgb=(.85, .70, .01)):
    """Painted wooden cylinder standing on z = 0."""
    paint = K.material('milk_peg_' + '_'.join(f'{100*c:.0f}' for c in rgb), rgb, .5)
    return [K.revolve('peg',
                      [(0, 0), (r-.0006, 0), (r, .0006), (r, .33*height), (r, .67*height), (r, height-.0006), (r-.0006, height), (0, height)],
                      paint, 40)]
