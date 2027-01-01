"""More things of DROID's IRIS lab (table, stand and office: lab_tableware.py). Heights are those of the recording: z = 0 is where the arm stands."""
import numpy as np

from models import kit as K, textures as T
from models.lab_tableware import Heap, _oak_ply, _weave


@K.model
def white_bowl(r=.065, height=.058, wall=.0052, foot=.0285):
    """Glazed white porcelain bowl, 130 mm wide, with a round lip and a foot ring."""
    white = K.material('porcelain', (.80, .80, .70), .12)
    inside = K.smooth([(0, .0092), (.014, .0094), (.026, .0125), (.0400, .0215), (.0505, .0340), (.0568, .0465), (r-wall-.0002, height-.0050)], 5)
    lip = [(r-wall-.0002, height-.0022), (r-wall+.0009, height-.0005), (r-wall/2, height), (r-.0009, height-.0005), (r, height-.0022)]
    outside = K.smooth([(r, height-.0050), (r-.0028, .0410), (.0560, .0275), (.0460, .0150), (.0360, .0075), (foot+.0012, .0050)], 5)
    ring = [(foot+.0004, .0012), (foot-.0008, 0), (foot-.0030, 0), (foot-.0042, .0012), (foot-.0050, .0034), (0, .0038)]
    line = [(0, .0092)]+[tuple(p) for p in inside[1:]]+lip+[tuple(p) for p in outside]+ring
    return [K.revolve('white_bowl', line, white, 96)]


def oak_table(name, corner, yaw, size, z, ground=-.838):
    """An oak table with black legs: `corner` is its corner towards -x and -y, in the arm's frame."""
    oak, black = K.material('oak_ply', rough=.33, image=_oak_ply(K.TEX/'oak_ply.jpg')), K.material('chair_black', (.018, .018, .02), .5)
    a, b = size
    parts = [K.slab(name, (0, 0, z-.028), (a, b, z), oak, .9, .003, 1)]
    parts += [K.box(f'{name}_leg_{i}', (x, y, ground), (x+.05, y+.05, z-.0282), black, .003,
                    1) for i, (x, y) in enumerate(((.06, .04), (a-.10, .04), (.06, b-.09), (a-.10, b-.09)))]
    K.cut_up(parts)
    return [K.move(p, (*corner, 0), (0, 0, yaw)) for p in parts]


# The lab's other corner (episodes ef107c48): a round table with a keyboard, a shelf and clothes on it, a yellow wall with a whiteboard.

def _birch(path):
    n = 1024
    long, fine = T._noise(n, n, (70, 3), 16), T._noise(n, n, (260, 7), 17)
    return T._save(path, T._mix([.71, .55, .27], [.82, .67, .36], np.clip(.55*long+.45*fine, 0, 1)))


def _board(path):
    """Whiteboard full of faint handwriting."""
    from PIL import Image, ImageDraw
    r = np.random.default_rng(4)
    im = Image.new('RGB', (2048, 900), (206, 212, 220))
    d = ImageDraw.Draw(im)
    for x0, x1, colour in ((40, 520, (196, 90, 96)), (300, 700, (120, 130, 200)), (760, 1250, (110, 100, 175)),
                           (1300, 1750, (110, 100, 175)), (1650, 2030, (90, 85, 120))):
        for y in range(60, 860, 44):
            x = x0+r.uniform(0, 60)
            while x < x0+(x1-x0)*r.uniform(.5, 1):
                w = r.uniform(5, 13)
                d.line([(x, y+r.uniform(-9, 9)), (x+w/2, y+r.uniform(-12, 12)), (x+w, y+r.uniform(-9, 9))], fill=colour, width=3)
                x += w+(r.random() < .15)*18
    im.save(path)
    return path


def _keys(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (1024, 340), (14, 14, 16))
    d = ImageDraw.Draw(im)
    for row in range(6):
        for k in range(21):
            x, y = 14+k*47.8, 12+row*54
            if not (row == 5 and 3 < k < 10):
                d.rounded_rectangle((x, y, x+41, y+46), 6, fill=(30, 30, 33))
                d.line((x+12, y+16, x+22, y+16), fill=(120, 120, 124), width=3)
    im.save(path)
    return path


def _tea_box(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (600, 440), (176, 26, 24))
    d = ImageDraw.Draw(im)
    for i in range(5):
        for j in range(2):
            x, y = 40+108*i, 40+130*j
            d.rectangle((x, y, x+88, y+104), fill=(214, 190, 160))
            d.ellipse((x+20, y+26, x+68, y+76), fill=((120, 60, 40), (90, 110, 40), (190, 120, 30))[(i+j) % 3])
    d.rectangle((60, 330, 420, 380), fill=(226, 180, 60))
    im.save(path)
    return path


@K.model
def glue_stick(r=.0154, length=.110):
    """Large glue stick: white cap, a label in yellow, orange and red, white ribbed knob. It lies along x, the knob towards +x, origin in the middle of the axis."""
    white, a, b = K.material('glue_white', (.86, .86, .87), .35), -length/2, length/2
    cap, knob = a+.0325, b-.0150
    line = [(0, a), (r-.0016, a), (r-.0004, a+.0010), (r, a+.0030)]+[(r, z) for z in np.linspace(a+.010, cap-.0003, 4)]
    line += [(r-.0002, cap)]+[(r-.0002, z) for z in (cap+.0010, cap+.0200, cap+.0202, cap+.0400, cap+.0402, knob-.0010)]+[(r-.0040, knob-.0002),
            (0, knob-.0002)]
    ob = K.revolve('glue', line, white, 40)
    ribs = [(q*np.cos(a),
             q*np.sin(a)) for k in range(28) for a, q in ((2*np.pi*(k+u)/28, r-.0002-.0008*v) for u, v in ((-.28, 0), (.28, 0), (.42, 1), (.58, 1)))]
    ob = K.join(ob, K.loft('knob', [[(m*x, m*y, z) for x, y in ribs] for m, z in ((1., knob-.0008), (1., b-.0008), (.95, b))], white))
    for name, rgb, lo, hi in (('yellow', (.90, .82, .05), cap, cap+.0201),
                              ('orange', (.92, .33, .03), cap+.0201, cap+.0401),
                              ('red', (.68, .03, .10), cap+.0401, knob-.0008)):
        K.paint(ob, K.material(f'glue_{name}', rgb, .3), lambda c, n, lo=lo, hi=hi: lo < c.z < hi)
    ob.name = 'glue_stick'
    return [K.move(ob, rot=(0, 90, 0))]


@K.model
def birch_round_table(r=.530, ground=-.696, turn=0.):
    """Round birch table, 1.06 m wide, on a grey column with four feet. z = 0 is its top, the origin its middle."""
    birch, edge = K.material('birch', rough=.38, image=_birch(K.TEX/'birch.jpg')), K.material('birch_edge', (.70, .50, .27), .5)
    grey = K.material('foot_grey', (.30, .31, .33), .45, .3)
    top = K.extrude('top', K.circle(r, 128), -.029, 0, birch, .003, 2)
    K.box_uv(top, .9)
    K.paint(top, edge, lambda c, n: abs(n.z) < .5)
    parts = [top, K.move(K.extrude('column', K.circle(.032, 32), ground+.0905, -.0292, grey), (0, 0, 0))]
    a = K.box('foot', (-.40, -.026, ground+.050), (.40, .026, ground+.090), grey, .008, 2)
    b = K.box('foot_b', (-.026, -.40, ground+.0501), (.026, .40, ground+.0899), grey, .008, 2)
    parts.append(K.join(a, b))
    parts += [K.box(f'glide_{i}', (x-.022, y-.022, ground), (x+.022, y+.022, ground+.0498), grey, .004,
                    1) for i, (x, y) in enumerate(((.37, 0), (-.37, 0), (0, .37), (0, -.37)))]
    for p in parts:
        K.move(p, rot=(0, 0, turn))
    return parts


def _shelf(at, yaw):
    """Wooden shelf with a tea box and a plant on it; at: its front corner."""
    wood, dark = K.material('walnut', rough=.5, image=_oak_dark(K.TEX/'walnut.jpg')), K.material('shelf_dark', (.035, .025, .02), .7)
    # Shelf: seen from the front it stands along x, its back towards +y.
    w, d, h, t = .375, .170, .331, .020
    one = [K.box('side_a', (0, 0, 0), (t, d, h), wood, .001, 1), K.box('side_b', (w-t, 0, 0), (w, d, h), wood, .001, 1)]
    one += [K.box(f'plank_{i}', (t+.0002, .002, z), (w-t-.0002, d-.002, z+.015), wood, .001, 1) for i, z in enumerate((.062, .138, .238))]
    one += [K.box('divider', (.150, .003, .1532), (.200, d-.003, .2378), wood, .001, 1),
            K.box('back', (t+.0002, d-.012, .0772), (w-t-.0002, d-.004, .1378), dark)]
    tea = K.box('tea_box', (.030, .030, .2532), (.185, .085, .3700), K.material('tea', rough=.5, image=_tea_box(K.TEX/'tea_box.png')), .001, 1)
    K.fit_uv(tea, (.030, .2532), (.185, .3700), (0, 2))
    one += [tea, K.move(K.revolve('pot', [(0, 0), (.028, 0), (.033, .066), (.029, .066), (.028, .058), (0, .058)],
                                  K.material('pot', (.42, .42, .42), .7), 24), (.280, .075, .2532))]
    leaf = K.material('leaf', (.05, .20, .06), .5)
    for i in range(11):
        q = K.loft(f'leaf_{i}', [[(s*x, y0, .006+z) for x, y0, z in ((-checkerboard_, l, z0), (checkerboard_, l, z0),
                                   (checkerboard_, l, z0+.004),
                                   (-checkerboard_, l, z0+.004))] for s, l, checkerboard_, z0 in ((1, .003, .003, 0.), (1,
                                   .020, .009, .016), (1, .036, .007, .030), (1, .046, .0015, .044))], leaf)
        one.append(K.move(K.move(q, rot=(12*(i % 3), 0, 0)), (.280, .075, .3114+.0045*(i % 4)), (0, 0, 33*i)))
    return [K.move(p, at, (0, 0, yaw)) for p in one]


def _keyboard(at, tilt, yaw):
    keys, black = K.material('keys', rough=.5, image=_keys(K.TEX/'keys.png')), K.material('box_black', (.03, .032, .035), .45)
    kb = K.box('keyboard', (0, 0, 0), (.436, .134, .018), keys, .002, 2)
    K.fit_uv(kb, (0, 0), (.436, .134))
    K.paint(kb, black, lambda c, n: n.z < .5)
    return K.move(kb, at, (0, tilt, yaw))


@K.model
def birch_table_clutter(drill=True):
    """What lies on the round table: grey clothes with a shelf and a keyboard on them, tea box and plant on the shelf, a black box, a drill. x and y are the arm's, z = 0 the table."""
    cloth = K.material('cloth_grey', rough=.95, image=_weave(K.TEX/'cloth_grey.jpg', [.20, .21, .24], [.13, .135, .155], 21))
    black, lime = K.material('box_black', (.03, .032, .035), .45), K.material('note_lime', (.62, .80, .16), .8)
    flat = Heap([(.560, .600), (.575, .490), (.690, .330), (.700, .210), (.775, .125), (.905, .100), (1.05, .035),
                 (1.19, -.035), (1.245, .02), (1.285, .15), (1.265, .33), (1.18, .50), (1.02, .635), (.84, .685),
                 (.68, .675)],
                (.95, .32), .0085, 11, 4)
    fold = Heap([(.768, .117), (.840, .052), (.980, -.022), (1.105, -.078), (1.190, -.092), (1.215, -.040), (1.060, .040),
                 (.930, .105), (.860, .145), (.800, .160)], (.99, .010), .030, 5, 5)
    parts = [flat.mesh('clothes', cloth), fold.mesh('clothes_fold', cloth)]
    parts += _shelf((.906, .156, .0140), -26.1)
    parts.append(_keyboard((.7655, .130, .0100), -2.0, 71.5))
    parts += [K.move(p, (1.055, -.150, 0),
                     (0, 0, -36)) for p in (K.box('black_box', (-.052, -.050, .0002), (.052, .050, .068), black, .004, 2),
                     K.box('note', (-.040, -.036, .0682), (.036, .040, .0690), lime))]
    if drill:
        orange, grip = K.material('drill_orange', (.90, .34, .02), .45), K.material('drill_black', (.025, .025, .028), .5)
        body = K.move(K.revolve('drill_body', [(0, -.092), (.022, -.092), (.029, -.080), (.030, -.02), (.029, .050), (.024, .062), (0, .062)], orange, 32),
                      (0, 0, .190), (0, 90, 0))
        chuck = K.move(K.revolve('drill_chuck', [(0, .0622), (.021, .0622), (.021, .085), (.012, .112), (.003, .113), (.003, .140), (0, .140)], grip, 24),
                       (0, 0, .190), (0, 90, 0))
        stem = K.sweep('drill_grip', [(-.022, 0, .0702), (-.030, 0, .110), (-.036, 0, .150), (-.036, 0, .1585)],
                       [(a*.022, b*.018) for a, b in K.circle(1., 16)], orange)
        base = K.box('drill_shoe', (-.066, -.042, .0422), (.046, .042, .0700), orange, .006, 2)
        pack = K.box('drill_pack', (-.070, -.041, .0002), (.044, .041, .0420), grip, .005, 2)
        parts += [K.move(p, (.968, -.080, 0), (0, 0, 103)) for p in (body, chuck, stem, base, pack)]
    return parts


@K.model
def computer_mouse():
    """Black mouse, 98 mm long along x."""
    black = K.material('mouse_black', (.022, .022, .024), .4)
    rings = [(.0002, .90), (.0030, 1.), (.012, 1.), (.021, .93), (.0285, .74), (.0330, .42), (.0342, .05)]
    return [K.loft('mouse', [[(.049*s*x-.004*(1-s), .031*s*y, z) for x, y in K.circle(1., 40)] for z, s in rings], black)]


def _oak_dark(path):
    n = 768
    return T._save(path, T._mix([.15, .08, .035], [.37, .215, .105], np.clip(.6*T._noise(n, n, (60, 4), 26)+.4*T._noise(n, n, (200, 9), 27), 0, 1)))


@K.model
def lounge_room(turn=0., shift=(0., 0.), tile=(.525, .104, -64, .5, .25), ground=-.8363):
    """Dark carpet with orange tiles, a yellow wall with a whiteboard, a grey wall with outlets, a computer with its screen beside the table, cabinets. x and y are the arm's of 14h-08m;
    turn and shift: how the arm's own table stood elsewhere in it in other recordings; tile: the orange one near the round table."""
    carpet = K.material('carpet', rough=.98, image=_weave(K.TEX/'carpet_dark.jpg', [.052, .056, .064], [.022, .024, .029], 14))
    yellow, grey = K.material('wall_yellow', (.72, .44, .03), .8), K.material('wall_grey', (.52, .54, .56), .85)
    white = K.material('cabinet_white', (.70, .72, .74), .5)
    black, top = K.material('pc_black', (.012, .012, .014), .35), K.material('cabinet_top', (.10, .105, .11), .8)
    lamp = K.material('panel_light', (1., .98, .95), .5, emit=9.)
    orange, line = K.material('tile_orange', (.62, .15, .03), .97), K.material('carpet_seam', (.12, .125, .14), .95)
    h = 1.75

    def wall(name, a, b, z0, z1, mat, thick=.1):
        """Upright slab whose visible side runs from a to b; its body lies to the right of that way."""
        a, b = np.array(a), np.array(b)
        L = float(np.hypot(*(b-a)))
        return K.move(K.box(name, (0, -thick, z0), (L, 0, z1), mat), (*a, 0), (0, 0, float(np.degrees(np.arctan2(*(b-a)[::-1])))))
    corner, end = np.array([2.70, -.965]), np.array([.383, 2.568])
    along = (end-corner)/np.hypot(*(end-corner))
    out = np.array([along[1], -along[0]])                # out of the yellow wall, away from the room
    parts = [K.slab('floor', (-4.2, -5.0, ground-.08), (3.6, 4.6, ground), carpet, .8, 0),
             K.box('ceiling', (-4.2, -5.0, h), (3.6, 4.6, h+.08), K.material('ceiling_white', (.7, .7, .7), .9))]
    parts += [wall('wall_yellow', corner, end+.10*along, ground, h, yellow),
              wall('board', corner+.45*along-.021*out, end-.021*out, 0., 1.25, K.material('whiteboard', rough=.2, image=_board(K.TEX/'board.png')), .020)]
    b = parts[-1]
    L = float(np.hypot(*(end-corner)))-.45
    uv = b.data.uv_layers.new(name='UVMap').data
    for loop in b.data.loops:
        p = np.array(b.data.vertices[loop.vertex_index].co)
        uv[loop.index].uv = float((p[:2]-corner-.45*along) @ along/L), 1-float(p[2]/1.25)
        uv[loop.index].uv = 1-uv[loop.index].uv[0], 1-uv[loop.index].uv[1]
    g0, g1 = np.array([.52, -1.672]), np.array([2.72, -.626])
    parts += [wall('wall_grey', g0, g1, ground, h, grey),
              wall('skirting', g0+(.005, .011), g1-(.12, .05)+(.005, .011), ground+.0002, ground+.09, black, .010)]
    # Beyond the walls: sliding cabinet doors on one side, the open office on the other.
    parts += [wall('cabinet_dark', (.32, 2.62), (-.25, 2.95), ground, h, top),
              wall('cabinet_door', (-.24, 2.90), (-1.6, 3.65), ground, h, white),
              wall('wall_left', (-1.6, 3.6), (-4.1, 1.2), ground, h, grey),
              wall('wall_back', (-4.1, 1.2), (-3.4, -4.6), ground, h, grey), wall('wall_far', (-3.4, -4.6), (.9, -4.7), ground, h, white)]
    # A computer tower with a screen on it, left of the round table.
    parts.append(K.move(K.box('tower', (0, 0, ground+.0002), (.215, .45, -.36), black, .004, 1), (.186, .440, 0), (0, 0, -32.6)))
    parts.append(K.move(K.box('screen', (0, 0, -.40), (.703, .03, 0), black, .004, 1), (.205, 1.0, 0), (0, 0, 2.8)))
    parts.append(K.move(K.box('screen_stand', (.25, .005, ground+.0002), (.45, .025, -.4002), black), (.205, 1.0, 0), (0, 0, 2.8)))
    # Cabinet with trays at the grey wall, another one with a printer frame, and a black box with a laptop.
    parts += [K.move(p, (1.174, -.756, 0),
                     (0, 0, 28)) for p in (K.box('low_cabinet', (0, -.46, ground+.0002), (1.05, 0, -.325), white, .003, 1),
                     K.box('low_cabinet_top', (-.005, -.465, -.3248), (1.055, .005, -.30), top, .003, 1),
              K.box('trays', (.16, -.38, -.2998), (.46, -.06, -.16), white, .01, 2),
              K.box('trays_front', (.18, -.0598, -.28), (.44, -.0500, -.19), K.material('tray_grey', (.55, .56, .57), .5), .003, 1),
              K.box('carton', (.52, -.36, -.2998), (.86, -.08, -.22), K.material('carton_brown', (.33, .20, .10), .8), .002, 1),
              K.box('case', (.56, -.33, -.2198), (.82, -.12, -.16), black, .004, 1))]
    parts += [K.move(p, (.2157, -1.018, 0), (0, 0, 218.4)) for p in (K.box('pc_box', (-.36, .0, ground+.0002), (.02, .40, -.52), black, .004, 1),)]
    parts += [K.box('back_cabinet', (-.42, -2.10, ground+.0002), (.36, -1.62, -.26), white, .003, 1),
              K.box('back_top', (-.43, -2.11, -.2598), (.37, -1.61, -.235), top, .003, 1)]
    parts += [K.box(f'frame_{i}', lo, hi, black) for i, (lo, hi) in enumerate((((.27, -1.78, -.2348), (.30, -1.75, .25)),
            ((-.10, -1.78, -.2348), (-.07, -1.75, .25)), ((-.10, -1.78, .2502), (.30, -1.75, .28)),
            ((-.12, -1.95, -.2348), (.32, -1.63, -.18))))]
    parts.append(K.box('white_bin', (-.40, -1.98, -.2348), (-.14, -1.68, -.10), white, .01, 2))
    for i, (x, y, a, l, b_) in enumerate((tile, (.10, 1.75, 26, .5, .5), (-.9, 1.4, 26, .5, .5), (-1.6, -2.6, 26, .5, .5))):
        parts.append(K.move(K.box(f'tile_{i}', (0, 0, ground+.0002), (l, b_, ground+.0012), orange), (x, y, 0), (0, 0, a)))
    parts += [K.move(K.box(f'seam_{i}', (-3., .5*i-.0015, ground+.0002), (3., .5*i+.0015, ground+.0008), line),
                     (.0, -.3, 0), (0, 0, 27)) for i in range(-5, 6)]
    parts += [K.box(f'light_{i}', (x-.3, y-.6, h-.02), (x+.3, y+.6, h-.001), lamp, .004,
                    1) for i, (x, y) in enumerate(((.9, -.2), (.2, 1.6), (-1.2, .2), (-1.0, -2.6), (1.0, -2.8)))]
    K.cut_up(parts)
    return [K.move(p, (*shift, 0), (0, 0, turn)) for p in parts]


@K.model
def birch_table_accessories():
    """The same things as in birch_table_clutter, an hour earlier: thrown elsewhere, no drill, a white box from the shop. x and y are the arm's, z = 0 the table."""
    cloth = K.material('cloth_grey', rough=.95, image=_weave(K.TEX/'cloth_grey.jpg', [.20, .21, .24], [.13, .135, .155], 21))
    black, lime = K.material('box_black', (.03, .032, .035), .45), K.material('note_lime', (.62, .80, .16), .8)
    white = K.material('box_white', (.80, .80, .80), .5)
    flat = Heap([(.955, .545), (.935, .440), (.955, .290), (1.000, .165), (1.045, .020), (1.115, -.085), (1.220, -.165),
                 (1.330, -.250), (1.430, -.250), (1.505, -.120), (1.555, .060), (1.520, .250), (1.420, .400), (1.250, .510),
                 (1.080, .555)],
                (1.27, .13), .0085, 12, 4)
    parts = [flat.mesh('clothes', cloth), *_shelf((1.176, .0105, .0140), -28), _keyboard((.945, .492, .0130), 0, -34.5)]
    parts += [K.move(p, (1.215, -.300, 0),
                     (0, 0, -36)) for p in (K.box('black_box', (-.052, -.050, .0145), (.052, .050, .080), black, .004, 2),
                     K.box('note', (-.040, -.036, .0802), (.036, .040, .0810), lime))]
    box = K.box('shop_box', (0, 0, .0002), (.215, .176, .064), white, .001, 1)
    K.paint(box, black, lambda c, n: abs(n.z) < .5 and c.y < .01 or c.x > .21)
    parts.append(K.move(box, (.900, -.215, 0), (0, 0, -36)))
    return parts


def _flowers(path):
    """Band around the mug: dark green, white and red flowers."""
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (2048, 300), (24, 74, 44))
    d, r = ImageDraw.Draw(im), np.random.default_rng(8)
    for k in range(16):
        x, y, red = 64+128*k, (110, 200, 150, 215)[k % 4], k % 2
        for a in np.arange(5)*2*np.pi/5+.4*k:
            p, q = x+27*np.sin(a), y-27*np.cos(a)
            d.ellipse((p-13, q-13, p+13, q+13), fill=(150, 48, 34) if red else (205, 214, 200))
        d.ellipse((x-7, y-7, x+7, y+7), fill=(24, 74, 44))
    for x, y in zip(r.uniform(0, 2048, 90), r.uniform(20, 280, 90)):
        d.ellipse((x-4, y-4, x+4, y+4), fill=((150, 48, 34), (190, 200, 186), (60, 120, 50))[int(x) % 3])
    im.save(path)
    return path


@K.model
def wide_flower_cup(r=.0595, height=.0905, wall=.0042):
    """Wide white cup, 119 mm across, with a green band of flowers and a handle towards +x."""
    white, band = K.material('porcelain_blue', (.80, .83, .84), .15), K.material('mug_band', rough=.2, image=_flowers(K.TEX/'mug_flowers.png'))
    q = r-wall
    inside = K.smooth([(0, .0070), (.020, .0072), (.0370, .0105), (.0480, .0185), (.0535, .0310), (q-.0004, .0480)], 5)+[(q, .0600), (q, height-.0030)]
    lip = [(q+.0006, height-.0008), (r-wall/2, height), (r-.0006, height-.0008), (r, height-.0030)]
    outside = [(r, .0600), (r-.0003, .0520)]+K.smooth([(r-.0010, .0440), (.0560, .0290), (.0495, .0150), (.0390, .0060), (.0360, .0032)], 5)
    foot = [(.0352, .0008), (.0342, 0), (.0310, 0), (.0300, .0008), (.0290, .0022), (0, .0024)]
    ob = K.revolve('mug', [(0, .0070)]+[tuple(p) for p in inside[1:]]+lip+[tuple(p) for p in outside]+foot, white, 96)
    low, high = .0439, height-.0029
    K.paint(ob, band, lambda c, n: low < c.z < high and np.hypot(c.x, c.y) > r-wall/2)
    slot = [m.name for m in ob.data.materials].index('mug_band')
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        if f.material_index == slot:
            m = np.arctan2(f.center.y, f.center.x)
            for li in f.loop_indices:
                p = ob.data.vertices[ob.data.loops[li].vertex_index].co
                a = np.arctan2(p.y, p.x)
                a += 2*np.pi*round((m-a)/(2*np.pi))
                uv[li].uv = a/(2*np.pi), (p.z-low)/(high-low)
    path = K.smooth([(r-.0025, 0, .0700), (.0720, 0, .0735), (.0880, 0, .0690), (.0950, 0, .0540), (.0900, 0, .0380),
                     (.0740, 0, .0290), (.0530, 0, .0290)], 6)
    ob = K.join(ob, K.sweep('handle', path, [(.0070*a, .0040*b) for a, b in K.circle(1., 20)], white, up=(0, 1, 0)))
    ob.name = 'mug'
    return [ob]


@K.model
def king_marker(length=.148, cap=.0520, r=.0114):
    """Thick permanent marker, 23 mm wide: grey barrel that narrows to a round end, dark blue cap. It lies along x, the cap towards +x, origin in the middle of the axis.
    r: of the cap; the barrel keeps its share of it."""
    grey, blue = K.material('marker_grey', (.62, .65, .68), .3), K.material('marker_blue', (.045, .035, .42), .35)
    a, b = -length/2, length/2
    c, k = b-cap, r/.0114
    barrel = [(0, a),
              *((k*q, a+z) for q, z in ((.0036, .0002), (.0062, .0016), (.0078, .0050), (.0088, .0130), (.0096, .0300), (.0104, .0560))),
              (k*.0108, c-.0002)]
    top = [(r-.0003, c), (r, c+.0008), (r, c+.0160), (r-.0002, c+.0300), (k*.0098, b-.0100), (k*.0084, b-.0020), (k*.0070, b), (0, b)]
    ob = K.revolve('marker', barrel+top, grey, 40)
    K.paint(ob, blue, lambda p, n: p.z > c-.0001)
    return [K.move(ob, rot=(0, 90, 0))]


# The lab's kitchen corner (episodes ef107c48 of March): a grey counter in an L.

def _granite(path):
    n = 1536
    base = np.clip(.6*T._noise(n, n, (5, 7), 31)+.4*T._noise(n, n, (40, 50), 32), 0, 1)
    rgb = T._mix([.135, .145, .15], [.27, .285, .29], base)
    r = np.random.default_rng(33)
    for count, size, tone in ((5200, 1, (.50, .51, .50)), (900, 2, (.60, .60, .58)), (2600, 2, (.06, .065, .07)), (160, 3, (.72, .71, .68))):
        for y, x in r.integers(0, n-size, (count, 2)):
            rgb[y:y+size, x:x+size] = tone
    return T._save(path, rgb)


def _print(path, ground, items, size=(600, 600)):
    """Packaging: rectangles, ellipses and lines of text, in shares of the picture."""
    from PIL import Image, ImageDraw
    im = Image.new('RGB', size, ground)
    d = ImageDraw.Draw(im)
    for kind, box, colour in items:
        b = [box[0]*size[0], box[1]*size[1], box[2]*size[0], box[3]*size[1]]
        if kind == 'text':
            x, h = b[0], b[3]-b[1]
            while x < b[2]:
                d.rectangle((x, b[1]+(int(x) % 3)*h/8, x+h*.42, b[3]), fill=colour)
                x += h*.62
        else:
            getattr(d, kind)(b, fill=colour)
    im.save(path)
    return path


@K.model
def melamine_bowl(r=.0857, height=.070, wall=.0036, foot=.038):
    """Light grey plastic bowl, 171 mm wide, matt, with a thin round lip."""
    grey = K.material('melamine', (.68, .685, .71), .42)
    q = r-wall
    inside = K.smooth([(0, .0052), (.020, .0056), (.036, .0092), (.0530, .0190), (.0680, .0350), (.0775, .0530), (q-.0002, height-.0030)], 6)
    lip = [(q+.0004, height-.0008), (r-wall/2, height), (r-.0004, height-.0008), (r, height-.0030)]
    outside = K.smooth([(r-.0002, height-.0050), (.0812, .0510), (.0718, .0325), (.0565, .0155), (.0430, .0060), (foot+.0010, .0022)], 6)
    base = [(foot, .0006), (foot-.0010, 0), (foot-.0040, 0), (foot-.0048, .0006), (foot-.0056, .0014), (0, .0014)]
    return [K.revolve('grey_bowl', [(0, .0052)]+[tuple(p) for p in inside[1:]]+lip+[tuple(p) for p in outside]+base, grey, 112)]


@K.model
def fine_marker(length=.139, r=.0058):
    """Thin permanent marker: light barrel, black cap. It lies along x, the cap towards +x, origin in the middle of the axis."""
    light, black = K.material('fine_grey', (.78, .78, .77), .35), K.material('fine_black', (.02, .02, .022), .35)
    a, b = -length/2, length/2
    c = b-.050
    line = [(0, a), (.0022, a+.0002), (.0036, a+.0014), (.0044, a+.0050), (.0050, a+.020), (.0054, a+.050),
            (r-.0003, c-.0002), (r-.0002, c), (r, c+.0006), (r, c+.020), (.0053, b-.008), (.0046, b-.0010), (.0038, b),
            (0, b)]
    ob = K.revolve('marker', line, light, 32)
    K.paint(ob, black, lambda p, n: p.z > c-.0001)
    return [K.move(ob, rot=(0, 90, 0))]


@K.model
def kitchen_corner(corner=(.588, .122), yaw=-33.3, top=.037, ground=-.838):
    """Counter in an L with splash boards, cabinets, a stove at its right end, a fridge at its left end, and what stood on it. Built along the counter: its inner corner is the origin, x runs
    along the left arm of the L to the back wall, y to the wall with the outlets. All that can be seen was measured in two pictures, z is the arm's."""
    stone = K.material('granite', rough=.33, image=_granite(K.TEX/'granite.jpg'))
    white, wall = K.material('cabinet_white', (.78, .79, .82), .45), K.material('kitchen_wall', (.76, .77, .76), .8)
    steel = K.material('steel_brushed', (.62, .61, .58), .32, .85)
    black, dark = K.material('kitchen_black', (.022, .022, .025), .35), K.material('panel_dark', (.13, .135, .145), .6)
    gloss = K.material('glass_black', (.012, .012, .014), .1)
    wood = K.material('floor_brown', rough=.6, image=_oak_dark(K.TEX/'walnut.jpg'))
    lamp, lightgrey = K.material('panel_light', (1., .98, .95), .5, emit=9.), K.material('plate_white', (.84, .84, .82), .4)
    z, h = top, 1.55
    parts = []
    # Counter: one L of stone, 4 cm thick, with the boards at the walls.
    L = [(-.668, 0), (0, 0), (0, -.4495), (.62, -.4495), (.62, .638), (-.668, .638)]
    slab_ = K.extrude('counter', K.subdivide(L, .11), z-.040, z, stone, .0025, 2)
    parts.append(K.box_uv(slab_, .62))
    for name, lo, hi in (('splash_outlets', (-.6478, .620, z+.0002), (.5998, .638, .139)),
                         ('splash_left', (-.668, .002, z+.0002), (-.648, .638, .139)),
                         ('splash_back', (.600, -.4495, z+.0002), (.62, .638, .139)),
                         ('splash_stove', (.600, -1.40, z+.0060), (.62, -.4497, .139))):
        parts.append(K.box_uv(K.box(name, lo, hi, stone, .001, 1), .62))
    # Walls, ceiling, floor.
    parts += [K.box('wall_outlets', (-2.6, .6382, ground), (.74, .74, h), wall),
              K.box('wall_back', (.6202, -3.2, ground), (.74, .638, h), wall),
              K.box('wall_far', (-2.7, -3.3, ground), (.74, -3.2, h), wall),
              K.box('wall_open', (-2.7, -3.2, ground), (-2.6, .74, h), dark),
              K.slab('floor', (-2.7, -3.3, ground-.08), (.74, .74, ground), wood, .9, 0),
              K.box('ceiling', (-2.7, -3.3, h), (.74, .74, h+.08), wall)]
    parts += [K.box(f'light_{i}', (x-.3, y-.6, h-.02), (x+.3, y+.6, h-.001), lamp, .004,
                    1) for i, (x, y) in enumerate(((-.25, -.75), (-1.5, -.6), (-.6, -2.3)))]
    # Upper cabinets over both arms.
    parts += [K.box('upper_outlets', (-.646, .310, .492), (.6200, .6380, 1.15), white, .002, 1),
              K.box('upper_back', (.292, .050, .492), (.6200, .3098, 1.15), white, .002, 1)]
    # Under the right arm: carcase, a drawer and a door, both with a wire handle and a lock.
    parts += [K.box('carcase', (.040, -.446, ground+.10), (.60, -.004, z-.0402), white),
              K.box('plinth', (.09, -.446, ground+.0002), (.60, -.004, ground+.0998), dark),
              K.box('filler', (.022, -.0385, ground+.10), (.0398, -.0002, z-.0402), white, .001, 1),
              K.box('drawer', (.020, -.444, -.168), (.0398, -.040, z-.0440), white, .0015, 2),
              K.box('door', (.020, -.444, ground+.10), (.0398, -.040, -.172), white, .0015, 2)]
    wire = K.circle(.0045, 10)
    parts.append(K.sweep('drawer_handle', K.smooth([(.0198, -.197, -.095), (-.004, -.199, -.095), (-.010, -.208, -.095),
            (-.010, -.292, -.095), (-.004, -.301, -.095), (.0198, -.303, -.095)], 4), wire, steel, up=(0, 0, 1)))
    parts.append(K.sweep('door_handle', K.smooth([(.0198, -.405, -.200), (-.004, -.405, -.202), (-.010, -.405, -.211),
            (-.010, -.405, -.292), (-.004, -.405, -.301), (.0198, -.405, -.303)], 4), wire, steel, up=(0, 1, 0)))
    parts += [K.move(K.revolve(f'lock_{i}', [(0, 0), (.0105, 0), (.0105, .004), (0, .004)], steel, 24), (.0196, -.384, q),
                     (0, -90, 0)) for i, q in enumerate((-.057, -.330))]
    # Under the left arm: side board and an oven with a steel strip.
    parts += [K.box('side_board', (-.640, .014, ground), (-.620, .60, z-.0402), white),
              K.box('oven', (-.6180, .040, ground+.12), (-.0390, .58, -.0600), gloss, .002, 1),
              K.box('oven_strip', (-.6180, .022, -.108), (-.0400, .0398, -.0800), steel, .003, 1),
              K.box('oven_door', (-.6180, .024, -.320), (-.0400, .0398, -.1100), gloss, .003, 1),
              K.box('oven_low', (-.6180, -.030, ground+.10), (-.0400, .0398, -.3240), white, .002, 1),
              K.box('inner_post', (-.0380, .0002, ground+.10), (.0398, .0390, z-.0402), white, .001, 1)]
    # Stove: black glass top, slanting white panel with steel knobs, oven door of steel.
    sv = -.4530
    parts.append(K.box('stove_body', (.036, sv-.760, ground+.02), (.60, sv, z-.0202), black, .003, 1))
    parts.append(K.box('stove_top', (.075, sv-.760, z-.0200), (.62, sv, z+.004), gloss, .003, 2))
    parts.append(K.extrude('stove_panel',
                           [(.0740, z+.003), (-.022, -.036), (-.022, -.046), (.0350, -.046), (.0350, z-.0190), (.0740, z-.0190)],
                           sv-.758, sv-.002, lightgrey, .002, 2, axes='xzy'))
    slope = float(np.degrees(np.arctan2(z+.003+.036, .100)))
    for i, y in enumerate((-.062, -.132, -.380, -.625, -.695)):
        k = K.join(K.revolve(f'knob_{i}', [(0, .0002), (.022, .0002), (.0215, .008), (.0185, .020), (.0170, .022), (0, .022)], steel, 32),
                   K.box('grip', (-.005, -.019, .010), (.005, .019, .030), steel, .002, 2))
        parts.append(K.move(k, (.024, sv+y, .0005), (0, -slope, 0)))
    parts += [K.box('stove_door', (.004, sv-.750, -.62), (.0358, sv-.010, -.060), steel, .004, 2),
              K.box('stove_window', (.0005, sv-.660, -.50), (.0038, sv-.100, -.18), gloss)]
    parts.append(K.sweep('stove_handle', [(.0038, sv-.060, -.105), (-.040, sv-.062, -.105), (-.044, sv-.075, -.105),
            (-.044, sv-.685, -.105), (-.040, sv-.698, -.105), (.0038, sv-.700, -.105)], K.circle(.009, 12), steel, up=(0, 0,
            1)))
    # Fridge at the left end, seen from its side; steel doors.
    parts += [K.box('fridge_side', (-.690, -.010, ground), (-.6682, .6380, h-.02), dark),
              K.box('fridge', (-1.45, .030, ground+.02), (-.6920, .6380, h-.05), dark),
              K.box('fridge_door', (-1.45, -.010, .058), (-.6920, .0298, h-.05), steel, .008, 3),
              K.box('fridge_low', (-1.45, -.010, ground+.06), (-.6920, .0298, .050), steel, .008, 3)]
    # Outlets with two plugs and their cables.
    for i, (x, s) in enumerate(((.086, .058), (-.464, .036))):
        parts.append(K.box(f'plate_{i}', (x-s, .6330, .196), (x+s, .6380, .310), lightgrey, .002, 2))
    for i, q in enumerate((.279, .238)):
        parts.append(K.box(f'plug_{i}', (.075, .6040, q-.013), (.108, .6328, q+.013), black, .005, 2))
    cord = K.circle(.0032, 10)
    parts += [K.sweep('cord_a', K.smooth([(.092, .6038, .279), (.104, .585, .274), (.135, .588, .240), (.160, .605, .190),
            (.1700, .6120, .125), (.1720, .6140, z+.0040)], 8), cord, black, up=(0, 0, 1)),
              K.sweep('cord_b', K.smooth([(.092, .6038, .238), (.075, .590, .232), (.010, .597, .206), (-.080, .610, .196),
                                          (-.150, .609, .196), (-.170, .600, .195)], 8), cord, black, up=(0, 0, 1))]
    # Steel toaster with black ends.
    parts += _steel_toaster((-.350, .4100, z), black, steel)
    parts += _black_toaster((.430, .4200, z), black, steel)
    # Packed food along the back.
    box = _printed('stirrer_box', (-.036, -.074, 0), (.036, .074, .148), (206, 208,
                                   216), [('text', (.12, .20, .80, .25), (120, 124, 150)),
                                   ('text', (.10, .48, .90, .54), (80, 84, 120)),
                                   ('text', (.30, .62, .70, .65), (150, 150, 165)),
                                   ('rectangle', (.70, .84, .92, .92), (60, 60, 70))])
    parts += [K.move(p, (.2265, .5420, z+.0002), (0, 0, 8)) for p in (box,
                     K.move(K.box('flap', (-.036, -.074, 0), (-.0352, .074, .030), white), (0, 0, .1484), (0, -12, 0)))]
    parts.append(K.move(_pouch('coffee_bag', (.050, .036), .272, K.material('coffee_bag', rough=.35, image=_print(K.TEX/'coffee.png',
            (44, 22, 20),
            [('text', (.30, .45, .70, .52), (150, 130, 110)), ('ellipse', (.35, .58, .65, .80), (96, 60, 48))]))), (.310, .5550, z+.0002), (0, 0, 10)))
    parts += [_printed('sweet_box', (.530, .298, z+.0002), (.572, .416, z+.170), (236, 120,
            150), [('rectangle', (0, 0, 1, .12), (214, 40, 84)), ('ellipse', (.12, .30, .88, .60), (246, 190, 205)),
            ('text', (.2, .40, .8, .50), (90, 30, 110)), ('rectangle', (0, .72, 1, .80), (214, 40, 84))])]
    tin = K.revolve('red_tin',
                    [(0, 0), (.033, 0), (.0335, .001), (.0335, .140), (.0352, .1402), (.0352, .165), (.034, .166), (0, .166)],
                    K.material('tin_red', (.55, .12, .06), .4), 40)
    parts.append(K.move(tin, (.560, .2520, z+.0002)))
    bag = _pouch('paper_bag', (.060, .122), .300, K.material('kraft_bag', rough=.85, image=_print(K.TEX/'kraft.png', (176,
            136, 86), [('ellipse', (.02, .30, .98, .56), (178, 58, 36)), ('text', (.15, .36, .85, .42), (214, 168, 110)),
            ('text', (.10, .45, .90, .51), (214, 168, 110)), ('text', (.25, .74, .75, .80), (50, 36, 26))])), .92, 1.)
    parts.append(K.move(bag, (.532, .0120, z+.0002)))
    dough = Heap([(.410, -.085), (.392, -.050), (.400, .000), (.420, .050), (.448, .088), (.466, .060), (.462, .000), (.452, -.060), (.436, -.092)],
                 (.430, -.005), .030, 3, 4, 96)
    parts.append(K.move(dough.mesh('dough_bag', K.material('dough', (.80, .78, .66), .5)), (0, 0, z+.0002)))
    tea = _printed('tea_carton', (-.034, -.062, 0), (.034, .062, .080), (34, 46,
                                  42), [('rectangle', (.42, 0, .58, .22), (120, 170, 150)),
                                  ('rectangle', (.06, .20, .24, .85), (70, 84, 78)),
                                  ('rectangle', (.30, .20, .48, .85), (60, 72, 66)),
                                  ('rectangle', (.54, .20, .72, .85), (70, 84, 78)),
                                  ('rectangle', (.78, .20, .94, .85), (60, 72, 66))])
    parts.append(K.move(tea, (.4240, -.3380, z+.0002), (0, 0, -12)))
    r = np.random.default_rng(6)
    for i in range(9):
        s = K.box(f'sachet_{i}', (-.022, -.030, 0), (.022, .030, .0022),
                  K.material('sachet', (.80, .78, .77), .6) if i % 3 else K.material('sachet_red', (.70, .25, .22), .6))
        parts.append(K.move(s, (.492+r.uniform(-.018, .012), -.160+r.uniform(-.040, .040), z+.0004+.0026*i), (0, 0, float(r.uniform(0, 180)))))
    K.cut_up(parts)
    return [K.move(p, (*corner, 0), (0, 0, yaw)) for p in parts]


def _printed(name, lo, hi, ground, items):
    """A carton with print on all four sides."""
    ob = K.box(name, lo, hi, K.material(name, rough=.5, image=_print(K.TEX/f'{name}.png', ground, items)), .001, 1)
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        k = 0 if abs(f.normal.x) < .7 else 1
        s = 1 if (f.normal.y < 0 if k == 0 else f.normal.x > 0) else -1
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            u, v = (p[k]-lo[k])/(hi[k]-lo[k]), (p.z-lo[2])/(hi[2]-lo[2])
            uv[li].uv = (u if s > 0 else 1-u, v) if abs(f.normal.z) < .7 else (.01, .99)
    return ob


def _pouch(name, half, height, mat, neck=.35, wide=1.):
    """Standing bag: a rectangle below that gets thin towards the top."""
    a, b = half
    loops = []
    for t in np.linspace(0, 1, 9):
        k, w = 1-(1-neck)*t**1.7, 1-(1-wide)*t
        pts = K.rounded_rect((-a*k, -b*w), (a*k, b*w), min(a*k, b*w)*.25, 3)
        loops.append([(x, y, height*t) for x, y in pts])
    ob = K.loft(name, loops, mat)
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        k = 0 if abs(f.normal.x) < abs(f.normal.y) else 1
        s = 1 if (f.normal.y < 0 if k == 0 else f.normal.x > 0) else -1
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            u = .5+.5*s*p[k]/half[k]
            uv[li].uv = u, p.z/height
    return ob


def _steel_toaster(at, black, steel):
    """Toaster for four slices, 27 cm wide: brushed front with two levers, two dials and vents, black ends. at: middle of its front, on the counter."""
    x0, y0, z0 = at
    side = K.rounded_rect((0, .010), (.190, .187), .030, 6)
    parts = [K.extrude('toaster_body', side, -.118, .118, steel, .002, 1, axes='yzx')]
    end = [(.095+(y-.095)*1.03, .0985+(q-.0985)*1.03) for y, q in side]
    parts += [K.extrude(f'toaster_end_{i}', end, lo, hi, black, .003, 2, axes='yzx') for i, (lo, hi) in enumerate(((-.135, -.1182), (.1182, .135)))]
    parts += [K.box(f'toaster_foot_{i}', (x-.012, y-.012, 0), (x+.012, y+.012, .0098),
                    black) for i, (x, y) in enumerate(((-.095, .035), (.095, .035), (-.095, .155), (.095, .155)))]
    parts += [K.box(f'toaster_slot_{i}', (x-.055, y-.008, .1872), (x+.055, y+.008, .1880),
                    black) for i, (x, y) in enumerate(((-.058, .062), (.058, .062), (-.058, .128), (.058, .128)))]
    for i, x in enumerate((-.070, .070)):
        parts += [K.box(f'lever_line_{i}', (x-.002, -.0010, .062), (x+.002, -.0002, .160), black),
                  K.box(f'lever_{i}', (x-.022, -.028, .128), (x+.022, -.0012, .140), black, .004, 2)]
        parts.append(K.move(K.revolve(f'dial_{i}', [(0, .0002), (.019, .0002), (.019, .006), (.013, .007), (.012, .018), (0, .018)], steel, 32),
                            (x, 0, .046), (90, 0, 0)))
        parts += [K.box(f'vent_{i}_{j}', (x*.35-.011, -.0010, .034+.010*j), (x*.35+.011, -.0002, .039+.010*j), black) for j in range(3)]
    return [K.move(p, (x0, y0, z0+.0001)) for p in parts]


def _black_toaster(at, black, steel):
    """Rounded black toaster for two slices, its narrow front with a slot and buttons towards -y. at: middle of its front, on the counter."""
    x0, y0, z0 = at
    loops = []
    for y, s in ((0, .72), (.006, .82), (.020, .92), (.045, .98), (.090, 1.), (.135, 1.), (.165, .94), (.178, .84)):
        loops.append([(-.080*s*np.sign(np.cos(t))*abs(np.cos(t))**.55, y+.022*max(0, np.sin(t)) if y < .05 else y,
                       .098+.092*s*np.sign(np.sin(t))*abs(np.sin(t))**.6) for t in np.linspace(0, 2*np.pi, 48,
                       endpoint=False)])
    parts = [K.loft('black_toaster', loops, black)]
    parts += [K.box('black_toaster_feet', (-.055, .035, 0), (.055, .150, .0070), black)]
    parts.append(K.box('black_toaster_slot', (-.013, -.0030, .085), (.013, .0120, .150), steel, .003, 1))
    parts.append(K.move(K.revolve('black_toaster_dial', [(0, 0), (.0145, 0), (.0135, .012), (0, .012)], steel, 28), (0, .004, .058), (90, 0, 0)))
    parts += [K.move(K.revolve(f'button_{i}', [(0, 0), (.0065, 0), (.0060, .006), (0, .006)], steel, 18),
                     (-.036, .006, .046+.018*i), (90, 0, 0)) for i in range(4)]
    return [K.move(p, (x0, y0, z0+.0002)) for p in parts]
