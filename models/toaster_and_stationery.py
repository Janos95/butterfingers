"""(DROID, pressing one thing). Origin of each on its table, under its middle."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from models import kit as K


@K.model
def two_lever_toaster():
    """The long steel toaster for four slices of worktop_kitchens.sponge_toaster, with its two levers as parts that slide down the slanted front (joints 'left', 'right', + down, 64 mm), its slits,
    round dials and small round keys. Origin on the counter below the middle of its front's lower edge, x to the right, y to the wall."""
    black, steel, chrome = K.material('toaster_t_black', (.045, .045, .05), .38), K.material('toaster_t_steel', (.50, .49, .47), .28, .85), K.material('toaster_t_chrome', (.78, .78, .77), .14, .95)
    key = K.material('toaster_t_key', (.60, .62, .64), .3, .6)
    side = [(0, .009), (.004, .040), (.030, .165), (.040, .182), (.058, .189), (.235, .189), (.250, .178), (.256, .009)]
    body = K.extrude('toaster', side, -.137, .137, black, .010, 3, axes='yzx')
    for i, x in enumerate((-.099, -.033, .033, .099)):
        K.cut(body, K.box(f'slot_{i}', (x-.015, .075, .080), (x+.015, .225, .25), black))
    on = lambda z: .004+(z-.040)*.026/.125
    front = K.extrude('front', [(on(.020)-.0040, .020), (on(.160)-.0040, .160), (on(.160)-.0004, .160), (on(.020)-.0004, .020)], -.126, .126, steel, .001, 1, axes='yzx')
    levers, joints = [], {}
    for name, x in (('left', -.0157), ('right', .0157)):
        slit = lambda a, b: K.extrude('slit', [(on(.050)+a, .050), (on(.147)+a, .147), (on(.147)+b, .147), (on(.050)+b, .050)], x-.0026, x+.0026, black, axes='yzx')
        K.cut(front, slit(-.02, .02)); K.cut(body, slit(-.02, .012))
        z, y = .1340, on(.1340)
        tab = K.box(name, (-.0110, -.0250, -.0030), (.0110, -.0060, .0030), chrome, .0012, 2)
        lever = K.join(tab, K.box('stem', (-.0014, -.0075, -.0022), (.0014, .0060, .0022), black))
        lever.name, lever.location = name, (x, y, z)
        levers.append(lever)
        d = np.array([0., -.026, -.125]); d /= np.linalg.norm(d)
        joints[name] = dict(joint='slide', axis=d.tolist(), limits=[0., .066], q0=0.)
    parts = [body, front]
    for i, x in enumerate((-.0835, .0835)):
        k = K.join(K.revolve(f'dial_{i}', [(0, 0), (.0200, 0), (.0200, .003), (.0180, .004), (.0178, .018), (.0150, .0225), (0, .0235)], chrome, 36), K.box('line', (-.001, .004, .0215), (.001, .017, .0240), black))
        parts.append(K.move(k, (x, on(.106)-.0043, .106), (90-11.8, 0, 0)))
        for j, z in enumerate((.098, .114)):
            parts.append(K.move(K.revolve(f'key_{i}{j}', [(0, 0), (.0048, 0), (.0048, .0016), (.0040, .0022), (0, .0024)], key, 20), (x*.56, on(z)-.0043, z), (90-11.8, 0, 0)))
    parts += [K.box(f'foot_{i}', (x, y, .0003), (x+.02, y+.02, .0125), black) for i, (x, y) in enumerate(((-.12, .02), (.10, .02), (-.12, .22), (.10, .22)))]
    return parts+levers, joints


@K.model
def black_stapler(open_deg=7.5):
    """Black desk stapler, its nose to +x. The upper arm (joint 'arm') turns about its back end: it stands `open_deg` open on a weak spring, + down until it lies on the base.
    Origin on the table under its middle; drawn shut and then turned open."""
    black, soft = K.material('toaster_st_black', (.035, .036, .042), .45), K.material('toaster_st_soft', (.075, .080, .095), .6)
    steel = K.material('toaster_st_steel', (.70, .71, .72), .25, .85)
    base = K.extrude('base', [(-.0830, 0), (.0800, 0), (.0840, .0030), (.0840, .0085), (.0800, .0105), (-.0480, .0105),
                              (-.0560, .0215), (-.0800, .0215), (-.0840, .0170),
                              (-.0840, .0030)], -.0145, .0145, black, .0018, 2, axes='xzy')
    base = K.join(base, K.box('anvil', (.0600, -.0060, .01052), (.0800, .0060, .0113), steel))
    top = [(.0400, .0465), (.0300, .0470), (.0200, .0473), (.0100, .0475), (0, .0476), (-.0100, .0476), (-.0200, .0475),
           (-.0350, .0472), (-.0550, .0460), (-.0720, .0420), (-.0830, .0340), (-.0860, .0270)]
    arm = K.extrude('arm', [(-.0850, .0240), (-.0450, .0230), (-.0400, .0185), (.0860, .0185), (.0885, .0215),
                            (.0870, .0300), (.0800, .0385), (.0700, .0425), (.0600, .0445),
                            (.0500, .0458)]+top, -.0135, .0135, soft, .0030, 3, axes='xzy')
    arm = K.join(arm, K.box('rail', (-.0400, -.0065, .0125), (.0840, .0065, .0183), steel, .0008, 1))
    H, a = np.array([-.0700, 0., .0260]), np.radians(open_deg)
    K.move(arm, tuple(-H))
    K.move(arm, (0, 0, 0), (0, -open_deg, 0))
    arm.name, arm.location = 'arm', tuple(H)
    return [base, arm], dict(arm=dict(joint='hinge', axis=[0., 1., 0.], limits=[0., float(a)], q0=0., stiffness=3., rest=-.09))


def _gold(path, w=640, h=960):
    from PIL import ImageFont
    im = Image.new('RGB', (w, h), (196, 48, 30))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 110, h], fill=(26, 28, 36))
    for k, t in enumerate(('ROGET\'S', 'THESAURUS')):
        d.text((w*.60, h*(.42+.09*k)), t, fill=(222, 178, 92), font=ImageFont.load_default(64), anchor='mm', stroke_width=2)
    im.rotate(-90, expand=True).save(path)
    return path


@K.model
def red_book(size=(.231, .152, .046)):
    """Thick red hardback lying flat, black spine to +y, its top to +x. Origin under its middle."""
    X, Y, H = size[0]/2, size[1]/2, size[2]
    red, black = K.material('toaster_red_cloth', (.62, .06, .025), .6), K.material('toaster_black_cloth', (.025, .027, .035), .6)
    paper = K.material('toaster_pages', (.80, .74, .58), .85)
    back = K.box('back', (-X, -Y, .0002), (X, Y-.0040, .0030), red, .0008, 1)
    cover = K.box('cover', (-X, -Y, H-.0030), (X, Y-.0040, H), red, .0008, 1)
    K.paint(cover, K.material('toaster_red_cover', rough=.6, image=_gold(K.TEX/'toaster_red_cover.png')), lambda c, n: n.z > .9)
    K.fit_uv(cover, (-X, -Y), (X, Y))
    return [back, cover, K.box('spine', (-X, Y-.0039, .0002), (X, Y, H), black, .0010, 2),
            K.box('pages', (-X+.004, -Y+.004, .0031), (X-.004, Y-.0041, H-.0031), paper)]


def _quiz(path, side=False, s=600):
    from PIL import ImageFont
    im = Image.new('RGB', (s, s), (74, 172, 218))
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default
    if side:
        d.rectangle([s*.5, 0, s, s], fill=(150, 200, 40))
        d.rectangle([0, s*.86, s, s], fill=(200, 24, 40))
        d.text((s*.5, s*.42), 'WHO WOULD WIN', fill=(24, 40, 96), font=f(74), anchor='mm', stroke_width=3, stroke_fill=(24, 40, 96))
    else:
        d.rectangle([0, 0, s, s*.10], fill=(150, 200, 40))
        d.rectangle([0, s*.9, s, s], fill=(220, 40, 120))
        for k, (t, c) in enumerate((('WHO', (22, 38, 92)), ('WOULD', (206, 34, 60)), ('WIN!', (22, 38, 92)))):
            d.text((s*.5, s*(.26+.24*k)), t, fill=c, font=f(170), anchor='mm', stroke_width=8, stroke_fill=c)
    im.save(path)
    return path


@K.model
def quiz_box(size=(.088, .078, .053)):
    """Small bright box of a card game: blue and green, big letters on the lid, red below."""
    X, Y, H = size[0]/2, size[1]/2, size[2]
    ob = K.box('box', (-X, -Y, 0), (X, Y, H), K.material('toaster_quiz_side', rough=.4, image=_quiz(K.TEX/'toaster_quiz_side.png', True)), .0010, 1)
    K.fit_uv(ob, (-X, 0), (X, H), (0, 2))
    for ax in (0, 1):                                   # the short sides get the picture along y
        uv = ob.data.uv_layers['UVMap'].data
        for f in ob.data.polygons:
            if ax == 0 and abs(f.normal.x) > .9:
                for li in f.loop_indices:
                    p = ob.data.vertices[ob.data.loops[li].vertex_index].co
                    uv[li].uv = ((p.y+Y)/(2*Y), p.z/H)
            if ax == 1 and f.normal.z > .9:
                for li in f.loop_indices:
                    p = ob.data.vertices[ob.data.loops[li].vertex_index].co
                    uv[li].uv = ((p.x+X)/(2*X), (p.y+Y)/(2*Y))
    K.paint(ob, K.material('toaster_quiz_top', rough=.4, image=_quiz(K.TEX/'toaster_quiz_top.png')), lambda c, n: n.z > .9)
    return [ob]


@K.model
def grey_eraser(size=(.125, .050, .040), points=0.):
    """Dark grey board eraser with a paler felt below. points: points this far apart along its edges; without them the nearest one is 6 cm from jaws that hold it in the middle, and a success rule that measures by points takes it for let go."""
    X, Y, H = size[0]/2, size[1]/2, size[2]
    dark = K.material('toaster_eraser', (.11, .125, .14), .8)
    ob = K.extrude('eraser', K.subdivide([(-X, -Y), (X, -Y), (X, Y), (-X, Y)], points), 0, H, dark, .0025,
                   2) if points else K.box('eraser', (-X, -Y, 0), (X, Y, H), dark, .0025, 2)
    return [K.paint(ob, K.material('toaster_felt', (.30, .33, .36), .95), lambda c, n: c.z < .0045)]


def _oak(path, w=1400, h=640):
    r = np.random.default_rng(1107)
    fine = np.repeat(r.normal(0, 1, (h, w//50+1)), 50, 1)[:, :w]
    board = np.repeat(np.repeat(r.normal(0, 1, (8, 5)), h//8, 0), w//5, 1)
    im = np.array([206, 150, 72])+fine[..., None]*4.5+board[..., None]*7
    Image.fromarray(np.uint8(np.clip(im, 0, 255))).filter(ImageFilter.GaussianBlur(1.3)).save(path)
    return path


@K.model
def toaster_lounge(top=-.130, corner=(.538, -.685), along=110.5, wide=.80, long=1.75):
    """The room of the stapler, in the arm's frame: an oak table whose right front corner (seen from the arm) is `corner`, running `along` degrees; a second one behind it; a dark blue wall
    with two bright windows and a black bench beyond, white walls elsewhere with a fridge, a low ceiling with lamps; under the arm a black table with a black board and orange clamps."""
    oak = K.material('toaster_oak', rough=.35, image=_oak(K.TEX/'toaster_oak.png'))
    edge, black = K.material('toaster_oak_edge', (.55, .33, .11), .5), K.material('toaster_i_black', (.022, .023, .026), .5)
    blue, white = K.material('toaster_wall_blue', (.045, .125, .21), .8), K.material('toaster_wall_white', (.66, .66, .64), .85)
    wood, steel = K.material('toaster_floor', (.13, .075, .055), .6), K.material('toaster_i_steel', (.45, .46, .48), .35, .7)
    g, c = top-.74, (*corner, 0)
    out = lambda o: K.move(o, c, (0, 0, along))          # local: x along the table, y from the far side (-wide) to the arm's side (0)
    parts = []
    for i, x in enumerate((0., long+.02)):
        t = K.box(f'table_{i}', (x, -wide, top-.032), (x+long, 0, top), edge, .003, 2)
        K.paint(t, oak, lambda c, n: n.z > .9)
        K.fit_uv(t, (x, -wide), (x+long, 0))
        parts.append(t)
        parts += [K.box(f'leg_{i}{a}{b}', (x+u, v, g), (x+u+.05, v+.05, top-.0325),
                        steel) for a, u in enumerate((.12, long-.17)) for b, v in enumerate((-wide+.08, -.13))]
    far = -wide-1.0
    parts += [K.box('wall_blue', (-.9, far-.1, g), (4.6, far, 1.75), blue),
              K.box('bench_seat', (-.7, far+.0003, g+.12), (4.4, far+.62, g+.43), black, .03, 2),
              K.box('bench_back', (-.7, far+.0003, g+.4303), (4.4, far+.20, g+.86), black, .03, 2)]
    parts += [K.box(f'window_{i}', (a, far+.0003, .22), (a+1.0, far+.02, .95),
                    K.material('toaster_window', (1., 1., .98), .5, emit=5.)) for i, a in enumerate((.3, 1.6))]
    sheet = K.box('sheet', (-.140, -.105, .0002), (.140, .105, .0007), K.material('toaster_sheet', (.88, .88, .87), .6))
    marks = [K.move(K.extrude(f'mark_{i}', K.circle(.017, 20), .00075, .0012, black), (x, .045, 0)) for i, x in enumerate((-.045, .035))]
    parts = [out(o) for o in parts]+[K.move(o, (.332, .558, top), (0, 0, 60)) for o in (sheet, *marks)]
    box = lambda n, lo, hi, m, *r: K.box(n, lo, hi, m, *r)
    parts += [box('floor', (-3.2, -4.2, g-.08), (3.6, 4.6, g-.0003), wood),
              box('ceiling', (-3.2, -4.2, 1.7505), (3.6, 4.6, 1.83), white),
              box('wall_back', (-3.3, -4.2, g), (-3.2003, 4.6, 1.75), white),
              box('wall_end', (-3.2, -4.3, g), (3.6, -4.2003, 1.75), white),
              box('wall_left', (-3.2, 4.6003, g), (3.6, 4.7, 1.75), white),
              box('fridge', (.2, -4.2, g), (.95, -3.5, .95), steel, .01, 1),
              box('kitchen', (-1.6, -4.2, g), (.18, -3.6, g+.92), white, .01, 1),
              box('shelf', (-1.6, -4.2, .45), (.18, -3.85, 1.15), white, .01, 1)]
    parts += [box('arm_table', (-.95, -.62, top-.030), (.140, .33, top+.005), black, .004, 1),
              box('board', (-.62, -.30, top+.0053), (.140, .30, -.012), K.material('toaster_i_board', (.035, .035, .040), .55), .002, 1)]
    parts += [box(f'arm_leg_{i}', (x, y, g), (x+.06, y+.06, top-.0303),
                  black) for i, (x, y) in enumerate(((-.90, -.58), (-.90, .22), (.05, -.58), (.05, .22)))]
    parts += [box(f'clamp_{i}', (.085, y-.012, -.0117), (.138, y+.012, .022),
                  K.material('toaster_clamp', (.80, .13, .02), .5), .003, 1) for i, y in enumerate((-.24, .22))]
    parts += [box('screen', (-.90, -.45, .02), (-.86, .15, .46), black, .006, 1),
              box('screen_foot', (-.95, -.25, top+.0053), (-.80, -.05, .0197), black, .004, 1)]
    lamp = K.material('toaster_lamp', (1., .98, .94), .5, emit=14.)
    return parts+[box(f'lamp_{i}', (x, y, 1.735), (x+.6, y+.6, 1.7502),
                      lamp) for i, (x, y) in enumerate(((.3, -.5), (-1.6, -.5), (.3, 1.6), (-1.6, -2.6), (.3, -2.6)))]


@K.model
def push_bin(length=.386, width=.327, height=.560, r=.094, axis=.110, open_=103.):
    """White kitchen bin with a push button on its rim (dining_white.push_bin_flat, measured anew with the lid shut): the lid reaches almost to the far end and turns about a line at x = axis,
    a quarter of the way in, so that its short end dips into the bin. Parts: 'button' (slides 5 mm down on a spring), 'lid' (0 shut). z = 0 is the rim's top, the origin its middle."""
    from models.white_kitchen import _loop
    white, bag = K.material('bin_white', (.80, .80, .79), .42), K.material('bin_bag', (.74, .75, .76), .55)
    band, grey = K.material('bin_band', (.80, .42, .30), .5), K.material('toaster_bin_button', (.62, .63, .62), .5)
    label = K.material('toaster_bin_label', (.72, .16, .04), .6)
    a, b = length/2, width/2
    x0, x1, half, lid_r = -.147, .165, .116, .050
    body = K.loft('body', [_loop(-a*u, a*u, b*u, r*.8, z) for u, z in ((.80, -height), (.815, -height+.006), (.945, -.052), (.945, -.0350))], white)
    parts = [K.cut(body, K.loft('hollow', [_loop(-a*u, a*u, b*u, r*.7, z) for u, z in ((.72, -height+.05), (.88, -.034), (.88, .02))], bag))]
    parts += [K.cut(K.loft('band', [_loop(-a*.962, a*.962, b*.962, r*.8, z) for z in (-.0500, -.0420)], band),
                    K.loft('band_h', [_loop(-a*.9465, a*.9465, b*.9465, r*.8, z) for z in (-.07, -.02)], band))]
    frame = K.cut(K.loft('frame', [_loop(-a, a, b, r, -.0345), _loop(-a, a, b, r, -.006), _loop(-a+.006, a-.006, b-.006, r-.006, 0.)], white),
                  K.loft('frame_h', [_loop(x0-.004, x1+.004, half+.004, lid_r+.004, z) for z in (-.055, .02)], white))
    y0, y1 = -.048, .030
    K.cut(frame, K.extrude('pocket', K.rounded_rect((-.1830, y0-.001), (-.1560, y1+.001), .008, 5), -.0160, .02, grey))
    parts.append(frame)
    button = K.extrude('button', K.rounded_rect((-.1820, y0), (-.1570, y1), .0075, 5), -.0080, .0020, grey, .0012, 2)
    edge = [(.009*(1-sin(t)), -.009*(1-cos(t))) for t in np.linspace(pi/2, 0, 5)]
    lid = K.cut(K.loft('lid', [_loop(x0, x1, half, lid_r, -.022)]+[_loop(x0+u, x1-u, half-u, lid_r-u, w) for u, w in edge], white),
                K.loft('lid_h', [_loop(x0+.004, x1-.004, half-.004, lid_r-.004, -.04),
                                 _loop(x0+.004, x1-.004, half-.004, lid_r-.004, -.0100),
                                 _loop(x0+.011, x1-.011, half-.011, lid_r-.011, -.0035)], white))
    panel = K.loft('lid_panel', [_loop(x0+.060, x1-.100, half-.045, .030, z) for z in (-.0060, -.00345)], white)
    pin = axis, 0., -.006
    lid = K.move(K.gather('lid', [lid, panel]), tuple(-c for c in pin))
    lid.location = pin
    return parts+[button, lid], dict(button=dict(joint='slide', axis=[0., 0., 1.], limits=[-.0050, 0.], q0=0., stiffness=400., rest=.003),
                                     lid=dict(joint='hinge', axis=[0., 1., 0.], limits=[0., float(np.radians(open_))], q0=0.))


