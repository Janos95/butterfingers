"""What was put into and taken out of small microwaves and refrigerators: the appliances, the dishes with food, and the rooms.
Dishes and appliances stand on z = 0. Sizes were fitted to clicked points in the wrist videos, together with the recorded hand path."""
from math import cos, pi, radians, sin

import bmesh
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, textures as T
from models.room import GROUND, ceiling, lamps


# ---- pictures

def _flower_cloth(path, size=1.36, teal=((.50, .73, .73), (.58, .78, .78))):
    """Teal cloth, `size` metres across: rows of outlined white flowers with orange hearts, a chain of small rings along the front and a paler checked border before it."""
    n = 2048
    s = n/size
    y, x = (np.mgrid[0:n, 0:n]+.5)/n*size-size/2
    y = -y                                               # the picture's first row lies at +y
    weave = .5+.25*np.sin(2*np.pi*x*s/4)+.25*np.sin(2*np.pi*y*s/4)
    rgb = T._mix(teal[0], teal[1], T._noise(n, n, (5, 5), 4))
    rgb = T._mix(rgb, np.broadcast_to([.74, .87, .87], rgb.shape), np.clip((-.176-y)/.004, 0, 1)*(.45+.35*(((x/.05 % 2) < 1) ^ ((y/.05 % 2) < 1))))
    im = Image.fromarray((np.clip(rgb*(.965+.05*weave)[..., None], 0, 1)*255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    white = (236, 243, 242)

    def ring(cx, cy, a, b, turn, w):
        t = np.linspace(0, 2*np.pi, 60)
        u, v = a*np.cos(t), b*np.sin(t)*(1+.25*np.cos(t))
        p = [((cx+u_*cos(turn)-v_*sin(turn)+size/2)*s, (cy+u_*sin(turn)+v_*cos(turn)+size/2)*s) for u_, v_ in zip(u, v)]
        d.line(p+p[:2], fill=white, width=round(w*s), joint='curve')
    for row in range(3):
        for k in range(-3, 4):
            cx, cy = -.05+.33*k+.165*(row % 2), .052-.29*row     # downwards in the picture is towards the person
            for j in range(6):
                b = 2*pi*j/6+.3+k
                ring(cx+.044*cos(b), cy+.044*sin(b), .025, .0135, b, .0055)
            q = .0085
            d.ellipse([(cx-q+size/2)*s, (cy-q+size/2)*s, (cx+q+size/2)*s, (cy+q+size/2)*s], fill=(222, 150, 96))
    for k in range(-30, 31):
        ring(.0245*k, .166, .0095 if k % 3 else .013, .0055 if k % 3 else .0085, 0, .0022)
    im.save(path, quality=93)
    return path


def _panel_print(path):
    """Print around the two knobs of the control panel, 100 x 230 mm."""
    w, h = 800, 1840
    im = Image.new('RGB', (w, h), (238, 240, 241))
    d = ImageDraw.Draw(im)
    ink = (112, 118, 124)
    for cy, marks in ((.295, 7), (.745, 13)):
        cx, cy = w/2, cy*h
        for k in range(marks):
            a = radians(-225+k*270/(marks-1))
            x, y = cx+275*cos(a), cy+275*sin(a)
            if marks == 7:
                d.rounded_rectangle([x-20, y-14, x+20, y+14], 6, outline=ink, width=5)
            else:
                d.text((x, y), str(5*k if k else 0), fill=ink, font=ImageFont.load_default(38), anchor='mm')
            d.line([cx+232*cos(a), cy+232*sin(a), cx+246*cos(a), cy+246*sin(a)], fill=ink, width=6)
        d.text((cx, cy-335), 'POWER' if marks == 7 else 'MINUTES', fill=ink, font=ImageFont.load_default(40), anchor='mm')
    im.save(path, quality=94)
    return path


def _warning(path):
    """Safety note printed along the door frame, 110 x 18 mm."""
    w, h = 1320, 216
    im = Image.new('RGB', (w, h), (237, 239, 240))
    d = ImageDraw.Draw(im)
    ink = (128, 132, 136)
    d.polygon([(110, 24), (205, 186), (15, 186)], outline=ink, width=12)
    d.line([110, 80, 110, 136], fill=ink, width=12)
    d.ellipse([103, 150, 117, 164], fill=ink)
    f = ImageFont.load_default(44)
    d.text((260, 62), 'CAUTION  hot surface inside the oven', fill=ink, font=f, anchor='lm')
    d.text((260, 146), 'do not run the oven while it is empty', fill=ink, font=f, anchor='lm')
    im.save(path, quality=94)
    return path


def _bar_note(path):
    """Yellow safety note on top of the bar fridge, 110 x 56 mm."""
    im = Image.new('RGB', (660, 336), (243, 224, 40))
    d, r = ImageDraw.Draw(im), np.random.default_rng(4)
    d.rectangle([250, 22, 410, 46], fill=(60, 56, 30))
    for k in range(11):
        d.rectangle([30, 70+k*22, 30+int(r.integers(300, 600)), 78+k*22], fill=(96, 90, 40))
    im.save(path)
    return path


def _steamed(path):
    """Steamed dough: warm white, faintly mottled."""
    n = 512
    t, f = T._noise(n, n, (6, 6), 4), T._noise(n, n, (70, 70), 2)
    return T._save(path, T._mix([.945, .925, .800], [.975, .960, .860], t)*(.975+.04*f)[..., None])


def _cola_label(path):
    """Red sleeve with a white wave and lettering, 182 x 38 mm."""
    im = Image.new('RGB', (1456, 304), (198, 34, 30))
    d = ImageDraw.Draw(im)
    for x0 in (0, 728):
        d.text((x0+330, 130), 'Cola', fill=(245, 240, 238), font=ImageFont.load_default(150), anchor='mm')
        d.line([(x0+k*8, 236+16*sin(k/12)) for k in range(82)], fill=(245, 240, 238), width=14, joint='curve')
        d.rectangle([x0+640, 40, x0+716, 262], fill=(238, 238, 234))
        for k in range(12):
            d.rectangle([x0+650, 52+k*17, x0+706, 56+k*17+(k % 3)*3], fill=(40, 40, 40))
    im.save(path)
    return path


# ---- microwave

W, H, LIP = .136, .168, .044                             # half width and height of the opening, and its sill above the table
LEFT, RIGHT, SIDE, TOP, BACK = -.150, .177, .278, .247, .330   # outer shell; the control panel reaches from RIGHT to SIDE
GLASS = .0425                                            # upper face of the glass turntable
HUB = .133                                               # its middle, behind the opening


@K.model
def compact_microwave(door='white', angle=-94., cord=True):
    """Small microwave with two knobs. x right, y into the cavity, z up from the table, origin at the middle of the opening.
    The door swings about its left edge; `angle` is how far it stands open. door='dark' has a black glass door."""
    white = K.material('mw_white', (.915, .93, .94), .20)
    inside = K.material('mw_cavity', (.80, .835, .85), .26)
    black = K.material('mw_black', (.025, .025, .03), .25)
    plan = [(LEFT, 0), (RIGHT, 0), (RIGHT, -.030), (SIDE, -.030), (SIDE, BACK), (LEFT, BACK)]
    body = K.extrude('mw_body', plan, .012, TOP, white, .005, 4)
    x0, x1, z0, z1 = -.141, .146, .030, .219
    K.cut(body, K.box('cavity', (x0, .012, z0), (x1, .300, z1), inside, .016, 5))
    mouth = [(x, z) for x, z in K.rounded_rect((-W, LIP), (W, LIP+H), .007, 4)]
    K.cut(body, K.extrude('mouth', mouth, -.02, .03, inside, axes='xzy'))
    K.bevel(body, .0022, 3, 50)
    parts = [body]

    # Pressed pads in the walls, the ceiling and the back.
    def pad(name, lo, hi, r, axis, at, out, mat=inside, t=.0016):
        axes = 'yzx' if axis == 0 else 'xzy' if axis == 1 else 'xyz'
        a, b = sorted((at-out*.003, at+out*t))
        return K.bevel(K.extrude(name, K.rounded_rect(lo, hi, r, 6), a, b, mat, axes=axes), .0011, 2)
    parts += [pad('pad_back', (-.105, .062), (.110, .190), .022, 1, .300, -1), pad('pad_left', (.055, .062), (.255, .180), .020, 0, x0, 1),
              pad('pad_right', (.055, .052), (.255, .108), .014, 0, x1, -1), pad('pad_top', (-.105, .050), (.110, .262), .045, 2, z1, -1)]
    # Punched vents and the wave guide's cover.
    perf = K.material('mw_holes', rough=.35, image=T.holes(K.TEX/'mw_holes.png', (.80, .835, .85), 16, .33))

    def punched(name, lo, hi, axes, pitch):
        p = K.box(name, lo, hi, perf, .0003, 1)
        return K.fit_uv(p, [0, 0], [16*pitch]*2, axes)
    parts += [punched('vent_right', (x1-.0006, .032, .128), (x1+.003, .112, .206), (1, 2), .0058),
              punched('vent_left', (x0-.003, .030, z1-.0215), (x0+.0006, .058, z1-.0085), (1, 2), .0045),
              punched('vent_slot', (x0-.003, .066, z1-.0145), (x0+.0006, .205, z1-.0085), (1, 2), .0042),
              K.box('mica', (x1-.0010, .122, .098), (x1+.003, .196, .166), K.material('mica', (.58, .60, .57), .55), .0008, 2)]
    # Front: latch slots, the note between them, the panel with its knobs.
    for name, z in (('latch_top', LIP+.127), ('latch_low', LIP+.040)):
        slot = K.box(name, (W+.030, -.0004, z-.0095), (W+.0385, .004, z+.0095), black)
        parts.append(slot)
    note = K.box('note', (W+.0265, -.0003, LIP+.058), (W+.0385, .003, LIP+.112), K.material('mw_note', rough=.35, image=_warning(K.TEX/'mw_note.png')))
    uv = K.fit_uv(note, (W+.0265, LIP+.058), (W+.0385, LIP+.112), (0, 2)).data.uv_layers['UVMap'].data
    for q in uv:
        q.uv = 1-q.uv[1], q.uv[0]                        # the lines run downwards
    parts.append(note)
    fy, px = -.030, (RIGHT+SIDE)/2
    sheet = K.box('panel_print', (RIGHT+.004, fy-.0003, .017), (SIDE-.004, fy+.003, TOP-.006),
                  K.material('mw_panel', rough=.24, image=_panel_print(K.TEX/'mw_panel.png')))
    parts.append(K.fit_uv(sheet, (RIGHT+.004, .017), (SIDE-.004, TOP-.006), (0, 2)))
    red = K.material('mw_mark', (.78, .16, .12), .4)
    knob = [(0, -.004), (.0255, -.004), (.0262, -.001), (.0262, .0022), (.0246, .0036), (.0222, .0042), (.0212, .0190),
            (.0200, .0208), (.0180, .0215), (0, .0215)]
    for name, z, turn in (('knob_power', .177, 0), ('knob_timer', .073, 90)):
        k = K.revolve(name, knob, white, 56)
        mark = K.box('mark', (-.0011, .0085, .0205), (.0011, .0190, .0219), red, .0003, 1)
        K.move(mark, rot=(0, 0, turn))
        K.join(k, mark)
        parts.append(K.move(k, (px, fy, z), (90, 0, 0)))
    for i, (x, y) in enumerate(((LEFT+.035, .035), (SIDE-.035, .035), (LEFT+.035, BACK-.035), (SIDE-.035, BACK-.035))):
        foot = K.revolve(f'foot_{i}', [(0, 0), (.0100, 0), (.0112, .0015), (.0120, .0135), (0, .0135)], K.material('mw_rubber', (.07, .07, .075), .8), 24)
        parts.append(K.move(foot, (x, y, 0)))
    # Roller ring, coupler and the glass on top.
    glass, grey = K.material('mw_glass', (.72, .79, .79), .06), K.material('mw_roller', (.62, .65, .66), .45)
    z = GLASS-.0055
    plate = [(0, .0020), (.0110, .0020), (.0130, .0026), (.0560, .0026), (.0590, .0030), (.1090, .0030), (.1145, .0022),
             (.1225, .0040), (.1262, .0062), (.1275, .0078), (.1266, .0088),
             (.1246, .0086), (.1205, .0068), (.1140, .0055), (.0905, .0055), (.0890, .0062), (.0875, .0055), (.0600, .0055),
             (.0585, .0062), (.0570, .0055), (.0170, .0055), (.0155, .0063), (.0130, .0063), (.0115, .0055), (0, .0055)]
    parts.append(K.move(K.revolve('glass', plate, glass, 96), (0, HUB, z)))
    parts.append(K.move(K.revolve('hub', [(0, -.009), (.012, -.009), (.012, .0010), (.009, .0030), (0, .0030)], grey, 24), (0, HUB, z)))
    hoop = K.revolve('hoop', [(.084+.0022*cos(a), -.0028+.0016*sin(a)) for a in [2*pi*k/10 for k in range(10)]], grey, 72)
    parts.append(K.move(hoop, (0, HUB, z)))
    for k in range(3):
        a = 2*pi*k/3+.5
        wheel = K.revolve(f'wheel_{k}', [(0, .0868), (.0036, .0868), (.0042, .0874), (.0042, .0926), (.0036, .0932), (0, .0932)], grey, 20)
        parts.append(K.move(K.move(wheel, rot=(0, 90, 0)), (0, HUB, z-.0024), (0, 0, a*180/pi)))
    if cord:                                             # the mains lead lies in a loop beside the oven
        run = [(LEFT+.060, BACK+.004, .060), (LEFT+.050, BACK+.022, .040), (LEFT+.010, BACK+.025, .010),
               (LEFT-.040, .245, .0032), (LEFT-.085, .150, .0032), (LEFT-.092, .070, .0032),
               (LEFT-.060, .014, .0032), (LEFT-.018, .002, .0032)]
        parts.append(K.sweep('lead', K.smooth(run, 8), K.circle(.0030, 12),
                             K.material('mw_lead', (.84, .85, .83) if door == 'white' else (.06, .06, .065), .5)))

    # The door in its own frame: hinge at the origin, closed along +x, its outside at -y.
    dark = door == 'dark'
    skin = K.material('mw_door_dark', (.10, .115, .125), .30) if dark else white
    w, zl, zh, t = RIGHT-LEFT-.003, .015, TOP-.003, .030
    leaf = K.box('door', (0, -t, zl), (w, 0, zh), skin, .0045, 4)
    ring = lambda m, y, r: [(x, y, z) for x, z in K.rounded_rect((m, zl+m), (w-m, zh-m), r, 6)]
    K.join(leaf, K.loft('ridge', [ring(.0215, -.004, .018), ring(.0215, .0004, .018), ring(.0238, .0020, .017)], skin))      # a raised frame, then the pressed dish
    K.cut(leaf, K.loft('dish',
                       [ring(.0270, .006, .018), ring(.0275, .0018, .018), ring(.0310, -.0008, .017), ring(.0350, -.0062, .016), ring(.0395, -.0100, .015)],
                       skin))
    K.cut(leaf, K.loft('pane', [ring(.024, -.05, .014), ring(.024, -t+.0016, .014)], skin))
    K.bevel(leaf, .0010, 2)
    screen = K.material('mw_screen_dark', rough=.10, image=T.holes(K.TEX/'mw_screen_dark.png', (.13, .14, .145), 16, .30)) if dark else \
        K.material('mw_screen', rough=.22, image=T.holes(K.TEX/'mw_screen.png', (.80, .815, .82), 16, .20))
    K.paint(leaf, screen, lambda c, n: abs(n.y) > .99 and .040 < c.x < w-.040 and zl+.040 < c.z < zh-.040 and abs(c.y+.0100) < .0004)
    K.paint(leaf, K.material('mw_pane', (.02, .022, .026), .05), lambda c, n: abs(n.y) > .99 and abs(c.y+t-.0016) < .0004)
    K.fit_uv(leaf, [0, 0], [.048, .048], (0, 2))
    clip = K.material('mw_clip', (.80, .82, .83) if not dark else (.12, .12, .13), .4)
    for i, h in enumerate((LIP+.040, LIP+.127)):
        K.join(leaf, K.box(f'clip_{i}', (w-.0125, -.002, h-.006), (w-.0065, .010, h+.006), clip, .0012, 2))
    hinge = dict(joint='hinge', origin=[LEFT+.001, -.003, 0.], axis=[0., 0., 1.], limits=[-2.3, 0.], q0=radians(angle))
    leaf.location = hinge['origin']
    return parts+[leaf], {'door': hinge}


def _grating(name, bars, z0, z1, mat, r=.0008):
    """Plate with rows of square holes as one solid. bars = (x, y): along each axis the edges of the bars, two for each bar."""
    X, Y = bars
    bm = bmesh.new()
    V = [[[bm.verts.new((x, y, z)) for z in (z0, z1)] for y in Y] for x in X]
    full = lambda i, j: 0 <= i < len(X)-1 and 0 <= j < len(Y)-1 and (i % 2 == 0 or j % 2 == 0)
    for i in range(len(X)-1):
        for j in range(len(Y)-1):
            if not full(i, j):
                continue
            a, b, c, d = V[i][j], V[i+1][j], V[i+1][j+1], V[i][j+1]
            bm.faces.new([q[1] for q in (a, b, c, d)])
            bm.faces.new([q[0] for q in (d, c, b, a)])
            for (p, q), (k, l) in (((a, b), (i, j-1)), ((b, c), (i+1, j)), ((c, d), (i, j+1)), ((d, a), (i-1, j))):
                if not full(k, l):
                    bm.faces.new((p[0], q[0], q[1], p[1]))
    return K.bevel(K._object(name, bm, mat), r, 1, 60)


BAR_LIP = .055                                           # floor of the bar fridge's inside above the table


@K.model
def bar_fridge(angle=135., shelf=.21):
    """Small black refrigerator with a white inside, its door open. x right, y into it, z up from the table, origin in the middle of the front.
    The door hangs on the right and is turned `angle` degrees. `shelf` is how high the top of the white grating lies above the inside's floor."""
    black, white = K.material('bar_black', (.030, .032, .036), .30), K.material('bar_liner', (.89, .905, .90), .30)
    dark, rubber = K.material('bar_vent', (.10, .105, .11), .6), K.material('bar_rubber', (.045, .045, .05), .75)
    w, z0, h, deep = .1813, BAR_LIP, .4122, .262
    X, top, back = w+.016, z0+h+.018, .43
    body = K.box('bar_body', (-X, 0, .020), (X, back, top), black, .004, 3)
    K.cut(body, K.box('bar_inside', (-w, -.02, z0), (w, deep, z0+h), white, .010, 4))
    K.cut(body, K.loft('bar_flare',
                       [[(x, y, z) for x, z in K.rounded_rect((-w-q, z0-q), (w+q, z0+h+q), .010, 5)] for q, y in ((.0045, -.01), (.0035, 0), (-.0005, .006))],
                       white))
    parts = [body]
    gasket = lambda q, y: [(x, y, z) for x, z in K.rounded_rect((-w-q, z0-q), (w+q, z0+h+q), .012, 5)]
    line = K.loft('bar_line', [gasket(.0075, .002), gasket(.0075, -.0012), gasket(.0060, -.0018)], rubber)
    K.cut(line, K.loft('hole', [gasket(.0044, .01), gasket(.0044, -.01)], rubber))
    parts.append(line)
    # Ribs on the lower half of the back wall, a step over the compressor, rails for the shelf.
    for i in range(10):
        x = -w+.026+i*(2*w-.052)/9
        parts.append(K.box(f'rib_{i}', (x-.0022, deep-.0050, z0+.004), (x+.0022, deep+.003, z0+.135), white, .0014, 2))
    parts.append(K.box('step', (-w+.004, deep-.0030, z0+.070), (w-.004, deep+.003, z0+.073), white, .0009, 1))
    for k in (.115, .18, .245):
        for s in (-1, 1):
            z, a, b = z0+k+shelf-.21-.0002, s*(w+.003), s*(w-.0060)
            parts.append(K.box(f'rail_{k}_{s}', (min(a, b), .055, z-.0125), (max(a, b), deep-.004, z-.0085), white, .0012, 2))
    bars = lambda lo, hi, n, t: [lo+(hi-lo-t)*k/n+q for k in range(n+1) for q in (0, t)]
    z = z0+shelf
    parts.append(_grating('shelf', (bars(-w+.0012, w-.0012, 10, .0050), bars(.050, deep-.0060, 6, .0050)), z-.0060, z, white))
    parts.append(K.box('shelf_front', (-w+.0012, .0415, z-.0125), (w-.0012, .0498, z), white, .0022, 3))
    # Vents, fan and thermostat on the back wall.
    y = deep
    for row, (n, x0, zc, l) in enumerate(((13, -.044, .345, .015), (13, -.044, .327, .015), (13, -.044, .173, .016))):
        for i in range(n):
            x = x0+i*.0070
            parts.append(K.box(f'slot_{row}_{i}', (x-.0019, y-.0006, z0+zc-l/2), (x+.0019, y+.002, z0+zc+l/2), dark, .0004, 1))
    for i, r in enumerate((.007, .0135, .020, .0265, .033)):
        ring = K.revolve(f'fan_{i}', [(r-.0018, -.002), (r+.0018, -.002), (r+.0018, .0006), (r-.0018, .0006)], dark, 40)
        parts.append(K.move(ring, (-.002, y, z0+.265), (90, 0, 0)))
    dial = [(.074+.022*cos(a), z0+.352+.022*sin(a)) for a in [radians(-60+300*k/24) for k in range(25)]]
    parts.append(K.sweep('dial', [(x, y-.0002, q) for x, q in dial], [(-.0014, -.0008), (.0014, -.0008), (.0014, .0008), (-.0014, .0008)], dark, (0, 1, 0)))
    parts.append(K.box('dial_plate', (.045, y-.0004, z0+.320), (.103, y+.002, z0+.384), K.material('bar_plate', (.86, .875, .87), .35), .0003, 1))
    # On top the yellow note, below the feet.
    parts.append(K.box('bar_note', (-X+.012, .010, top-.001), (-X+.122, .066, top+.0004),
                       K.material('bar_note', rough=.6, image=_bar_note(K.TEX/'bar_note.png'))))
    K.fit_uv(parts[-1], (-X+.012, .010), (-X+.122, .066))
    for i, (x, q) in enumerate(((-X+.045, .035), (X-.045, .035), (-X+.045, back-.05), (X-.045, back-.05))):
        parts.append(K.move(K.revolve(f'bar_foot_{i}',
                                      [(0, 0), (.015, 0), (.0165, .002), (.0165, .006), (.007, .008), (.007, .0198), (0, .0198)],
                                      rubber, 28), (x, q, 0)))
    # Door, in its own frame: hinge at the origin, closed along -x, its inside at +y.
    b, t = 2*X-.002, .043
    leaf = K.box('bar_door', (-b, -t, .024-0), (0, 0, top-.002), black, .006, 4)
    rim = lambda m, y, r: [(x, y, z) for x, z in K.rounded_rect((-b+m, .024+m), (-m, top-.002-m), r, 6)]
    seal = K.loft('bar_seal', [rim(.006, -.002, .010), rim(.006, .0045, .010), rim(.0085, .0075, .010)], rubber)
    liner = K.loft('bar_door_liner', [rim(.0255, .0010, .016), rim(.0255, .0100, .016), rim(.0290, .0165, .015), rim(.0330, .0180, .013)], white)
    door = [leaf, seal, liner]
    u0, u1 = -b+.045, -.045
    for i in range(6):                                   # pressed arches
        x, r = u0+.022+i*(u1-u0-.044)/5, .0165
        arch = [(x-r, .20)]+[(x+r*cos(a), .425+r*sin(a)) for a in [pi-pi*k/12 for k in range(13)]]+[(x+r, .20)]
        door.append(K.sweep(f'arch_{i}', [(p, .0182, q) for p, q in arch], K.circle(.0020, 8), white, (0, 1, 0)))
    door.append(K.box('bar_door_shelf', (u0-.004, .0150, .062), (u1+.004, .046, .150), white, .010, 4))
    for p in door:
        K.move(p, (X-.001, -.0095, 0), (0, 0, angle))
    parts += door+[K.box('bar_hinge', (X-.040, -.026, top+.0002), (X-.002, .030, top+.0042), black, .0010, 2)]
    return parts


@K.model
def display_fridge(angle=115., shelves=(.843, .68, .562, .30), width=.39, depth=.344, height=1.21):
    """Narrow black display refrigerator, black inside too, with glass shelves behind black front bars and a glass door. x right, y into it, z up from the
    floor, origin in the middle of the front. The door hangs on the right and is turned `angle` degrees. `shelves`: heights of the shelves' upper sides."""
    black, inside = K.material('display_black', (.030, .032, .034), .34), K.material('display_inside', (.022, .024, .025), .28)
    glass, pane = K.material('display_shelf', (.060, .072, .074), .05), K.material('display_pane', (.66, .72, .73), .08)
    bar, rubber = K.material('display_bar', (.035, .037, .040), .14), K.material('display_rubber', (.05, .05, .055), .7)
    w, t = width/2, .009
    foot, top, back = .095, height-.050, depth-.022
    body = K.box('display_body', (-w, 0, .012), (w, depth, height), black, .004, 3)
    K.cut(body, K.box('display_hollow', (-w+t, -.02, foot), (w-t, back, top), inside, .005, 3))
    parts = [body]
    # Raised panel on the back wall with an air slot above and below, ledge of the lamp under the ceiling.
    parts.append(K.box('display_panel', (-w+.055, back-.0060, foot+.05), (w-.055, back+.004, top-.05), inside, .0025, 3))
    for i, z in enumerate((foot+.030, top-.034)):
        for k in range(16):
            x = -.075+.010*k
            parts.append(K.box(f'display_slot_{i}_{k}', (x-.0030, back-.0008, z-.009), (x+.0030, back+.003, z+.009),
                               K.material('display_slot', (.10, .105, .11), .5), .0004, 1))
    parts.append(K.box('display_lamp', (-w+t+.002, .016, top-.020), (w-t-.002, .050, top+.003), bar, .003, 3))
    for i, z in enumerate(shelves):
        parts.append(K.box(f'display_shelf_{i}', (-w+t+.0012, .0425, z-.0050), (w-t-.0012, back-.0075, z), glass, .0008, 2))
        parts.append(K.box(f'display_bar_{i}', (-w+t+.0012, .0330, z-.0140), (w-t-.0012, .0421, z+.0004), bar, .0022, 3))
        for s in (-1, 1):                                # brackets under the glass
            a, b = s*(w-t+.003), s*(w-t-.010)
            parts.append(K.box(f'display_bracket_{i}_{s}', (min(a, b), .060, z-.0130), (max(a, b), back-.020, z-.0053), inside, .0015, 2))
    for i, (x, y) in enumerate(((-w+.04, .04), (w-.04, .04), (-w+.04, depth-.04), (w-.04, depth-.04))):
        parts.append(K.move(K.revolve(f'display_foot_{i}', [(0, 0), (.015, 0), (.017, .002), (.017, .0118), (0, .0118)], rubber, 24), (x, y, 0)))
    # Door in its own frame: hinge at the origin, closed along -x, its inside at +y.
    b, d, z0, z1 = width-.002, .036, .060, height-.004
    leaf = K.box('display_door', (-b, -d, z0), (0, 0, z1), black, .004, 3)
    K.cut(leaf, K.extrude('display_window', K.rounded_rect((-b+.038, z0+.038), (-.038, z1-.038), .004, 3), -.1, .1, black, axes='xzy'))
    seal = K.extrude('display_seal', K.rounded_rect((-b+.010, z0+.010), (-.010, z1-.010), .008, 4), .0002, .0075, rubber, .0015, 2, axes='xzy')
    K.cut(seal, K.extrude('hole', K.rounded_rect((-b+.026, z0+.026), (-.026, z1-.026), .004, 3), -.1, .1, rubber, axes='xzy'))
    door = [leaf, seal, K.box('display_pane', (-b+.0384, -.022, z0+.0384), (-.0384, -.012, z1-.0384), pane)]
    for p in door:
        K.move(p, (w-.001, -.0095, 0), (0, 0, angle))
    return parts+door+[K.box('display_hinge', (w-.045, -.024, height+.0002), (w-.002, .028, height+.0045), black, .0010, 2)]


# ---- food and dishes

@K.model
def flat_rim_plate(r=.070, height=.017):
    """Small white dish as thick as a mug's wall: a flat bowl with a sloping side and a narrow, nearly level rim. Its outer profile was read off its outline in the video."""
    glaze = K.material('dish_white', (.94, .955, .95), .14)
    e, h = r-.070, height
    top = [(0, .0042), (e+.034, .0042), (e+.0385, .0050), (e+.044, .0076), (e+.050, .0114), (e+.0545, h-.0025), (e+.058, h-.0013), (e+.063, h-.0008), (r-.0020, h-.0002), (r-.0006, h-.0005)]
    low = [(r, h-.0020), (r-.0004, h-.0042), (r-.0020, h-.0053), (e+.063, h-.0058), (e+.0595, h-.0067), (e+.055, h-.0088), (e+.050, h-.0114), (e+.0445, h-.0143), (e+.0415, h-.0158),
           (e+.0395, .0004), (e+.0380, 0), (e+.0362, .0004), (e+.0345, .0016), (0, .0016)]
    return [K.revolve('dish', K.smooth(top, 3)[:-1]+K.smooth(low, 3), glaze, 96)]


@K.model
def shallow_plate(r=.068, height=.015):
    """Small thin plate: a flat middle and a wide rim that rises 14 degrees all the way to its sharp edge."""
    glaze = K.material('plate_white', (.94, .95, .945), .13)
    q, h, t = r-.068, height, .0040
    top = [(0, .0040), (q+.034, .0040), (q+.0385, .0052), (q+.042, .0074), (q+.046, h-.0053), (r-.0030, h-.0004), (r-.0012, h), (r-.0003, h-.0004)]
    low = [(r, h-.0014), (r-.0006, h-.0027), (r-.0030, h-.0004-t-.0001), (q+.046, h-.0053-t), (q+.0425, .0036),
           (q+.0405, .0010), (q+.0385, 0), (q+.0360, 0), (q+.0345, .0012), (0, .0012)]
    return [K.revolve('plate', K.smooth(top, 3)[:-1]+K.smooth(low, 3), glaze, 96)]


@K.model
def wide_rim_plate(r=.0865, rim=.031, height=.0175):
    """White plate with a shallow well and a wide, level rim of even thickness."""
    glaze = K.material('plate_white', (.94, .95, .945), .13)
    w, h, t = r-rim, height, .0036
    top = [(0, .0046), (w-.013, .0046), (w-.0085, .0056), (w-.0035, h-.0044), (w, h-.0014), (w+.004, h-.0005),
           (r-.0030, h-.0001), (r-.0012, h), (r-.0003, h-.0004)]
    low = [(r, h-.0014), (r-.0006, h-.0026), (r-.0030, h-.0001-t), (w+.004, h-.0005-t), (w+.0005, h-.0014-t),
           (w-.0040, h-.0066-t), (w-.0075, .0030), (w-.0095, .0006), (w-.0115, 0), (w-.0140, 0), (w-.0155, .0014),
           (0, .0014)]
    plate = K.revolve('plate', K.smooth(top[:6], 3)+top[6:]+low[:2]+K.smooth(low[2:], 3), glaze, 96)
    if min(plate.data.polygons, key=lambda f: f.center.z).normal.z > 0:                             # the kit cannot tell which side is out when the well is as wide as the rim
        plate.data.flip_normals()
    return [plate]


@K.model
def noodles(r=.030, height=.013, strands=26, seed=3):
    """Small heap of yellow noodles on z = 0: a soaked lump with single strands curling over it."""
    lump, pale = K.material('noodle_lump', (.86, .74, .36), .5), K.material('noodle', (.93, .82, .45), .38)
    rnd = np.random.default_rng(seed)
    edge = lambda a: 1+.10*sin(2*a+.7)+.07*sin(3*a+2)+.04*sin(7*a)
    rise = lambda f: height*(.86*(1-f**2.2)**.8 if f < 1 else 0)
    n, loops = 72, []
    for f, z in [(.5, 0), (.90, 0), (.97, .0012)]+[(f, max(rise(f), .0022)) for f in (.985, .93, .85, .74, .60, .45, .30, .15, .03)]:
        loops.append([(r*f*edge(a)*cos(a), r*f*edge(a)*sin(a)*.86,
                       z*(1+(.10*sin(9*a+20*f)+.08*sin(5*a-14*f) if z > .0022 else 0))) for a in (2*pi*k/n for k in range(n))])
    parts = [K.loft('lump', loops, lump)]
    for i in range(strands):
        a, c, w = rnd.uniform(0, 2*pi), rnd.uniform(.05, .5)*r, rnd.uniform(.35, .75)*r
        phase, turn, span = rnd.uniform(0, 2*pi), rnd.choice([-1, 1]), rnd.uniform(2.2, 4.6)
        path = []
        for k in range(15):
            b = phase+turn*span*k/14
            x, y = c*cos(a)+w*cos(b)*(1+.12*sin(3*b)), (c*sin(a)+w*sin(b))*.86
            f, q = np.hypot(x, y/.86)/(r*edge(np.arctan2(y/.86, x))), .0011
            if f > .97:
                x, y, f = x*.97/f, y*.97/f, .97
            path.append((x, y, max(rise(f)+.0002+.0008*sin(b*2+i), .0014)))
        parts.append(K.sweep(f'strand_{i}', K.smooth(path, 3), K.circle(q, 8), pale))
    return parts


@K.model
def steamed_bun(size=(.054, .060, .043)):
    """Knife-cut mantou: flat below, a pillow with straight cut faces towards -y and +y."""
    dough = K.material('dough', rough=.62, image=_steamed(K.TEX/'dough.jpg'))
    a, b, h = size[0]/2, size[1]/2, size[2]
    n, loops = 88, []
    prof = [(.90, 0), (.945, .0012), (.975, .0040), (.992, .010), (1., .018), (.996, .026), (.965, .0332), (.90, .0380),
            (.80, .0410), (.62, .0424), (.36, .0429), (.12, .0430)]
    for f, z in prof:
        z *= h/.043
        q = 4.6 if f > .9 else 3.4
        loop = []
        for k in range(n):
            t = 2*pi*k/n
            c, s = cos(t), sin(t)
            u, v = abs(c)**(2/q)*(1 if c > 0 else -1), abs(s)**(2/q)*(1 if s > 0 else -1)
            dent = 1-.020*sin(3*t+1)*(z/h)-.012*sin(5*t)
            loop.append((a*f*u*dent, b*(f*.35+.65*min(1, f*1.02))*v*dent, z*(1-.05*(u*f)**2-.02*v*f*(z/h))))
        loops.append(loop)
    loops.insert(0, [(x*.5, y*.5, 0) for x, y, _ in loops[0]])
    bun = K.loft('bun', loops, dough)
    return [K.box_uv(bun, .09)]


@K.model
def coupe_plate(r=.074, height=.024, flat=.030, slope=22.):
    """Small white dish without a separate rim: a flat middle, then one curve that ends in a straight side rising `slope` degrees."""
    glaze, t = K.material('plate_white', (.94, .95, .945), .13), .0036
    tan = sin(radians(slope))/cos(radians(slope))
    x1 = r-(height-.0056)/tan+.004                       # where the straight side would meet the floor of the dish
    side = lambda x: height-(r-x)*tan
    top = [(0, .0050), (flat-.008, .0050), (x1-.012, .0052), (x1+.004, .5*(.0052+side(x1+.004))+.0006),
           (x1+.014, side(x1+.014)+.0002), (r-.012, side(r-.012)), (r-.0022, side(r-.0022)), (r-.0008, height-.0002)]
    low = [(r, height-.0014), (r-.0004, height-.0028), (r-.0030, side(r-.0030)-t-.0002), (x1+.018, side(x1+.018)-t-.0003),
           (x1+.007, side(x1+.007)-t+.0004), (flat+.0030, .0022), (flat+.0015, .0004), (flat, 0), (flat-.0022, 0),
           (flat-.0040, .0012), (0, .0014)]
    dish = K.revolve('dish', K.smooth(top, 3)[:-1]+K.smooth(low, 3), glaze, 96)
    return [dish]


@K.model
def tofu(size=(.044, .046, .030)):
    """Block of soft white tofu."""
    x, y, z = size
    return [K.box('tofu', (-x/2, -y/2, 0), (x/2, y/2, z), K.material('tofu', (.955, .95, .90), .38), .0035, 4)]


@K.model
def melon_slice(r=.074, thick=.030, half=31.):
    """Slice of watermelon standing on its rind, its tip up, 1 to 2 cm of the rind cut flat. Faces +-y."""
    tones = K.material('melon', (.86, .17, .15), .32), K.material('melon_white', (.86, .90, .74), .45), K.material('melon_rind', (.20, .42, .16), .4)
    arc = lambda q: [(q*sin(a), max(-q*cos(a), low+(q-r)*.6)-low) for a in [radians(-half+2*half*k/40) for k in range(41)]]
    low = -r*cos(radians(half*.45))
    parts = [K.extrude('melon', arc(r-.0100)+[(.003, -.004-low), (-.003, -.004-low)], -thick/2, thick/2, tones[0], .0010, 2, axes='xzy')]
    for name, q0, q1, tone in (('melon_white', r-.0099, r-.0030, tones[1]), ('melon_rind', r-.0029, r, tones[2])):
        parts.append(K.extrude(name, arc(q1)+arc(q0)[::-1], -thick/2, thick/2, tone, .0004, 1, axes='xzy'))
    return parts


@K.model
def food_jar(r=.024, height=.098, rgb=(.70, .45, .20), lid=(.90, .90, .88)):
    """Small jar with a paper label and a screw lid."""
    key = '%02x%02x%02x' % tuple(int(c*255) for c in rgb)
    body, cap = K.material(f'jar_{key}', rgb, .15), K.material('jar_lid_%02x%02x%02x' % tuple(int(c*255) for c in lid), lid, .4)
    paper = K.material('jar_label', (.86, .88, .82), .5)
    z = height-.018
    jar = K.revolve('jar',
                    [(0, .002), (r*.8, .002), (r*.9, 0), (r, .003), (r, .018), (r, z-.026), (r, z-.012), (r*.84, z-.002), (r*.84, z+.004), (0, z+.004)],
                    body, 40)
    K.paint(jar, paper, lambda c, n: .018 < c.z < z-.026 and abs(n.z) < .2)
    return [K.join(jar, K.revolve('lid', [(0, z), (r*.90, z), (r*.94, z+.001), (r*.94, height-.0015), (r*.88, height), (0, height)], cap, 40))]


@K.model
def small_cola(height=.165, r=.0290, neck=.0167):
    """Small full bottle of cola: a red cap, the wide ring of the neck below it, a red label around the middle. `neck`: radius of that ring."""
    dark, red = K.material('cola_dark', (.045, .025, .020), .07), K.material('cola_cap', (.80, .13, .09), .38)
    print_ = K.material('cola_label', rough=.38, image=_cola_label(K.TEX/'cola_label.png'))
    white, h = K.material('cola_ring', (.80, .82, .82), .3), height
    k = min(1, (h-.099)/.066)                            # a shorter bottle has a shorter belly under its label
    side = [(0, .004), (r*.45, .004), (r*.62, .0004), (r*.84, 0), (r*.95, .003), (r*.985, .012*k), (r*.97, .030*k),
            (r*.93, .048*k), (r*.965, h-.099), (r*.97, h-.096), (r*.97, h-.058), (r*.96, h-.055), (r*.86, h-.046),
            (r*.66, h-.036), (r*.50, h-.028), (.0131, h-.0235), (.0131, h-.0205)]
    body = K.revolve('cola', side[:5]+K.smooth(side[5:9], 3)[:-1]+side[8:11]+K.smooth(side[10:], 3)[1:]+[(.0131, h-.0168), (0, h-.0168)], dark, 72)
    K.paint(body, print_, lambda c, n: h-.0965 < c.z < h-.0575 and abs(n.z) < .2)
    uv = (body.data.uv_layers.get('UVMap') or body.data.uv_layers.new(name='UVMap')).data
    for f in body.data.polygons:
        if f.material_index:
            for li in f.loop_indices:
                c = body.data.vertices[body.data.loops[li].vertex_index].co
                uv[li].uv = uv[li].uv[0], min(max((c.z-h+.096)/.038, 0), 1)
    ring = K.revolve('neck_ring', [(0, h-.0205), (neck-.0009, h-.0205), (neck, h-.0198), (neck, h-.0176), (neck-.0009, h-.0169), (0, h-.0169)], white, 72)
    n, q = 120, neck-.0020
    cap = K.extrude('cola_cap', [((q+.0003*(k % 2))*cos(2*pi*k/n), (q+.0003*(k % 2))*sin(2*pi*k/n)) for k in range(n)], h-.0166, h, red, .0009, 2)
    return [K.join(K.join(body, ring), cap)]


# ---- furniture and rooms

@K.model
def flower_table(r=.488, drop=.17):
    """Round table under a teal cloth with white flowers that hangs over its edge in folds."""
    size = 2*(r+drop+.03)
    cloth = K.material('flower_cloth', rough=.85, image=_flower_cloth(K.TEX/'flower_cloth.jpg', size))
    n, loops, flat = 288, [], []

    def ring(z, out, run):
        d = max(-z, 0)/drop
        row, uv = [], []
        for k in range(n):
            a = 2*pi*k/n
            w = r+out+d*(.016+.013*sin(21*a)+.006*sin(8*a+1)+.004*sin(34*a+2))
            row.append((w*cos(a), w*sin(a), z))
            uv.append((run*cos(a), run*sin(a)))
        loops.append(row)
        flat.extend(uv)
    steps = [-.006-(drop-.006)*k/8 for k in range(9)]
    for f in (.02, .35, .7, .93):                        # under side of the cloth, closed over the table
        ring(-.0018, r*f-r, r*f)
    for z in [-.0026]+steps:
        ring(z, .0015 if z > -.003 else .0024, r-z)
    for z in steps[::-1]:
        ring(z, .0042, r-z)
    ring(-.0016, .0032, r+.002)
    ring(0, .0002, r)
    for f in (.93, .7, .35, .02):
        ring(0, r*f-r, r*f)
    ob = K.loft('cloth', loops, cloth)
    uv = ob.data.uv_layers.new(name='UVMap').data
    for loop in ob.data.loops:
        x, y = flat[loop.vertex_index]
        uv[loop.index].uv = x/size+.5, y/size+.5
    white = K.material('table_white', (.90, .92, .92), .32)
    top = K.extrude('table_top', K.circle(r-.001, 96), -.025, -.0020, white, .0015, 2)
    foot = K.revolve('table_foot', [(0, GROUND), (.25, GROUND), (.25, GROUND+.006), (.20, GROUND+.014), (.036, GROUND+.024),
                                    (.032, GROUND+.032), (.032, -.040), (.13, -.0302), (.13, -.0252),
                                    (0, -.0252)], white, 64)
    return [ob, top, foot]


@K.model
def oven_lead():
    """Black mains lead with its plug, lying on z = 0 along x."""
    black, pin = K.material('lead_black', (.05, .05, .055), .5), K.material('plug_pin', (.75, .76, .77), .25, .9)
    r = .0031
    run = K.smooth([(-.108, 0, .0085), (-.092, .001, .006), (-.075, .004, r), (-.050, .020, r), (-.015, .024, r),
                    (.030, .004, r), (.080, -.012, r), (.130, .002, r), (.175, .020, r)], 8)
    plug = K.loft('plug', [[(x, y*w, .0085+z*h) for y, z in K.rounded_rect((-1, -1), (1, 1), .35, 4)] for x, w, h in ((-.145, .0105, .0080),
            (-.1445, .0115, .0085), (-.130, .0115, .0085), (-.118, .0070, .0060), (-.106, .0045, .0045))], black)
    return [K.sweep('lead', run, K.circle(r, 12), black),
            plug]+[K.box(f'pin_{i}', (-.160, y-.0030, .0077), (-.1455, y+.0030, .0093), pin, .0005, 1) for i, y in enumerate((-.0058, .0058))]


@K.model
def white_stool(x0=-.17, x1=.245, y0=-.097, y1=.255, height=.425):
    """Low white side table on splayed legs. Its top is at z = 0."""
    white, g = K.material('stool_white', (.89, .90, .89), .35), -height
    parts = [K.extrude('stool_top', K.rounded_rect((x0, y0), (x1, y1), .012, 5), -.018, 0, white, .003, 3)]
    for i, (x, y, sx, sy) in enumerate(((x0+.035, y0+.035, -1, -1), (x1-.035, y0+.035, 1, -1), (x0+.035, y1-.035, -1, 1), (x1-.035, y1-.035, 1, 1))):
        loop = lambda z, k: [(x+sx*.030*k+a, y+sy*.022*k+b, z) for a, b in K.rounded_rect((-.013, -.013), (.013, .013), .003, 3)]
        parts.append(K.loft(f'stool_leg_{i}', [loop(g, 1), loop(-.0181, 0)], white))
    for i, y in enumerate((y0+.035, y1-.035)):
        parts.append(K.box(f'stool_rail_{i}', (x0+.052, y-.009, -.062), (x1-.052, y+.009, -.0181), white, .002, 2))
    return parts


@K.model
def mop(lean=22., length=1.0):
    """Flat mop with a teal head on the floor; its stick leans towards +y."""
    grey, teal = K.material('mop_stick', (.45, .47, .48), .35, .3), K.material('mop_teal', (.30, .62, .60), .8)
    head = K.box('mop_head', (-.15, -.055, 0), (.15, .055, .030), teal, .010, 3)
    a = radians(lean)
    stick = K.move(K.revolve('stick', [(0, .024), (.0115, .024), (.0115, length-.004), (.008, length), (0, length)], grey, 20), rot=(-lean, 0, 0))
    return [head, K.box('mop_joint', (-.025, -.022, .0301), (.025, .030, .055), grey, .006, 2), stick]


@K.model
def white_room(x0=-3.0, x1=2.7, depth=4.2, h=2.2, floor=None, ledge=.53, pier=None, hall=None):
    """A corner of an office: a long white wall along x at y = 0 with a grey pipe casing across it, old plank floor. The floor lies `floor` below z = 0;
    `pier`: x where a wall end with a small rhombus on it cuts the casing off; `hall`: x where the long wall ends, with a hall behind it to the left."""
    ground = GROUND if floor is None else -floor
    paint, grey = K.material('white_wall', (.88, .90, .90), .8), K.material('casing', (.66, .69, .70), .6)
    back = .2 if hall is None else 2.6
    slab = K.box_uv(K.box('floor', (x0-.2, -depth-.2, ground-.1), (x1+.2, back, ground),
                          K.material('planks', rough=.42, image=T.planks(K.TEX/'planks.jpg'))), 1.45)
    parts = [slab, K.box('wall_back', (x0 if hall is None else hall, 0, ground), (x1, .2, h), paint),
             K.box('wall_right', (x1, -depth, ground), (x1+.2, .2, h), paint),
             K.box('wall_front', (x0, -depth-.2, ground), (x1, -depth, h), paint), K.box('wall_left', (x0-.2, -depth, ground), (x0, back, h), paint),
             K.box('skirting', ((x0 if hall is None else hall)+.001, -.014, ground+.0002), (x1-.001, -.0003, ground+.07),
                   K.material('skirting_dark', (.13, .13, .14), .5), .003, 2)]
    if hall is not None:
        parts += [K.box('hall_back', (x0-.2, back, ground-.1), (x1+.2, back+.2, h), K.material('hall_wall', (.62, .64, .64), .8)),
                  K.box('hall_right', (hall+.9, .2, ground), (hall+1.1, back, h), paint)]
    if ledge:
        parts.append(K.box('casing', (x0+.001 if pier is None else pier+.0005, -.075, ledge), (x1-.001, -.0003, ledge+.22), grey, .006, 3))
    if pier is not None:
        parts += [K.box('pier', (pier-.42, -.26, ground+.0002), (pier, -.0003, h-.0002), paint),
                  K.extrude('rhombus', [(pier-.21, 1.05), (pier-.13, 1.17), (pier-.21, 1.29), (pier-.29, 1.17)], -.262, -.2597, grey, .0005, 1, axes='xzy')]
    for i, (y, z, r) in enumerate(((-.12, h-.20, .035), (-.22, h-.16, .022), (-.55, h-.14, .028))):
        parts.append(K.move(K.revolve(f'pipe_{i}', [(0, x0+.001), (r, x0+.001), (r, x1-.001), (0, x1-.001)], paint, 20), (0, y, z), (0, 90, 0)))
    return parts+[ceiling(x0, x1, -depth, back-.2, h)]+lamps([(x, y) for x in (x0+1.1, (x0+x1)/2, x1-1.0) for y in (-1.1, -2.9)], h-.05)


@K.model
def whiteboard(width=1.37, height=.88, base=.82):
    """Black-framed whiteboard on two posts with feet. Stands on z = 0 and faces -y."""
    black, face = K.material('board_black', (.04, .04, .045), .35), K.material('board_white', (.90, .92, .93), .12)
    w, parts = width/2, []
    parts.append(K.box('board', (-w+.012, -.006, base+.012), (w-.012, .010, base+height-.012), face))
    frame = K.box('frame', (-w, -.011, base), (w, .012, base+height), black, .003, 2)
    K.cut(frame, K.box('open', (-w+.0125, -.05, base+.0125), (w-.0125, .05, base+height-.0125), black))
    parts.append(frame)
    for i, s in enumerate((-1, 1)):
        parts += [K.box(f'post_{i}', (s*(w+.0165)-.014, -.012, .04), (s*(w+.0165)+.014, .012, base+height), black, .003, 2),
                  K.box(f'foot_{i}', (s*(w+.0165)-.018, -.30, .0), (s*(w+.0165)+.018, .30, .0395), black, .006, 2)]
    parts.append(K.box('wiper', (w-.32, -.036, base+height-.24), (w-.20, -.0065, base+height-.195), black, .008, 3))
    return parts
