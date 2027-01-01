"""(DROID, TRI 52ca9b6a in houses, autumn 2023): air conditioner, coffee maker, candle holder and what stands around them."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from models import kit as K, textures as T



def _curtain(name, a, b, z0, z1, mat, wave=.018, step=.022, thick=.012):
    """Pleated cloth from a to b (x, y)."""
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b-a)
    u = (b-a)/L
    v = np.array([-u[1], u[0]])
    n = int(L/step)
    line = [a+u*L*k/n+v*wave*sin(k*2*pi/7.3)*(1+.3*sin(k*.37)) for k in range(n+1)]
    return K.extrude(name, [tuple(p+v*thick/2) for p in line]+[tuple(p-v*thick/2) for p in line[::-1]], z0, z1, mat)


# ---- the living room of N130 and N131 (17 and 18 October 2023)
BUTTONS = dict(red=-.1290, clean=-.1045, white=-.0790, mode=-.0525, up=.0535, down=.0780, timer=.1030, saver=.1290)          # along the panel from its middle (m), left to right seen from the front
CAP, CAP_UP, CAP_IN = .0066, .0042, .0016                # radius of a button, how far it stands out, how far it goes in


def _panel_print(path, half=(.153, .0238), s=5000):
    """The grey field round the buttons: white line round it, words under each button, small lamps, a dark window with a blue 17."""
    w, h = round(2*half[0]*s), round(2*half[1]*s)
    im = Image.new('RGB', (w, h), (172, 172, 170))
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default
    d.rounded_rectangle([2, 2, w-3, h-3], 10, outline=(240, 240, 238), width=7)
    x = lambda v: (half[0]+v)*s
    for (n, v), t in zip(BUTTONS.items(), ('POWER', 'AUTO\nCLEAN', 'FAN\nSPEED', 'MODE', 'TEMP', 'TIMER', 'TIMER\n1-24Hr', 'ENERGY\nSAVER')):
        d.multiline_text((x(v), h*.70), t, fill=(70, 72, 76), font=f(21), anchor='ma', align='center', spacing=1)
    for i, t in enumerate(('COOL', 'FAN', 'DRY', 'CLEAN')):
        d.ellipse([x(-.0335)-6, h*(.16+.2*i)-6, x(-.0335)+6, h*(.16+.2*i)+6], fill=(60, 110, 255) if i == 0 else (90, 92, 96))
        d.text((x(-.0315)-20, h*(.16+.2*i)), t, fill=(80, 82, 86), font=f(16), anchor='rm')
    im.save(path)
    return path


def _digits(path, w=360, h=240):
    im = Image.new('RGB', (w, h), (8, 9, 20))
    d = ImageDraw.Draw(im)
    blue = (70, 110, 255)
    d.line([(150, 50), (150, 190)], fill=blue, width=20)
    d.line([(210, 50), (290, 50), (290, 190)], fill=blue, width=20)
    im.save(path)
    return path


@K.model
def aircon(height=.8114, w=.470, depth=.26):
    """Portable air conditioner, its front to -y. Origin on the floor under the middle of the button panel, which slopes down to the front by 21.8 degrees; `height`: that of the panel's middle.
    Eight round push buttons, each a part of its own on a short spring: red, clean, white, mode, | display |, up, down, timer, saver, from left to right seen from the front."""
    shell, grey, dark = K.material('air_conditioner_ac_shell', (.80, .80, .79), .32), K.material('air_conditioner_ac_body', (.33, .35, .39), .45), K.material('air_conditioner_ac_vent', (.10, .105, .115), .5)
    slope = K.material('air_conditioner_ac_panel', rough=.45, image=_panel_print(K.TEX/'air_conditioner_ac_panel.png'))
    H, W, t = height, w/2, .400
    z = lambda y: H+t*y
    parts = [K.extrude('shell', [(-.0560, .035), (.078, .035), (.078, z(.046)-.004), (.070, z(.046)), (.046, z(.046)), (-.041, z(-.041)), (-.0530, z(-.046)-.004), (-.0560, z(-.046)-.016)], -W, W, shell, .009, 3, axes='yzx')]
    parts += [K.box('body', (-W+.012, .0785, .035), (W-.012, depth, H+.004), grey, .020, 3), K.box('plinth', (-W+.02, -.045, .0002), (W-.02, depth-.02, .0345), dark)]
    a = np.degrees(np.arctan(t))
    on = lambda ob, x=0., out=0.: K.move(ob, (x, -out*sin(np.radians(a)), H+out*cos(np.radians(a))), (a, 0, 0))
    sheet = K.box('panel', (-.153, -.0238, .0001), (.153, .0238, .0006), shell)
    K.paint(sheet, slope, lambda c, n: n.z > .9)
    K.fit_uv(sheet, (-.153, -.0238), (.153, .0238))
    on(sheet)
    joints, caps = {}, []
    ax = np.array([0., -sin(np.radians(a)), cos(np.radians(a))])
    white, red = K.material('air_conditioner_ac_cap', (.84, .84, .82), .35), K.material('air_conditioner_ac_red', (.86, .16, .04), .35)
    for n, x in BUTTONS.items():
        for ob in (parts[0], sheet):
            K.cut(ob, on(K.extrude('hole', K.circle(CAP+.0007, 24), -.0075, .01, shell), x))
        parts.append(on(K.revolve(f'{n}_ring', [(CAP+.0007, .0007), (CAP+.0022, .0007), (CAP+.0020, .0014), (CAP+.0007, .0014)], shell, 28), x))
        b = K.revolve(n, [(0, -.0010), (CAP, -.0010), (CAP, CAP_UP-.0012), (CAP-.0004, CAP_UP-.0005), (CAP-.0013, CAP_UP-.0001), (CAP*.5, CAP_UP), (0, CAP_UP)], red if n == 'red' else white, 28)
        K.move(b, (0, 0, 0), (a, 0, 0))
        b.location = (x, 0, H)
        caps.append(b)
        joints[n] = dict(joint='slide', axis=ax.tolist(), limits=[-CAP_IN, 0.], q0=0., stiffness=300., rest=.004)
    parts.append(sheet)
    lit = K.box('display', (-.0205, -.0125, .0007), (.0205, .0125, .0014), dark)
    K.paint(lit, K.material('air_conditioner_ac_digits', rough=.2, image=_digits(K.TEX/'air_conditioner_ac_digits.png'), emit=0.), lambda c, n: n.z > .9)
    K.fit_uv(lit, (-.0205, -.0125), (.0205, .0125))
    parts.append(on(lit))
    # the outlet under the panel: a dark opening with slats, and the badge
    K.cut(parts[0], K.box('mouth', (-W+.032, -.08, H-.140), (W-.032, -.028, H-.044), dark, .003, 1))
    parts += [K.move(K.box(f'slat_{i}', (-W+.034, -.0130, -.0016), (W-.034, .0130, .0016), grey, .0008, 1), (0, -.0420, H-.066-.027*i), (28, 0, 0)) for i in range(3)]
    parts += [K.box(f'post_{i}', (x-.0015, -.0290, H-.1395), (x+.0015, -.0282, H-.0445), grey) for i, x in enumerate((-.10, 0, .10))]
    parts.append(K.box('groove', (-W+.02, -.0566, .30), (W-.02, -.05605, .304), grey))
    parts.append(K.move(K.revolve('badge', [(0, 0), (.055, 0), (.055, .0006), (0, .0006)], K.material('air_conditioner_badge', (.05, .10, .26), .4), 40), (-W+.10, -.0561, H-.27), (90, 0, 0)))
    return parts+caps, joints


@K.model
def hose(line=((0, 0, 0), (.06, .014, 0), (.16, .015, -.02), (.34, -.12, -.05), (.54, -.20, .03), (.74, -.25, .16)), r=.065):
    """Grey ribbed hose along a line."""
    grey = K.material('hose', (.30, .305, .32), .6)
    P = np.array(K.smooth(line, 14))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    k = np.arange(0, s[-1], .010)
    Q = np.stack([np.interp(k, s, P[:, i]) for i in range(3)], 1)
    T_ = np.gradient(Q, axis=0)
    T_ /= np.linalg.norm(T_, axis=1)[:, None]
    loops = []
    for i, (q, d) in enumerate(zip(Q, T_)):
        u = np.cross(d, [0, 1, 0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        rr = r-(.007 if i % 2 else 0)
        loops.append([tuple(q+rr*(u*cos(2*pi*j/24)+v*sin(2*pi*j/24))) for j in range(24)])
    return [K.loft('hose', loops, grey)]


def _blinds(path, n=700, count=34):
    y = (np.arange(n)*count/n) % 1
    rgb = np.where((y < .16)[:, None], [.62, .68, .72], [.90, .92, .92])*(1-.18*np.abs(y-.55))[:, None]
    return T._save(path, np.repeat(rgb[:, None], 64, 1))


def _marble(path):
    n = 900
    f, g = T._noise(n, n, (7, 9), 11), T._noise(n, n, (60, 60), 12)
    vein = np.exp(-np.abs(np.sin(9*f+2.2*g))*9)
    return T._save(path, np.clip(np.array([.60, .55, .47])*(.88+.2*g)[..., None]+vein[..., None]*np.array([.22, .22, .22]), 0, 1))


def _brick(path, n=1000):
    im = Image.new('RGB', (n, n), (196, 198, 200))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(4)
    for j in range(14):
        for i in range(-1, 5):
            x, y = i*n/4.5+(j % 2)*n/9, j*n/14
            c = int(r.integers(214, 232))
            d.rounded_rectangle([x+5, y+5, x+n/4.5-5, y+n/14-5], 7, fill=(c, c, c-1))
    im.filter(ImageFilter.GaussianBlur(1.2)).save(path)
    return path


@K.model
def air_living_room(ground=-.78, h=1.62, sofa=True, day=3.2):
    """The living room in a frame of its own: x to the windows, y to the fireplace. Windows with blinds at x = 1.70, white brick and a black hearth and a white cupboard with glass doors at y = 1.95,
    an olive sofa under the wide window. The far side of the room (behind the arm) is a guess: plain walls."""
    wall, white, carpet = K.material('air_conditioner_lr_wall', (.56, .54, .49), .85), K.material('air_conditioner_lr_white', (.78, .79, .79), .55), K.material('air_conditioner_lr_carpet', (.36, .33, .28), .95)
    pane, blind = K.material('air_conditioner_lr_day', (.95, .98, 1.), .5, emit=day), K.material('air_conditioner_lr_blind', rough=.6, image=_blinds(K.TEX/'air_conditioner_lr_blind.jpg'))
    brick, black, gold = K.material('air_conditioner_lr_brick', rough=.7, image=_brick(K.TEX/'air_conditioner_lr_brick.png')), K.material('air_conditioner_lr_hearth', (.020, .018, .016), .6), K.material('air_conditioner_lr_gold', (.62, .45, .16), .3, .8)
    cloth, glass, lamp = K.material('air_conditioner_lr_sofa', (.29, .27, .22), .95), K.material('air_conditioner_lr_glass', (.25, .29, .30), .1), K.material('air_conditioner_lr_lamp', (1., .97, .90), .5, emit=9.)
    g, X0, X1, Y0, Y1 = ground, -2.3, 1.70, -2.6, 1.95
    parts = [K.slab('floor', (X0-.1, Y0-.1, g-.05), (X1+.1, Y1+.1, g), carpet, 1., 0), K.box('ceiling', (X0-.1, Y0-.1, h+.0002), (X1+.1, Y1+.1, h+.05), wall),
             K.box('wall_back', (X0-.1, Y0-.1, g+.0002), (X0, Y1+.1, h), wall), K.box('wall_right', (X0, Y0-.1, g+.0002), (X1, Y0, h), wall), K.box('wall_far', (X0, Y1, g+.0002), (X1, Y1+.1, h), wall)]
    # window wall: pieces round two openings
    lo, hi = -.17, 1.42
    parts += [K.box('win_low', (X1, Y0-.1, g+.0002), (X1+.1, Y1+.1, lo), wall), K.box('win_high', (X1, Y0-.1, hi), (X1+.1, Y1+.1, h), wall)]
    parts += [K.box(f'win_post_{i}', (X1, a, lo+.0002), (X1+.1, b, hi-.0002), wall) for i, (a, b) in enumerate(((.90, Y1+.1), (-.05, .12), (Y0-.1, -2.30)))]
    parts += [K.box('pane_wide', (X1+.06, -2.2998, lo+.0002), (X1+.07, -.0502, hi-.0002), pane)]
    for i, (a, b) in enumerate(((.1202, .8998), (-.45, -.0502), (-2.2998, -1.95))):
        parts.append(K.fit_uv(K.box(f'blind_{i}', (X1+.030, a, lo+.0002), (X1+.040, b, hi-.0002), blind), (a, lo), (b, hi), (1, 2)))
    parts += [K.box(f'casing_{i}', (X1-.02, a, lo-.06), (X1-.0002, a+.09, hi+.09), white, .003, 1) for i, a in enumerate((.90, .03, -.135, -2.39))]+[K.box('sill', (X1-.06, -2.39, lo-.02), (X1-.0202, .99, lo+.01), white, .003, 1)]
    # fireplace wall
    b = K.box('brick', (-1.60, Y1-.16, g+.0002), (.02, Y1-.0002, h-.0002), brick); K.box_uv(b, .95); parts.append(b)
    parts += [K.box('hearth', (-1.22, Y1-.175, g+.05), (-.10, Y1-.1602, -.08), black)]
    parts += [K.sweep(f'screen_{i}', K.smooth([(x-.14, Y1-.185, g+.06), (x-.14, Y1-.185, -.30), (x-.08, Y1-.185, -.14), (x, Y1-.185, -.09), (x+.08, Y1-.185, -.14), (x+.14, Y1-.185, -.30), (x+.14, Y1-.185, g+.06)], 4), K.circle(.006, 8), gold, (0, 1, 0)) for i, x in enumerate((-.95, -.66, -.37))]
    parts += [K.box('picture', (-.95, Y1-.185, .74), (-.12, Y1-.1602, 1.34), gold, .004, 1), K.box('canvas', (-.88, Y1-.189, .81), (-.19, Y1-.1852, 1.27), K.material('air_conditioner_lr_canvas', (.34, .30, .20), .7))]
    parts += [K.box('cupboard', (.24, Y1-.30, g+.0002), (1.62, Y1-.0002, .42), white, .003, 1), K.box('cupboard_top', (.22, Y1-.33, .4202), (1.64, Y1-.0002, .455), white, .003, 1)]
    for i, x in enumerate((.30, .72, 1.18)):
        parts += [K.box(f'door_{i}', (x, Y1-.315, g+.08), (x+.40, Y1-.3002, .37), white, .003, 1), K.box(f'glass_{i}', (x+.055, Y1-.3165, -.32), (x+.345, Y1-.3152, .31), glass)]
    parts += [K.box('small_window', (.80, Y1-.02, .58), (1.42, Y1-.0002, 1.36), white, .003, 1), K.fit_uv(K.box('small_blind', (.88, Y1-.026, .64), (1.34, Y1-.0202, 1.30), blind), (.88, .64), (1.34, 1.30), (0, 2))]
    if sofa:
        parts += [K.box('sofa_base', (.52, -2.15, g+.03), (1.42, .10, -.42), cloth, .03, 3), K.box('sofa_arm', (.50, -.17, g+.05), (1.40, .108, -.075), cloth, .075, 4), K.box('sofa_arm_far', (.46, -2.22, g+.05), (1.40, -1.94, -.075), cloth, .075, 4)]
        parts += [K.box(f'sofa_seat_{i}', (.46, a, -.415), (1.12, a+.595, -.25), cloth, .04, 3) for i, a in enumerate((-.735, -1.335, -1.935))]
        parts += [K.move(K.box(f'sofa_back_{i}', (-.11, .005, 0), (.11, .590, .40), cloth, .07, 4), (1.20, a, -.245), (0, 12, 0)) for i, a in enumerate((-.735, -1.335, -1.935))]
        rust, navy = K.material('air_conditioner_lr_rust', (.55, .16, .07), .9), K.material('air_conditioner_lr_navy', (.035, .035, .07), .9)
        parts += [K.move(K.box('pillow', (-.05, -.16, -.15), (.05, .16, .15), rust, .04, 3), (1.00, -.95, -.10), (0, 25, 0)), K.move(K.box('roll', (-.075, -.24, 0), (.075, .24, .13), navy, .055, 3), (.80, -1.00, -.247))]
    parts += [K.box(f'lamp_{i}', (x-.25, y-.25, h-.03), (x+.25, y+.25, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((-.6, .2), (-1.5, -1.3)))]
    return K.cut_up(parts)


@K.model
def lamp_table(top=-.210, ground=-.78):
    """Brown side table with a curved marble top, z = 0 at the arm's height, x and y in the room's frame about the table's middle. On it a tall lamp with a white drum shade, a green clip lamp, telephones."""
    marble, wood = K.material('air_conditioner_marble', rough=.25, image=_marble(K.TEX/'air_conditioner_marble.jpg')), K.material('air_conditioner_dark_wood', (.17, .065, .035), .4)
    steel, shade, green, white, black = K.material('air_conditioner_lamp_steel', (.60, .59, .57), .35, .7), K.material('air_conditioner_shade', (.86, .83, .75), .9, emit=.15), K.material('air_conditioner_lamp_green', (.36, .47, .26), .35), K.material('air_conditioner_lamp_white', (.82, .82, .84), .35), K.material('air_conditioner_phone', (.025, .025, .03), .4)
    n, line = 96, []
    for k in range(n):
        q = 2*pi*k/n
        rr = 1+.035*cos(8*q)
        line.append((.375*rr*cos(q), .365*rr*sin(q)))
    t = K.extrude('marble', line, top-.022, top, marble, .003, 2); K.box_uv(t, .8)
    parts = [t, K.extrude('apron', [(.90*x, .90*y) for x, y in line], top-.13, top-.0222, wood, .003, 1)]
    parts += [K.sweep(f'leg_{i}', K.smooth([(sx*.22, sy*.22, top-.1302), (sx*.27, sy*.27, top-.25), (sx*.20, sy*.20, ground+.16), (sx*.215, sy*.215, ground+.012)], 5), K.circle(.022, 12), wood, (1, .2, 0)) for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    lx, ly = .165, -.015
    parts += [K.box('lamp_foot', (lx-.07, ly-.07, top+.0002), (lx+.07, ly+.07, top+.012), steel, .003, 1), K.move(K.revolve('lamp_post', [(0, top+.0122), (.0065, top+.0122), (.0065, .42), (0, .42)], steel, 16), (lx, ly, 0)),
              K.move(K.revolve('lamp_shade', [(.128, .17), (.131, .17), (.122, .405), (.119, .405)], shade, 56), (lx, ly, 0))]
    gx, gy = .235, -.165
    parts += [K.move(K.revolve('green_foot', [(0, top+.0002), (.055, top+.0002), (.058, top+.012), (.030, top+.09), (.017, top+.14), (.017, top+.19), (0, top+.19)], green, 40), (gx, gy, 0)),
              K.sweep('green_neck', K.smooth([(gx, gy, top+.1902), (gx, gy, top+.235), (gx-.01, gy+.03, top+.262), (gx-.02, gy+.055, top+.235)], 6), K.circle(.006, 10), steel, (1, 0, 0)),
              K.move(K.revolve('green_shade', [(.018, 0), (.021, 0), (.052, -.125), (.049, -.125)], white, 40), (gx-.022, gy+.060, top+.230), (-22, -8, 0))]
    parts += [K.move(K.box(f'phone_{i}', (-.075, -.024, 0), (.075, .024, .024), black, .006, 2), (x, y, top+.0002), (0, 0, w)) for i, (x, y, w) in enumerate(((-.175, .10, 20), (-.10, .165, -35), (-.215, .035, 70)))]
    return parts


@K.model
def armchair(ground=-.78, pillow=True):
    """Beige rocking armchair with wooden runners, origin at the arm's height over the middle of its seat, facing -y."""
    cloth, wood = K.material('air_conditioner_chair_cloth', (.50, .44, .35), .95), K.material('air_conditioner_chair_wood', (.42, .19, .07), .4)
    g = ground
    parts = [K.box('seat', (-.27, -.30, -.47), (.27, .24, -.33), cloth, .05, 4),
             K.move(K.box('back', (-.27, -.07, 0), (.27, .07, .62), cloth, .06, 4), (0, .28, -.40), (-14, 0, 0)),
             K.box('base', (-.25, -.25, g+.12), (.25, .22, -.4702), wood, .01, 2),
             K.box('foot', (-.27, -.30, g+.0002), (.27, .30, g+.05), wood, .01, 2)]
    parts += [K.box(f'pillar_{i}', (-.05, y-.03, g+.0502), (.05, y+.03, g+.1198), wood) for i, y in enumerate((-.15, .15))]
    for s in (-1, 1):
        parts += [K.box(f'pad_{s}', (min(s*.275, s*.36), -.26, -.21), (max(s*.275, s*.36), .16, -.14), cloth, .025, 3),
                  K.box(f'rail_{s}', (min(s*.29, s*.345), -.22, -.55), (max(s*.29, s*.345), .14, -.2102), wood, .006, 2)]
    if pillow:
        yellow, navy = K.material('air_conditioner_yellow', (.72, .50, .015), .9), K.material('air_conditioner_navy', (.03, .035, .08), .9)
        parts += [K.move(K.box('yellow', (-.19, -.17, 0), (.19, .17, .10), yellow, .045, 4), (.02, -.17, -.3295), (0, 0, 15)),
                  K.move(K.box('navy', (-.14, -.05, -.12), (.14, .05, .12), navy, .045, 3), (.12, .115, -.185), (-20, 0, 0))]
    return parts


# ---- the dark stone counter of N135 and N136 (4 December 2023)
KNOBS, PUSH, ROW = dict(left_knob=-.0425, right_knob=.0425), dict(left_button=-.0115, right_button=.0120), .2625       # along the panel from its middle (m), and their height over the counter


@K.model
def steel_coffee_maker(turned=0., row=ROW, works=True, button_rgb=None):
    """Steel and black filter coffee machine, its front to -y, x to the right as seen from the front. Origin on the counter under the middle of its upright control panel: a black knob, two round buttons and
    another black knob in one row, an oval display above them. Each knob has a grip bar that points down at 0 and turns about the panel's normal, + counterclockwise; `turned`: degrees it is drawn turned by; `row`: height of that row;
    `works=False`: knobs and buttons are fixed, for scenes with many loose things, where nobody touches them."""
    steel, black, dark = K.material('air_conditioner_cm_steel', (.62, .61, .58), .32, .55), K.material('air_conditioner_cm_black', (.020, .020, .022), .38), K.material('air_conditioner_cm_dark', (.060, .062, .066), .45)
    cap_m, glass, print_, tick = K.material('air_conditioner_cm_cap', (.70, .70, .69), .35, .3), K.material('air_conditioner_cm_lcd', (.10, .115, .10), .15), K.material('air_conditioner_cm_ring', (.40, .40, .40), .35, .4), K.material('air_conditioner_cm_tick', (.92, .92, .92), .5)
    arc = [(.055-.055*cos(a), .345+.042*sin(a)) for a in np.linspace(0, pi/2, 9)]
    head = K.extrude('head', [(0, .243)]+arc[:4]+[(.110, arc[3][1]), (.110, .243)], -.0765, .0765, steel, axes='yzx')
    lid = K.extrude('lid', [(arc[3][0]+.0004, arc[3][1]+.0012)]+[(y+.0004, z+.0012) for y, z in arc[4:]]+[(.225, .3905), (.225, arc[3][1]+.0012)], -.0765, .0765, dark, axes='yzx')
    K.paint(lid, steel, lambda c, n: c.y < .050)
    parts = [lid, K.box('latch', (-.012, -.0025, .3560), (.012, .0060, .3620), black, .001, 1),
             K.box('back', (-.0765, .1102, .0302), (.0765, .225, arc[3][1]+.0008), black), K.box('recess_top', (-.0765, .020, .2330), (.0765, .1100, .2428), black)]
    side = [(.018, .0302), (.012, .10), (.010, .24), (.013, .330), (.026, .366), (.050, .386), (.075, .3925), (.228, .3955), (.228, .0302)]
    outer = [(.034, .034), (.028, .10), (.026, .24), (.029, .322), (.040, .350), (.060, .368), (.082, .374), (.224, .377), (.224, .034)]
    for s in (-1, 1):
        a, b = sorted((s*.0767, s*.0900)); parts.append(K.extrude(f'side_{s+1}', K.smooth(side[:7], 4)+side[7:], a, b, black, .002, 2, axes='yzx'))
        a, b = sorted((s*.0901, s*.0945)); parts.append(K.extrude(f'cheek_{s+1}', K.smooth(outer[:7], 4)+outer[7:], a, b, steel, .0015, 1, axes='yzx'))
    parts += [K.extrude('base', [(-.092, .228), (-.092, .030), (-.080, .004), (-.050, -.012), (0, -.017), (.050, -.012), (.080, .004), (.092, .030), (.092, .228)], .0002, .0300, black, .004, 2),
              K.move(K.revolve('hotplate', [(0, .0301), (.060, .0301), (.060, .0330), (.056, .0345), (0, .0345)], dark, 48), (0, .046, 0))]
    out = lambda ob, x, z: K.move(ob, (x, 0, z), (90, 0, 0))                                   # its own z points out of the panel, its y up
    for n, x in KNOBS.items():
        parts.append(out(K.revolve(f'{n}_ring', [(0, .0001), (.0098, .0001), (.0098, .0012), (.0092, .0018), (0, .0018)], cap_m, 32), x, row))
    joints, moving = {}, []
    for n, x in KNOBS.items():
        k = K.join(K.revolve(n, [(0, .0024), (.0084, .0024), (.0084, .0040), (.0078, .0050), (0, .0050)], black, 28), K.box('bar', (-.0038, -.0098, .0043), (.0038, .0084, .0180), black, .0010, 2))
        K.paint(k, tick, lambda c, n_: c.z > .0179 and c.y < -.0045)
        K.move(k, rot=(0, 0, turned)); K.move(k, rot=(90, 0, 0))
        k.name, k.location = n, (x, 0, row)
        moving.append(k)
        joints[n] = dict(joint='hinge', axis=[0., -1., 0.], limits=[-1.5, 1.5], q0=0.)
    button = cap_m if button_rgb is None else K.material('air_conditioner_button', button_rgb, .45)
    for n, x in PUSH.items():
        K.cut(head, out(K.revolve('hole', [(0, -.0065), (.0082, -.0065), (.0082, .01), (0, .01)], steel, 28), x, row))
        b = K.revolve(n, [(0, -.0010), (.0075, -.0010), (.0075, .0026), (.0069, .0034), (.0050, .0040), (0, .0042)], button, 28)
        K.move(b, rot=(90, 0, 0)); b.location = (x, 0, row)
        moving.append(b)
        joints[n] = dict(joint='slide', axis=[0., -1., 0.], limits=[-.0028, 0.], q0=0., stiffness=300., rest=.004)
    parts.append(head)
    ell = lambda a, b, n=48: [(a*cos(2*pi*i/n), b*sin(2*pi*i/n)) for i in range(n)]
    parts += [out(K.extrude('oval', ell(.0345, .0215), .0001, .0022, print_, .0006, 1), 0, .2985), out(K.extrude('oval_in', ell(.0325, .0195), .0023, .0030, steel), 0, .2985), out(K.box('lcd', (-.0165, -.0095, .0031), (.0165, .0095, .0038), glass, .0003, 1), 0, .2985)]
    return (parts+moving, joints) if works else parts+moving


def _stone(path, n=1024):
    f, g, h = T._noise(n, n, (5, 11), 21), T._noise(n, n, (24, 60), 22), T._noise(n, n, (160, 160), 23)
    base = np.array([.075, .095, .078])*(.55+.9*np.clip(.5+.5*f+.35*g, 0, 1.4))[..., None]
    rust = np.clip(g*1.4-.6, 0, 1)[..., None]*np.array([.10, .055, .035])
    return T._save(path, np.clip(base+rust+.030*np.clip(h, -1, 1)[..., None], 0, 1))


def _slate(path, n=1000, rows=9, cols=5):
    im = Image.new('RGB', (n, n), (46, 44, 40))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(9)
    tone = [(92, 88, 78), (112, 104, 86), (78, 82, 76), (120, 92, 70), (88, 74, 62), (104, 106, 98)]
    for j in range(rows):
        for i in range(-1, cols+1):
            x, y = (i+.5*(j % 2))*n/cols, j*n/rows
            c = np.array(tone[int(r.integers(len(tone)))])+r.integers(-8, 8)
            d.rectangle([x+2, y+2, x+n/cols-2, y+n/rows-2], fill=tuple(int(v) for v in c))
    im.filter(ImageFilter.GaussianBlur(1.5)).save(path)
    return path


@K.model
def stone_counter(ground=-.87, h=1.55, day=3.):
    """The kitchen of N135 and N136 with x and y as the arm has them, z = 0 the counter's top: dark green stone, slate tiles, a white window at the back, a black curtain, a brown wall on the right with a knife block
    and a round spice rack before it. The room behind the arm is a guess."""
    stone = K.material('air_conditioner_stone', rough=.16, image=_stone(K.TEX/'air_conditioner_stone.jpg'))
    slate = K.material('air_conditioner_slate', rough=.6, image=_slate(K.TEX/'air_conditioner_slate.png'))
    white = K.material('air_conditioner_k_white', (.80, .81, .80), .5)
    wood, floor = K.material('air_conditioner_cherry', (.30, .095, .035), .4), K.material('air_conditioner_k_floor', (.42, .22, .085), .4)
    wall = K.material('air_conditioner_k_wall', (.23, .125, .06), .7)
    cloth = K.material('air_conditioner_k_curtain', (.016, .016, .018), .95)
    grey = K.material('air_conditioner_k_grey', (.30, .32, .27), .85)
    pane = K.material('air_conditioner_k_day', (.93, .97, 1.), .5, emit=day)
    steel = K.material('air_conditioner_k_steel', (.62, .62, .64), .2, .8)
    black, pale = K.material('air_conditioner_k_black', (.025, .025, .027), .4), K.material('air_conditioner_k_pale', (.74, .58, .33), .5)
    g, X0, X1, Y0, Y1 = ground, -1.7, .955, -.735, 1.35
    parts = [K.slab('counter', (.300, Y0+.0002, -.036), (X1-.0002, Y1-.0002, 0), stone, .75),
             K.slab('floor', (X0-.1, -2.1, g-.05), (X1+.1, Y1+.1, g), floor, 1., 0),
             K.box('ceiling', (X0-.1, -2.1, h+.0002), (X1+.1, Y1+.1, h+.05), white)]
    parts += [K.box('carcass', (.345, Y0+.0002, g+.0002), (X1-.0002, Y1-.0002, -.0362), wood)]
    for i in range(4):
        y = Y0+.03+.51*i
        parts += [K.box(f'front_{i}', (.325, y, g+.10), (.3448, y+.49, -.235), wood, .004, 1), K.box(f'drawer_{i}',
                        (.325, y, -.215), (.3448, y+.49, -.050), wood, .004,
                        1), K.move(K.revolve(f'pull_{i}', [(0, .0001), (.006, .0001), (.006, .012), (.014, .018), (.012, .026), (0, .028)], black, 16),
                        (.3249, y+.245, -.130), (0, -90, 0))]
    parts += [K.box('wall_right', (.02, Y0-.1, g+.0002), (X1, Y0, h), wall),
              K.box('wall_side', (.02, -2.1, g+.0002), (.10, Y0-.1002, h), wall),
              K.box('wall_left', (X0, Y1, g+.0002), (X1, Y1+.1, h), grey),
              K.box('wall_back', (X0-.1, -2.1, g+.0002), (X0, Y1+.1, h), grey),
              K.box('wall_far', (X0, -2.2, g+.0002), (.10, -2.1002, h), grey)]
    lo, hi, a, b = .150, 1.30, -.700, .180
    parts += [K.box('win_low', (X1, Y0-.1, g+.0002), (X1+.1, Y1+.1, lo), grey),
              K.box('win_high', (X1, Y0-.1, hi), (X1+.1, Y1+.1, h), grey),
              K.box('win_r', (X1, Y0-.1, lo+.0002), (X1+.1, a, hi-.0002), white),
              K.box('win_l', (X1, b, lo+.0002), (X1+.1, Y1+.1, hi-.0002), grey),
              K.box('pane', (X1+.055, a+.0002, lo+.0002), (X1+.065, b-.0002, hi-.0002), pane),
              K.box('sash', (X1+.02, -.315, lo+.0002), (X1+.054, -.265, hi-.0002), white, .003, 1),
              K.box('sash_low', (X1+.02, a+.0002, lo+.0002), (X1+.054, -.3152, lo+.045), white, .003, 1),
              K.box('sash_low_2', (X1+.02, -.2648, lo+.0002), (X1+.054, b-.0002, lo+.045), white, .003, 1),
              K.box('sill', (X1-.045, a-.03, lo-.022), (X1+.0198, b+.03, lo), white, .003, 1)]
    for n_, y0, y1, z1 in (('slate_low', Y0+.0002, b+.0298, lo-.0224), ('slate_left', b+.03, Y1-.0002, .46)):
        parts.append(K.box_uv(K.box(n_, (X1-.014, y0, .0002), (X1-.0002, y1, z1), slate), .62))
    parts.append(_curtain('curtain', (.895, .150), (.895, .420), .004, 1.40, cloth, .016, .030, .010))
    parts.append(K.box('light', (-.75, -.25, h-.02), (-.15, .35, h-.0002), K.material('air_conditioner_k_lamp', (1., .97, .92), .5, emit=9.), .005, 1))          # not in the pictures: the real room gets its light from the sun behind the cameras
    # knife block and spice rack
    block = K.extrude('knife_block', [(-.075, 0), (.045, 0), (.075, .115), (-.035, .205)], -.045, .045, pale, .003, 2, axes='yzx')
    parts.append(K.move(block, (.560, -.645, .0002)))
    d = np.array([-.0, -.63, .77])
    d /= np.linalg.norm(d)
    for i in range(6):
        x, k = .530+.020*(i % 4), i//4
        p = np.array([x+.010*k, -.640+.045-.052*k-.030*(i % 2), .150+.030*k+.016*(i % 2)])
        parts.append(K.move(K.box(f'knife_{i}', (-.007, -.011, 0), (.007, .011, .095), black, .003, 2),
                            tuple(p+np.array([0, .02, .012])),
                            (-39.-0, 0, 0)) if False else K.move(K.box(f'knife_{i}', (-.007, -.010, 0), (.007, .010, .100), black, .003, 2),
                            (float(p[0]), float(-.640+.032-.050*k), float(.158+.040*k)), (39., 0, 0)))
    parts += [K.move(K.revolve('rack',
                               [(0, .0002), (.062, .0002), (.062, .012), (.018, .016), (.018, .300), (.045, .306), (.045, .312), (0, .312)],
                               steel, 40), (.800, -.620, 0))]
    for j in range(4):
        for i in range(6):
            t = pi*i/3+.2
            parts.append(K.move(K.revolve(f'jar_{j}_{i}', [(0, 0), (.0165, 0), (.0165, .046), (0, .046)], steel if i % 2 else pale, 14),
                                (.800+.040*cos(t), -.620+.040*sin(t), .0165+.068*j)))
    return K.cut_up(parts)


@K.model
def air_cup(rgb=(.66, .78, .035), r=.0375, foot=.0275, height=.106, wall=.0024):
    """Plastic cup, upside down: its mouth on the table, z = 0 there."""
    m = K.material('air_conditioner_cup_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .3)
    return [K.revolve('cup', [(0, height), (foot-.003, height), (foot, height-.003), (r-.0008, .004), (r, 0), (r-wall, 0), (foot-wall-.0006, height-.006), (foot-wall-.004, height-wall-.001), (0, height-wall-.001)], m, 40)]


@K.model
def two_bowls(r=.064, foot=.040, height=.076):
    """A red bowl in an orange one."""
    red, orange = K.material('air_conditioner_bowl_red', (.74, .035, .14), .3), K.material('air_conditioner_bowl_orange', (.90, .36, .02), .3)
    b = K.revolve('bowls', [(0, .0002), (foot-.002, .0002), (foot, .003), (r-.004, height*.72), (r, height), (r-.006, height), (r-.010, height*.72), (foot-.004, .012), (foot-.010, .009), (0, .009)], orange, 48)
    K.paint(b, red, lambda c, n: c.z > height*.80 or n.z > .2 or (n.x*c.x+n.y*c.y) < -1e-5)
    return [b]


# ---- the corner of the living room in N131 (18 October 2023)
def _weave(path, n=512):
    """Braided water hyacinth, light brown strands in rows that lean to and fro."""
    y, x = np.mgrid[0:n, 0:n]/n
    row = np.floor(y*4)
    f = np.abs(np.sin(np.pi*(x*7+np.where(row % 2, 1, -1)*(y*4-row)*.9+row*.37)))
    edge = np.clip(np.abs((y*4 % 1)-.5)*2, 0, 1)
    v = (.35+.65*f**.6)*(1-.55*edge**5)
    return T._save(path, np.clip(v[..., None]*np.array([.66, .49, .29])*(1+.10*T._noise(n, n, (40, 9), 31)[..., None]), 0, 1))


@K.model
def pale_crate(length=.292, wide=.182, height=.118, t=.011):
    """Open box: a pale wooden frame above, wooden floor, sides of woven strands; long side along x. In it lie a flat pack of clear sleeves and a few small things, fixed."""
    wood = K.material('air_conditioner_crate_wood', (.60, .42, .20), .55)
    weave = K.material('air_conditioner_weave', rough=.8, image=_weave(K.TEX/'air_conditioner_weave.jpg'))
    sleeve = K.material('air_conditioner_sleeve', (.66, .69, .70), .18)
    blue, tan = K.material('air_conditioner_tool_blue', (.02, .36, .60), .4), K.material('air_conditioner_tan', (.52, .33, .14), .6)
    tape = K.material('air_conditioner_tape', (.74, .72, .30), .5)
    a, b, h = length/2, wide/2, height
    parts = [K.box('floor', (-a+t, -b+t, .0002), (a-t, b-t, .008), wood)]
    for nm, z0, z1, m, i in (('low', .0002, .058, weave, .0015), ('top', .0582, h, wood, 0.)):
        k = 0
        for lo, hi in (((-a+i, -b+i), (a-i, -b+t)), ((-a+i, b-t), (a-i, b-i)), ((-a+i, -b+t+.0002), (-a+t, b-t-.0002)),
                       ((a-t, -b+t+.0002), (a-i, b-t-.0002))):
            ob = K.box(f'{nm}_{k}', (*lo, z0), (*hi, z1), m, .0012 if nm == 'top' else 0., 1)
            K.box_uv(ob, .115)
            parts.append(ob)
            k += 1
    parts += [K.move(K.box('sleeves', (-.080, -.062, 0), (.080, .062, .020), sleeve, .004, 2), (.030, -.004, .0083), (0, 0, 3)),
              K.move(K.box('tool', (-.045, -.008, 0), (.045, .008, .014), blue, .005, 2), (-.094, .020, .0083), (0, 0, 78)),
              K.move(K.box('chip', (-.020, -.016, 0), (.020, .016, .018), tan, .004, 2), (-.108, -.055, .0083), (0, 0, 20)),
              K.move(K.box('eraser', (-.012, -.009, 0), (.012, .009, .012), tape, .003, 1), (.123, .062, .0083), (0, 0, 10))]
    return parts


# ---- the white dresser of N132 (23 October 2023)
@K.model
def candle_holder():
    """Black pewter candle holder, 95 mm high: a wide domed foot, a thin neck, a cup with a flared rim."""
    m = K.material('air_conditioner_pewter', (.050, .050, .052), .45, .5)
    return [K.revolve('holder', [(0, .0006), (.044, .0006), (.0455, 0), (.0485, .0012), (.0490, .0040), (.0455, .0085),
                                 (.030, .0140), (.0160, .0220), (.0115, .0300), (.0105, .0380), (.0078, .0460),
                                 (.0074, .0505), (.0100, .0560),
                                 (.0122, .0620), (.0130, .0740), (.0140, .0860), (.0205, .0925), (.0212, .0940),
                                 (.0205, .0950), (.0130, .0922), (.0112, .0880), (.0108, .0700), (0, .0690)], m, 56)]


@K.model
def dresser_room(ground=-.70, h=1.9, day=1.2):
    """White built-in dresser below a window with blinds, in a frame of its own: x to the wall, y along it to the left, z = 0 the low top. At y > .066 the top is .214 higher and carries a wooden box; at the back of the
    low part a mirror (drawn as a pale pane, it mirrors nothing), further right a green lamp. The room behind the arm is a guess."""
    white, wall = K.material('air_conditioner_d_white', (.70, .71, .67), .4), K.material('air_conditioner_d_wall', (.40, .38, .33), .85)
    carpet = K.material('air_conditioner_d_carpet', (.30, .26, .21), .95)
    pane = K.material('air_conditioner_d_day', (.95, .98, 1.), .5, emit=day)
    glass = K.material('air_conditioner_d_mirror', (.60, .63, .60), .08, .6)
    dark = K.material('air_conditioner_d_glass', (.10, .13, .11), .1)
    blind = K.material('air_conditioner_lr_blind', rough=.6, image=_blinds(K.TEX/'air_conditioner_lr_blind.jpg'))
    green = K.material('air_conditioner_d_green', (.44, .58, .33), .3)
    knob = K.material('air_conditioner_d_knob', (.72, .74, .74), .15)
    chrome = K.material('air_conditioner_d_chrome', (.72, .73, .74), .1, .95)
    shade = K.material('air_conditioner_d_shade', (.86, .87, .85), .6, emit=.15)
    wood = K.material('air_conditioner_d_chair', (.20, .055, .025), .4)
    lamp = K.material('air_conditioner_d_lamp', (1., .97, .92), .5, emit=9.)
    g, F, B, H, S = ground, .305, .806, .214, .066
    parts = [K.box('low_top', (F, -1.60, -.024), (B-.0002, S-.0002, 0), white, .004, 2),
             K.box('low_body', (F+.02, -1.60, g+.0002), (B-.0002, S-.0002, -.0242), white),
             K.box('high_top', (F-.02, S-.008, H-.030), (B+.10, 1.30, H), white, .004, 2),
             K.box('high_body', (F, S, g+.0002), (B+.10, 1.30, H-.0302), white)]
    for i in range(3):
        y = -1.58+.535*i
        for j, (z0, z1) in enumerate(((-.21, -.045), (-.44, -.225), (g+.05, -.455))):
            parts += [K.box(f'drawer_{i}_{j}', (F+.004, y, z0), (F+.0198, y+.52, z1), white, .003,
                            1), K.move(K.revolve(f'knob_{i}_{j}', [(0, .0001), (.006, .0001), (.006, .010), (.014, .018), (.012, .026), (0, .028)], knob, 14),
                            (F+.0039, y+.26, (z0+z1)/2), (0, -90, 0))]
    for i in range(2):
        y = S+.03+.60*i
        parts.append(K.box(f'door_{i}', (F-.016, y, g+.06), (F-.0002, y+.57, H-.06), white, .003, 1))
        parts += [K.box(f'light_{i}_{j}', (F-.0175, y+.06+.155*(j % 3), H-.40-.27*(j//3)),
                        (F-.0162, y+.195+.155*(j % 3), H-.16-.27*(j//3)), dark) for j in range(6)]
    # back of the low part: a frame, the mirror, a post, bare wall; the window over it
    parts += [K.box('back_low', (B, -1.60, .0002), (B+.10, S-.0002, .036), white),
              K.box('back_high', (B, -1.60, .210), (B+.10, S-.0002, .330), white),
              K.box('post_l', (B, .030, .0362), (B+.10, S-.0002, .2098), white),
              K.box('post_r', (B, -.420, .0362), (B+.10, -.290, .2098), white),
              K.box('mirror', (B+.012, -.2898, .0362), (B+.10, .0298, .2098), glass),
              K.box('niche', (B+.05, -1.60, .0362), (B+.10, -.4202, .2098), wall),
              K.box('sill', (B-.050, -1.70, .3302), (B+.12, 1.30, .352), white, .004, 1),
              K.box('high_back', (B+.06, S, H+.0002), (B+.10, 1.30, .330), white)]
    parts += [K.box('pane', (B+.105, -1.70, .3522), (B+.115, 1.00, 1.50), pane),
              K.box('lintel', (B+.06, -1.70, 1.5002), (B+.16, 1.30, h), wall),
              K.box('jamb', (B+.06, 1.0002, .3522), (B+.16, 1.30, 1.4998), white)]
    parts += [K.fit_uv(K.box('blind', (B+.070, -1.69, .3522), (B+.080, .995, 1.4998), blind), (-1.69, .3522), (.995, 1.4998), (1, 2))]
    parts += [K.box('casing', (B+.040, .345, .3522), (B+.0598, .425, 1.4998), white, .003, 1)]
    parts += [K.slab('floor', (-1.8, -2.8, g-.05), (B+.2, 1.7, g), carpet, 1., 0),
              K.box('ceiling', (-1.8, -2.8, h+.0002), (B+.2, 1.7, h+.05), white),
              K.box('wall_front', (B+.1202, -2.8, g+.0002), (B+.2, -1.7002, h), wall),
              K.box('wall_left', (-1.7998, 1.3002, g+.0002), (B+.2, 1.7, h), wall),
              K.box('wall_back', (-1.9, -2.8, g+.0002), (-1.8002, 1.7, h), wall),
              K.box('wall_right', (-1.8, -2.9, g+.0002), (B+.2, -2.8002, h), wall),
              K.box('partition', (.10, -2.10, g+.0002), (.70, -2.02, h-.0002), wall)]
    # lamp: a green glass cone, a chrome neck, a bent stalk and a white shade
    lx, ly = .578, -.433
    parts += [K.move(K.revolve('lamp',
                               [(0, .0002), (.076, .0002), (.080, .006), (.078, .022), (.058, .080), (.038, .150), (.027, .205), (0, .205)],
                               green, 48), (lx, ly, 0)), K.move(K.revolve('lamp_neck',
                               [(0, .2052), (.027, .2052), (.027, .262), (.006, .264), (0, .264)], chrome, 32), (lx, ly,
                               0)),
              K.sweep('lamp_stalk', K.smooth([(lx, ly, .2642), (lx-.004, ly, .33), (lx+.012, ly+.006, .39), (lx+.030, ly+.012, .425)],
                                             6), K.circle(.006, 10), chrome, (0, 1, 0)), K.move(K.revolve('lamp_shade',
                                             [(0, 0), (.026, 0), (.029, .003), (.058, .130), (.055, .130), (.026, .006), (0, .006)],
                                             shade, 40), (lx+.032, ly+.013, .4265), (0, 8, 0))]
    # a chair and the ceiling light
    parts += [K.box('chair_seat', (-.30, -1.45, -.30), (.10, -1.03, -.27), wood, .006, 2)]+[K.box(f'chair_leg_{i}',
                    (x-.018, y-.018, g+.0002), (x+.018, y+.018, -.3002 if y > -1.3 else .16), wood, .003,
                    1) for i, (x, y) in enumerate(((-.28, -1.05), (.08, -1.05), (-.28, -1.4702), (.08, -1.4702)))]
    parts += [K.box('chair_back', (-.26, -1.482, .0), (.06, -1.458, .16), wood, .004, 1),
              K.box('light', (-.7, -.6, h-.02), (-.2, -.1, h-.0002), lamp, .005, 1)]
    return K.cut_up(parts)
