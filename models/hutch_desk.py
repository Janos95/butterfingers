"""(glove-desk sims)."""
from math import cos, pi, sin
from pathlib import Path

import numpy as np

from models import kit as K, textures as T

TEX = Path(__file__).parent/'tex'
model = K.model


@model
def desk_with_hutch(knob=.0170, bay=.221, back=False):
    """White study desk with hutch (based on study_desk), where the TOP LEFT pedestal drawer slides out.
    Origin is on the desk top (z = 0, floor at z = -0.735), centered in x on the top-left drawer's knob, at y = 0 (closed drawer front face).
    The knob center sits at (0, -0.0148, -0.1388)."""
    from models.furniture import drawer_front, flared_knob, laminate
    white = laminate()
    black = K.material('hutch_slide_black', (.05, .05, .055), .4, .5)
    grain = K.material('hutch_desk_back', (.86, .87, .855), .45)
    # Shift coordinates from study_desk so desk top is at z=0 (-TOP) and top-left knob x is at 0 (-KX)
    TOP = .735
    L0, R0, D, PED0, EDGE = -.650, .290, .575, -.300, .005
    KX = (L0+.013+PED0-.002)/2                           # -0.4695
    L, R, PED = L0-KX, R0-KX, PED0-KX
    sh = lambda z: z-TOP

    board = K.box('desk_top', (L, EDGE, sh(TOP-.025)), (R, D, sh(TOP)), white)
    parts = [
        K.bevel(board, .0016, 3),
        K.box('ped_left', (L+.007, .0005, sh(.045)), (L+.025, D-.02, sh(TOP-.0252)), white, .001, 2),
        K.box('ped_right', (PED-.018, .0005, sh(.045)), (PED, D-.02, sh(TOP-.0252)), white, .001, 2),
        K.box('ped_back', (L+.0255, D-.036, sh(.045)), (PED-.0185, D-.02, sh(TOP-.0252)), white, .001, 2),
        K.box('ped_low', (L+.0255, .0005, sh(.045)), (PED-.0185, D-.0365, sh(.482)), white, .001, 2),
        K.box('plinth', (L+.015, .030, sh(0)), (PED-.008, D-.03, sh(.0448)), white, .002, 2),
        K.box('side', (.265-KX, .012, sh(0)), (.283-KX, D-.02, sh(TOP-.0252)), white, .001, 2),
        K.box('back', (PED+.0005, .500, sh(.32)), (.2645-KX, .515, sh(TOP-.0252)), white, .001, 2),
    ]
    # Bottom two small drawers (static)
    for i in range(2):
        z0, z1 = .0480+.2197*i, .2655+.2197*i
        d = drawer_front(f'small_front_{i}', L+.013, PED-.002, sh(z0), sh(z1), white, .045, .040, .012)
        parts.append(K.join(d, flared_knob(f'small_knob_{i}', (0, -.0148, sh((z0+z1)/2)), knob)))
    # Wide knee drawer (static)
    wd = drawer_front('wide_front', -.296-KX, .280-KX, sh(.595), sh(.7075), white, .048, .024, .010)
    parts.append(K.join(wd, flared_knob('wide_knob', (-KX, -.0148, sh(.653)), .0205)))

    # Hutch above desk top
    y0, z0, z1, m, t = .365, TOP+.0003, 1.830, 1.220, .016
    H = K.box('hutch', (L+.002, y0, sh(z0)), (R-.002, D, sh(z1)), white)
    x1, x4 = L+.002+t, R-.002-t
    x2, x3 = x1+bay, x1+bay+t
    for a, b, c, d_ in ((x1, x2, .70, .975), (x1, x2, .991, m-t/2), (x3, x4, .70, m-t/2), (x1, x2, m+t/2, z1-t),
                        (x3, -.0185-KX, m+t/2, 1.517), (x3, -.0185-KX, 1.533, z1-t),
                        (-.0005-KX, x4, m+t/2, 1.517), (-.0005-KX, x4, 1.533, z1-t)):
        K.cut(H, K.box('bay', (a, y0-.1, sh(c)), (b, D-.010 if back or d_ > m else D+.1, sh(d_)), white))
    parts += [K.bevel(H, .001, 2), K.box('brace', (x3+.0005, D-.028, sh(.765)), (x4-.0005, D-.0105, sh(.800)), grain, .002, 2)]
    dl, dr, dz, y = L+.003, x2+.007, m-.003, y0-.0185
    door = K.box('door', (dl, y, sh(dz)), (dr, y0-.0005, sh(z1-.001)), white)
    a, b, mid = dl+.038, dr-.038, 1.540
    n = 24
    wave = [(b+(a-b)*k/n, sh(mid+.012+.010*cos(2*pi*3*k/n))) for k in range(n+1)]
    arch = [((a+b)/2+(b-a)/2*cos(pi*k/n), sh(1.715+(b-a)/2*.98*sin(pi*k/n))) for k in range(n+1)]
    for o in ([(a, sh(dz+.045)), (b, sh(dz+.045)), *[(xx, zz-.020) for xx, zz in wave]], [*[(xx, zz+.020) for xx, zz in wave[::-1]], *arch]):
        K.cut(door, K.extrude('pane', o, y-.05, y0+.05, white, axes='xzy'))
    parts.append(K.bevel(door, .0018, 2))
    parts.append(K.box('reeded_glass', (a-.007, y0-.004, sh(dz+.038)), (b+.007, y0-.0012, sh(z1-.031)), K.material('hutch_reeded', (.60, .63, .63), .12)))

    # Top small pedestal drawer (MOVING PART 'drawer', slides out along -y)
    dz0, dz1 = .4874, .7049
    tx0, tx1 = L+.030, PED-.023
    tray = K.box('tray', (tx0, .001, sh(dz0+.010)), (tx1, .395, sh(dz1-.020)), white)
    K.cut(tray, K.box('hollow', (tx0+.012, .010, sh(dz0+.022)), (tx1-.012, .383, sh(dz1+.05)), white))
    df = drawer_front('drawer', L+.013, PED-.002, sh(dz0), sh(dz1), white, .045, .040, .012, behind=tray)
    K.join(df, flared_knob('knob', (0, -.0148, sh((dz0+dz1)/2)), knob))
    return parts+[df], {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .30], q0=0.)}


@model
def desk_box(size=(.175, .115, .078)):
    """Small brown wooden desk organizer box with sloped front and inner compartments, resting on z = 0."""
    wood = K.material('hutch_box_wood', (.44, .29, .18), .55)
    w, d, h = size
    t = .008
    ob = K.box('desk_box', (-w/2, -d/2, 0), (w/2, d/2, h), wood, .0012, 2)
    K.cut(ob, K.box('cav', (-w/2+t, -d/2+t, t), (w/2-t, d/2-t, h+.02), wood))
    # Inner dividers
    K.join(ob, K.box('div_x', (-t/2, -d/2+t-.001, t-.001), (t/2, d/2-t+.001, h-.008), wood))
    K.join(ob, K.box('div_y', (0, -t/2, t-.001), (w/2-t+.001, t/2, h-.008), wood))
    return [ob]


@model
def white_spray_bottle(rx=.0329, ry=.0260, length=.215):
    """Sleek matte-white flat-sided oval plastic trigger spray bottle, base at z = 0, nozzle at z = `length`.
    Gripped width along x is 2*rx (~67.2 mm), flat resting thickness along y is 2*ry (~52.0 mm). Trigger extends toward +x."""
    white = K.material('hutch_spray_white', (.91, .92, .92), .30)
    # Tapered oval loft from z=0 to z=length, densified to ~4.5 mm rings in the grip zone
    ctrl = [
        (.000, rx*.92, ry*.92), (.004, rx, ry), (.055, rx, ry), (.105, rx*.99, ry*.98),
        (.135, rx*.80, ry*.85), (.160, .019, .018), (.182, .015, .015),
        (.204, .016, .015), (.212, .013, .012), (length, .006, .006),
    ]
    sections = []
    for (z0, a0, b0), (z1, a1, b1) in zip(ctrl, ctrl[1:]):
        k = max(1, int(round((z1-z0)/.0045))) if z0 < .165 else 1
        for j in range(k):
            u = j/k
            sections.append((z0+(z1-z0)*u, a0+(a1-a0)*u, b0+(b1-b0)*u))
    sections.append(ctrl[-1])
    n = 48
    t = np.linspace(0, 2*pi, n, endpoint=False)
    loops = []
    for z, a, b in sections:
        # Superellipse (power 2.6) gives gently flat faces along +/-y so bottle rests steadily without rolling
        cx = np.sign(np.cos(t))*np.abs(np.cos(t))**(2/2.6)
        sy = np.sign(np.sin(t))*np.abs(np.sin(t))**(2/2.6)
        loops.append([(float(a*cx[i]), float(b*sy[i]), z) for i in range(n)])
    body = K.loft('body', loops, white)
    nozzle = K.move(K.box('nozzle', (0, -.009, -.008), (.030, .009, .009), white, .0025, 2), (.006, 0, .198))
    trig = K.move(K.box('trigger', (-.003, -.0045, -.032), (.003, .0045, 0), white, .0015, 2), (.024, 0, .192), (0, -26, 0))
    return [K.join(K.join(body, nozzle), trig)]


@model
def hutch_loft(floor='marble', back='brick', left='brick', right='windows', x0=-2.2, x1=2.2, y0=-2.4, y1=.59):
    """Subdivided loft room (cut_up) so turned walls never overflow broadphase contact lists."""
    from models.doors import loft
    from models.lab_tableware import cut_up
    return cut_up(loft(floor=floor, back=back, left=left, right=right, x0=x0, x1=x1, y0=y0, y1=y1))


@model
def hutch_dark_table(size=(1.05, .68), height=.74):
    """Dark charcoal-grey laminated rectangular desk on white steel legs, top at z = 0, origin in the middle."""
    grey = K.material('hutch_dark_top', (.24, .25, .26), .42)
    leg = K.material('hutch_dark_leg', (.86, .87, .87), .40)
    a, b = size[0]/2, size[1]/2
    parts = [K.box('dark_top', (-a, -b, -.025), (a, b, 0), grey, .002, 2)]
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        x, y = sx*(a-.04), sy*(b-.04)
        parts.append(K.box(f'leg_{i}', (x-.022, y-.022, -height), (x+.022, y+.022, -.0252), leg, .002, 2))
    return parts
