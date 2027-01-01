"""The golden money pig, the metal ring and the table they are on, from the RH20T recording task_0072_user_0010_scene_0003_cfg_0001 (Fang et al. 2023, rh20t.github.io; scenes 1 to 5 are CC BY-SA 4.0).
Nothing of the films is in here, only measures: wrist camera with its published place on the hand, focal length 458 pixels, one outside camera set by 620 points of the marbled mat (.7 pixels)."""
from math import cos, pi, sin

import bmesh
import numpy as np

from models import kit as K, textures as T

A, B, TOP, LOW, BELLY, TAPER, FULL = .0655, .0622, .0640, .0500, .0560, -.053, .52       # half length, half width, height above and below the widest part, its height; narrower in front; how square


def _skin(d=0., n=48, m=88):
    """Points (n, m, 3) of the body's surface, d inside it. x forward, y to its left, z up from the mat."""
    u, v = np.meshgrid(np.linspace(0, pi, n+1)[1:-1], 2*pi*np.arange(m)/m, indexing='ij')
    s = np.sin(u)**FULL*(1+TAPER*np.cos(u))
    return np.stack([(A-d)*np.cos(u), (B-d)*s*np.cos(v), BELLY-.0076*np.cos(u)+np.where(np.sin(v) > 0, TOP-d, LOW-d)*s*np.sin(v)], -1)


def _ball(name, p, mat):
    """A closed skin through rings of points, its ends closed by fans."""
    bm = bmesh.new()
    rows = [[bm.verts.new(q) for q in r] for r in p]
    for a, b in zip(rows, rows[1:]):
        for i in range(len(a)):
            j = (i+1) % len(a)
            bm.faces.new((a[i], a[j], b[j], b[i]))
    for r, turn in ((rows[0], True), (rows[-1], False)):
        c = bm.verts.new(np.mean([q.co for q in r], 0))
        for i in range(len(r)):
            j = (i+1) % len(r)
            bm.faces.new((c, r[j], r[i]) if turn else (c, r[i], r[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return K._object(name, bm, mat)


def _egg(name, at, half, mat, rot=(0, 0, 0), n=14, m=28):
    u, v = np.meshgrid(np.linspace(0, pi, n+1)[1:-1], 2*pi*np.arange(m)/m, indexing='ij')
    return K.move(_ball(name, np.stack([half[0]*np.cos(u), half[1]*np.sin(u)*np.cos(v), half[2]*np.sin(u)*np.sin(v)], -1), mat), at, rot)


SLOT = (.0110, -.0007, .0343, .0064)                      # middle x, y, length across the pig, width


@K.model
def golden_piggy_bank(wall=.003):
    """Golden piggy bank, 155 long with snout and tail, 124 wide, 120 high, hollow; across its back a slot of 34.3 x 6.4. Slot, eyes, coins, snout and tail stand where three cameras saw them (+-2), the
    body's outline fits two views to 2 to 3 pixels. The wall is a guess; the slot's edge looks 2 to 4 thick. The relief on the flanks (two red characters) is only its outline and a few strokes."""
    gold, red = K.material('piggy_gold', (.83, .62, .20), .33, .55), K.material('piggy_red', (.72, .05, .07), .45)
    blue, black = K.material('piggy_blue', (.12, .45, .66), .3), K.material('piggy_black', (.03, .03, .035), .3)
    dark = K.material('piggy_inside', (.30, .22, .10), .8)
    b = _ball('pig', _skin(), gold)
    b = K.boolean(b, _egg('snout', (A+.0010, 0, .0630), (.0150, .0175, .0135), gold, (0, 12, 0)), 'UNION')
    b = K.boolean(b, _egg('tail', (-A+.0030, 0, .1010), (.0095, .0055, .0055), gold, (0, 25, 0)), 'UNION')
    for s in (-1, 1):
        b = K.boolean(b, _egg('ear', (.0300, .0360*s, .1090), (.0095, .0165, .0150), gold, (18*s, 20, 12*s)), 'UNION')
        b = K.boolean(b, _egg('ear_inside', (.0350, .0365*s, .1070), (.0070, .0120, .0105), red, (18*s, 20, 12*s)), 'UNION')
        b = K.boolean(b, _egg('nostril', (A+.0152, .0057*s, .0653), (.0017, .0016, .0025), black), 'UNION')
        for x in (-.033, .030):
            b = K.boolean(b, K.move(K.revolve('foot', [(0, 0), (.0125, 0), (.0140, .0015), (.0150, .020), (0, .020)], gold, 24), (x, .030*s, 0)), 'UNION')
    inside = _ball('inside', _skin(wall, 41, 78), dark)
    K.cut(b, inside)
    x, y, long, wide = SLOT
    K.cut(b, K.box('slot', (x-wide/2, y-long/2, .090), (x+wide/2, y+long/2, .140), gold))
    return [b, *_paintings(gold, red, blue, black)]


def _patch(name, inside, mat, lift=.0009, deep=.0012):
    """A thin raised piece on the skin: what a prism (outline seen from outside) cuts out of a slightly bigger body."""
    K.cut(inside, _ball('core', _skin(deep), mat))
    round_it = K.box('round', (-.12, -.12, -.06), (.12, .12, .20), mat)
    K.cut(round_it, _ball('outer', _skin(-lift), mat))
    K.cut(inside, round_it)
    inside.name = name
    return inside


def _paintings(gold, red, blue, black):
    out = []
    for s in (-1, 1):                                    # eyes on the front, coins on the back half of the back, a red sign on each flank
        eye = lambda r, m: K.move(K.extrude('eye', K.circle(r, 28), .030, .090, m), (0, .0221*s, .0747), (0, 90, 0))
        out += [_patch(f'eye_{s}', eye(.0078, blue), blue, .0006), _patch(f'pupil_{s}', eye(.0050, black), black, .0009)]
        coin = K.extrude('coin', K.circle(.0140, 36), .08, .14, red)
        K.cut(coin, K.extrude('hole', [(-.0028, -.0028), (.0028, -.0028), (.0028, .0028), (-.0028, .0028)], .07, .15, red))
        for k in range(4):
            a = pi/2*k
            K.cut(coin, K.move(K.extrude('gap', K.oval(0, 0, .0045, .0016, .0016, 2., 16), .07, .15, red), (.0083*cos(a), .0083*sin(a), 0), (0, 0, 90+90*k)))
        out.append(_patch(f'coin_{s}', K.move(coin, (-.0240, .0133*s, 0)), red))
        for i, (x0, z0, x1, z1) in enumerate(((-.018, .046, .026, .050), (-.022, .058, .022, .062),
                (-.014, .070, .014, .074), (-.012, .036, -.007, .082), (.004, .036, .009, .082), (-.026, .034, -.021, .066),
                (.018, .040, .023, .070))):
            bar = K.box('bar', (x0, .035 if s > 0 else -.090, z0), (x1, .090 if s > 0 else -.035, z1), red)
            out.append(_patch(f'sign_{s}_{i}', bar, red, .0008+.0001*(i % 4)))
    return out


@K.model
def piggy_ring(r=.0142, hole=.0055, t=.002):
    """Zinc-plated washer 28.4 x 11 (+-.8), 2 thick (+-.5): the film shows its edge only as thinner than 2.5."""
    m, n = K.material('piggy_zinc', (.46, .47, .50), .42, .8), 72
    ring = K.extrude('ring', K.circle(r, n), 0, t, m)
    K.cut(ring, K.extrude('hole', K.circle(hole, 40), -.01, .01, m))
    return [ring]


def _onyx(path):
    """Printed green onyx: soft clouds with pale and grey-violet veins; the rails under the clear mat shine through as stripes along u."""
    n = 2048
    y, x = np.mgrid[0:n, 0:n]
    a, b, c = T._noise(n, n, (5, 4), 91), T._noise(n, n, (9, 7), 92), T._noise(n, n, (40, 40), 93)
    rgb = T._mix([.36, .40, .20], [.56, .60, .36], np.clip(1.5*b-.3+.3*(c-.5), 0, 1))
    vein = np.exp(-(np.abs(a-.47)*60)**1.1)*np.clip(2*b-.3, 0, 1)+.8*np.exp(-(np.abs(b-.55)*75)**1.1)
    rgb = T._mix(rgb, np.broadcast_to([.66, .67, .70], rgb.shape), np.clip(vein, 0, .8))
    stripe = .90+.10*np.clip(np.abs(((y/n*22) % 1)-.5)*8-1, -1, 1)
    return T._save(path, rgb*stripe[..., None])


MAT = (.148, .733, -.62, .60)


@K.model
def wide_mat(thick=.002):
    """The marbled plastic mat, 58 cm wide, its under side at z = 0."""
    x0, x1, y0, y1 = MAT
    b = K.box('mat', (x0, y0, 0), (x1, y1, thick), K.material('wide_mat', rough=.22, image=_onyx(K.TEX/'piggy_onyx.jpg')), .0006, 1)
    return K.cut_up([K.box_uv(b, .62)])


@K.model
def aluminium_table(ground=-.80):
    """The table of aluminium rails, 40 wide with grooves of 8 along y... the slots show at the mat's edge. Top at z = 0."""
    alu, dark = K.material('piggy_alu', (.72, .73, .75), .32, .75), K.material('piggy_groove', (.10, .10, .11), .7)
    leg = K.material('piggy_leg', (.60, .61, .62), .4, .6)
    parts = [K.box('base', (-.60, -.80, -.045), (1.25, .80, -.007), dark)]
    n = 40
    for i in range(n):
        y = -.80+1.6*i/n
        parts.append(K.box(f'rail_{i}', (-.60, y+.004, -.0069), (1.25, y+1.6/n-.004, 0), alu, .0008, 1))
    parts += [K.box(f'leg_{i}', (x-.04, y-.04, ground), (x+.04, y+.04, -.0451),
                    leg) for i, (x, y) in enumerate(((-.5, -.7), (1.15, -.7), (-.5, .7), (1.15, .7)))]
    return K.cut_up(parts)


@K.model
def papers():
    """Printed sheets beside the mat, on the rails."""
    white, ink = K.material('piggy_paper', (.88, .89, .91), .8), K.material('piggy_ink', (.45, .46, .50), .8)
    parts = [K.box('paper', (0, 0, 0), (.210, .297, .0015), white)]
    for i in range(16):
        w = .06+.10*((i*37) % 11)/11
        parts.append(K.box(f'line_{i}', (.02, .27-.0155*i, .0016), (.02+w, .2735-.0155*i, .0017), ink))
    return parts


@K.model
def piggy_room(ground=-.80):
    """A plain laboratory; the real one is full of things that no rule needs."""
    from models.room import ceiling, lamps
    wall, floor = K.material('piggy_wall', (.74, .75, .77), .85), K.material('piggy_floor', rough=.5, image=T.concrete(K.TEX/'concrete.jpg'))
    x0, x1, y0, y1, h = -2.2, 3., -2.6, 2.6, 2.2
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, y1+.2, ground), floor), 2.4),
             K.box('wall_0', (x0-.2, y0, ground), (x0, y1, h), wall),
             K.box('wall_1', (x1, y0, ground), (x1+.2, y1, h), wall),
             K.box('wall_2', (x0-.2, y0-.2, ground), (x1+.2, y0, h), wall),
             K.box('wall_3', (x0-.2, y1, ground), (x1+.2, y1+.2, h), wall),
             K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall)]
    return K.cut_up(parts)+lamps([(.4, -1.1), (.4, 1.1), (1.9, 0.), (-1.2, 0.)], h)
