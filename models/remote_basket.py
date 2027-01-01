"""The wooden basket with a braided lower half that stood on the side table of DROID TRI+52ca9b6a+2023-10-18-13h-48m-19s, and two more of that sofa's remote controls."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.locking_pot import _remote

ROW, LOW = .0272, .0222                                  # height of a braid, where the lowest begins


def _braid(path):
    """Four rows of flat braid, 4 x ROW square; the lowest row of a basket begins at LOW."""
    n = 1024
    v, u = np.mgrid[0:n, 0:n]/n
    v = 1-v
    row = v*4-LOW/ROW
    k, h = np.floor(row) % 4, (row % 1)*2-1
    a = u*4+.42*np.abs(h)+.5*(h > 0)+.23*k
    leaf, s = np.floor(a) % 4, a % 1
    tone = np.random.default_rng(5).uniform(0, 1, (4, 2, 4))[k.astype(int), (h > 0).astype(int), leaf.astype(int)]
    fibre = T._noise(n, n, (24, 90), 3)
    edge = np.clip(np.minimum(s, 1-s)/.16, 0, 1)*np.clip((1-np.abs(h))/.18, 0, 1)*np.clip(np.abs(h)/.08, .35, 1)
    rgb = T._mix([.60, .43, .27], [.84, .69, .47], np.clip(.65*tone+.35*fibre, 0, 1))
    return T._save(path, rgb*(.30+.70*edge)[..., None])


def _pine(path):
    """Greenish yellow pale wood, grain along u."""
    n = 1024
    f, g = T._noise(n, n, (120, 3), 4), T._noise(n, n, (4, 2), 3)
    return T._save(path, T._mix([.60, .47, .25], [.78, .65, .40], np.clip(.55*f+.45*g, 0, 1)))


@K.model
def wooden_basket(size=(.292, .184), high=.123, wall=.009, level=.030):
    """Open wooden basket, origin under its middle, long side along x: a strip of wood at the foot, two rows of braid, a plank along the top, a grip slot in each short side. In it, one piece with it: a plastic sleeve
    whose top lies at z = level, a card on edge along the -y side, wooden pieces, a crayon and a blue brush at the -x end."""
    a, b = size[0]/2, size[1]/2
    pine = K.material('locking_pot_pine', rough=.6, image=_pine(K.TEX/'locking_pot_pine.jpg'))
    straw = K.material('locking_pot_braid', rough=.85, image=_braid(K.TEX/'locking_pot_braid.jpg'))
    e, top = .0002, LOW+2*ROW
    parts = [K.box('floor', (-a+wall+e, -b+wall+e, .0010), (a-wall-e, b-wall-e, .0080), pine)]
    for tag, lo, hi, slot in (('foot', 0, LOW-e, False), ('plank', top+e, high, True)):
        for s in (-1, 1):
            y = sorted((s*b, s*(b-wall)))
            parts.append(K.box(f'{tag}_y{s}', (-a, y[0], lo), (a, y[1], hi), pine, .0012, 2))
            x = sorted((s*a, s*(a-wall)))
            end = K.box(f'{tag}_x{s}', (x[0], -b+wall+e, lo), (x[1], b-wall-e, hi), pine, .0012, 2)
            if slot:
                hole = K.extrude('hole',
                                 [(p, q+.1005) for p, q in K.rounded_rect((-.036, -.0085), (.036, .0085), .0083, 6)],
                                 x[0]-.01, x[1]+.01, pine, axes='yzx')
                K.cut(end, hole)
            parts.append(end)
    for p in parts:
        K.box_uv(p, .35)
    braids = []
    for k in range(2):
        z0 = LOW+ROW*(k+.5)
        for axis, length, off in (('x', a, b-wall/2), ('y', b-wall-.0006, a-wall/2)):
            for s in (-1, 1):
                X = np.linspace(-length, length, int(2*length/.0045)+1)
                loops = []
                for x in X:
                    ring = []
                    for q in range(12):
                        t = 2*pi*(q+.5)/12
                        swell = .80+.20*abs(sin(pi*(x/ROW+.21*abs(sin(t))+(.5 if sin(t) > 0 else 0)+.23*k)))
                        w, h = .0056*swell*np.sign(cos(t))*abs(cos(t))**.6, (ROW/2-.0002)*np.sign(sin(t))*abs(sin(t))**.8
                        w = float(np.clip(w, -.0056, .0056))
                        ring.append((x, s*off+w, z0+h) if axis == 'x' else (s*off-w, x, z0+h))
                    loops.append(ring)
                braids.append(K.box_uv(K.loft(f'braid_{axis}{s}{k}', loops, straw), 4*ROW))
    parts += braids
    # what lies in it
    dark, film = K.material('locking_pot_things', (.17, .10, .06), .8), K.material('locking_pot_sleeve', (.60, .57, .58), .22)
    card = K.material('locking_pot_card', (.63, .57, .53), .8)
    oak, blue, navy, red, white = (K.material(f'locking_pot_{n}', c, r) for n, c, r in (('beech', (.70, .52, .32), .6),
            ('brush_blue', (.03, .42, .70), .4), ('crayon', (.10, .20, .52), .6), ('tool_red', (.36, .05, .035), .3),
            ('pen', (.85, .83, .78), .4)))
    parts += [K.box('heap', (-a+wall+.0012, -b+wall+.0012, .0082), (a-wall-.0012, b-wall-.0012, level-.0052), dark),
              K.extrude('sleeve', [(-.034, -.047), (.124, -.034), (.128, .064), (-.034, .077)], level-.0030, level, film, .0008, 2),
              K.extrude('sleeve_low', [(-.022, -.060), (.120, -.052), (.131, .070), (-.028, .068)], level-.0050, level-.0032, film),
              K.box('card', (-.080, -b+wall+.0014, level-.0050), (.046, -b+wall+.0030, .094), card)]
    parts += [K.extrude('wood_a',
                        [(-.128, -.076), (-.098, -.080), (-.076, -.066), (-.082, -.042), (-.112, -.034), (-.130, -.050)],
                        level-.0050, .0440, oak, .002, 2),
              K.extrude('wood_b', [(-.074, -.010), (-.052, -.012), (-.044, .020), (-.070, .026)], level-.0050, .0420, oak, .002, 2),
              K.extrude('wood_c', [(-.066, -.076), (-.044, -.055), (-.066, -.030), (-.072, -.048)], level-.0050, .0380, oak, .002, 2)]
    parts.append(K.sweep('crayon', [(-.086, .046, level-.0002), (-.037, .030, level+.0008)], K.circle(.0045, 12), navy, (0, 0, 1)))
    parts.append(K.sweep('tool', [(-.126, -.020, level+.0004), (-.080, -.022, level+.0004)], K.circle(.0055, 12), red, (0, 0, 1)))
    parts.append(K.sweep('pen', [(-.128, .010, level), (-.080, .004, level)], K.circle(.0045, 12), white, (0, 0, 1)))
    blade = K.extrude('brush_blade', K.rounded_rect((-.023, -.014), (.023, .014), .004, 5), 0, .010, blue, .002, 2)
    stem = K.sweep('brush_stem', [(.0232, 0, .005), (.045, 0, .006), (.070, 0, .005)], K.oval(0, 0, .0040, .0048, .0048, n=14), blue, (0, 0, 1))
    parts += [K.move(p, (-.103, .051, level+.0062), (0, 0, 20)) for p in (blade, stem)]
    return parts


@K.model
def sony_remote(length=.124):
    """Flat matt black remote of a disc player, 46 mm wide: along x, z = 0 its back; coloured keys at the +x end, then a ring of arrows, a purple and a white key, rows of small keys, the maker's end at -x."""
    body, key = K.material('locking_pot_sony_black', (.022, .022, .024), .5), K.material('locking_pot_sony_key', (.055, .055, .060), .4)
    ring = K.material('locking_pot_sony_ring', (.034, .034, .037), .3)
    white, purple = K.material('locking_pot_sony_white', (.78, .76, .76), .5), K.material('locking_pot_sony_purple', (.35, .30, .66), .45)
    colours = [K.material(f'locking_pot_sony_{n}', c, .45) for n, c in (('yellow', (.80, .60, .05)),
                          ('blue', (.27, .30, .62)), ('red', (.62, .06, .06)), ('green', (.05, .36, .20)))]
    L, t = length/2, .0195
    parts = [_remote('sony_remote', L, ((.0227, t), (.0227, t), (.0227, t)), body)]

    def put(tag, x, y, a, b, mat, high=.0008):
        parts.append(K.box(tag, (x-a, y-b, t+.0002), (x+a, y+b, t+high), mat, .0002, 1))
    put('open', .0560, .0120, .0024, .0045, colours[3])
    put('power', .0560, -.0130, .0024, .0045, colours[3])
    for i, c in enumerate(colours):
        put(f'colour_{i}', .0480, .0150-.0100*i, .0022, .0036, c)
    parts += [K.revolve('ring', [(.0070, t+.0002), (.0165, t+.0002), (.0162, t+.0011), (.0074, t+.0011)], ring, 40),
              K.revolve('enter', [(0, t+.0002), (.0062, t+.0002), (.0059, t+.0013), (0, t+.0014)], key, 24)]
    for p in parts[-2:]:
        K.move(p, (.0260, 0, 0))
    for i in range(4):
        q = pi/2*i
        put(f'arrow_{i}', .0260+.0118*cos(q), .0118*sin(q), .0011, .0011, white, .0016)
    put('home', .0035, .0040, .0024, .0066, purple)
    put('film', -.0050, -.0110, .0024, .0066, white)
    for i in range(4):
        for j in range(3):
            put(f'key_{i}{j}', -.0140-.0088*i, -.0135+.0135*j, .0026, .0042, key)
            put(f'mark_{i}{j}', -.0140-.0088*i, -.0135+.0135*j, .0008, .0016, white, .0010)
    put('label', -.0560, 0, .0018, .0085, white, .0004)
    return parts


@K.model
def silver_white_remote(length=.190):
    """Silver-white television remote, 51 mm wide, with black sides and pale grey keys: along x, z = 0 its back."""
    under = K.material('locking_pot_white_under', (.045, .045, .050), .5)
    face, key = K.material('locking_pot_white_face', (.72, .72, .74), .35, .2), K.material('locking_pot_white_key', (.86, .86, .88), .5)
    dark = K.material('locking_pot_white_dark', (.25, .26, .28), .5)
    L, t = length/2, .0165
    parts = [_remote('white_remote', L, ((.0245, t), (.0250, t), (.0255, t)), under),
             K.extrude('white_face', K.rounded_rect((-L+.002, -.0240), (L-.002, .0240), .008, 6), t+.0002, t+.0045, face, .0012, 2)]
    z = t+.0047
    parts += [K.revolve('white_ring', [(.0060, z), (.0160, z), (.0156, z+.0010), (.0064, z+.0010)], dark, 40),
              K.revolve('white_ok', [(0, z), (.0052, z), (.0049, z+.0012), (0, z+.0013)], key, 24)]
    for i in range(11):
        if abs(i-5) > 1:
            for j in range(3):
                x, y = -.0790+.0158*i, -.0140+.0140*j
                parts.append(K.box(f'white_key_{i}{j}', (x-.0036, y-.0048, z), (x+.0036, y+.0048, z+.0009), key if (i+j) % 4 else dark, .0002, 1))
    return parts
