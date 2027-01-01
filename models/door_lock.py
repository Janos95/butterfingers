"""The white room door with a bronze lock of the DROID recordings TRI+52ca9b6a+2024-02-13-17h, beside a purple wall.

Sizes: lock plate, turning piece, door knob and the gap between door and frame from the wrist camera (four frames) and both room cameras in one fit, 1 to 3 px, the turning piece up to 6 (under 1.5 mm);
panels, frame, switch and floor by rays of the fitted room cameras, which agree on the switch to 8 mm."""
from math import pi, radians

import numpy as np

from models import kit as K, textures as T

M = K.material


def bamboo(path, rows=22):
    """Yellow bamboo boards along u, 9 cm wide on 2 m, each of narrow strips."""
    n = 2048
    y, x = np.mgrid[0:n, 0:n]
    r = np.random.default_rng(5)
    row = y*rows//n
    u = (x/n+r.random(rows)[row]) % 1
    t = .45*r.random(rows*2)[row*2+(u*2).astype(int)]+.35*r.random(rows*6)[y*rows*6//n]+.30*T._noise(n, n, (200, 5), 3)
    h = n/rows
    gap = np.minimum(np.clip(np.minimum(y % h, h-1-y % h)/2, 0, 1), np.clip(np.minimum(u % .5, .5-u % .5)*n/2, 0, 1))
    return T._save(path, T._mix([.86, .66, .36], [.72, .50, .23], np.clip(t, 0, 1))*(.6+.4*gap)[..., None])


@K.model
def lock_door(start=-51., turn=108., low=-.991, high=1.10, over=1.50):
    """A closed white panel door in its frame. Origin: the middle of the lock on the door's face; x into the door, y to the left, z up. `latch`, the half-round piece one turns the lock with, stands `start` degrees
    from upright (to the left is positive, as seen by who faces the door) and turns about the lock's middle, to the left, up to `turn` degrees. The knob below is fixed."""
    white, trim, wall = M('lock_door_white', (.86, .86, .84), .42), M('lock_door_trim', (.84, .84, .82), .45), M('lock_wall_purple', (.155, .10, .37), .85)
    bronze, dark = M('lock_bronze', (.36, .33, .21), .30, .9), M('lock_dark', (.03, .025, .02), .6)
    floor = M('lock_floor', rough=.45, image=bamboo(K.TEX/'lock_bamboo.png'))
    B = lambda n, lo, hi, m, r=0., s=1: K.box(n, lo, hi, m, r, s)
    left, right = .857, -.0600                                               # the door's edges
    parts = [B('slab', (.0100, right, low+.008), (.040, left, high), white)]
    # stiles and rails before the slab, 1 cm deeper panels between them
    ys = [(right, .0660), (.3560, .4540), (.7460, left)]                       # from the right to the left
    zs = [(low+.008, -.7870), (-.2850, -.0970), (.8800, high)]
    for i, (a, b) in enumerate(ys):
        parts.append(B(f'stile_{i}', (0, a, low+.008), (.0098, b, high), white))
    for i, (a, b) in enumerate(zs):
        for j in (0, 1):
            parts.append(B(f'rail_{i}{j}', (0, ys[j][1]+.0002, a), (.0098, ys[j+1][0]-.0002, b), white))
    for i in (0, 1):                                                         # sloping mouldings round each panel
        for j in (0, 1):
            y0, y1, z0, z1 = ys[j][1]+.0004, ys[j+1][0]-.0004, zs[i][1]+.0002, zs[i+1][0]-.0002
            w = .016
            for n, line in dict(b=((y0, z0), (y1, z0), (y1-w, z0+w), (y0+w, z0+w)),
                                t=((y0, z1), (y1, z1), (y1-w, z1-w), (y0+w, z1-w)),
                                r=((y0, z0+.0005), (y0, z1-.0005), (y0+w, z1-w-.0005), (y0+w, z0+w+.0005)),
                                l=((y1, z0+.0005), (y1, z1-.0005), (y1-w, z1-w-.0005), (y1-w, z0+w+.0005))).items():
                front, back = [(.0015 if k < 2 else .0085, y, z) for k, (y, z) in enumerate(line)], [(.0096, y, z) for y, z in line]
                parts.append(K.loft(f'mould_{n}{i}{j}', [front, back], white))
    # frame, walls, floor
    ground = K.box_uv(B('floor', (-3.2, -2.6, low-.05), (.10, 1.50, low), floor), 2.)
    parts += [B('frame_right', (-.015, right-.0635, low), (.090, right-.0025, high+.0030), trim, .003, 2),
              B('frame_left', (-.015, left+.0025, low), (.090, left+.0635, high+.0030), trim, .003, 2),
              B('frame_top', (-.015, right-.0635, high+.0035), (.090, left+.0635, high+.066), trim, .003, 2),
              B('wall_right', (0, -2.6, low), (.10, right-.0640, over), wall),
              B('wall_left', (0, left+.0640, low), (.10, 1.42, over), wall),
              B('wall_top', (0, right-.0635, high+.0665), (.10, left+.0635, over), wall),
              B('skirting_right', (-.013, -2.6, low+.0002), (-.0002, right-.0640, low+.090), trim, .002),
              B('skirting_left', (-.013, left+.0640, low+.0002), (-.0002, 1.42, low+.090), trim, .002),
              ground, B('ceiling', (-3.2, -2.6, over), (.10, 1.50, over+.05), trim), B('wall_behind', (-3.28, -2.6, low), (-3.2, 1.50, over), wall),
              B('wall_far', (-3.2, -2.68, low), (.10, -2.6, over), wall),
              B('lamp', (-1.6, .1, over-.03), (-.9, .5, over-.0002), M('lock_lamp', (1., .97, .92), .5, emit=16.))]
    # closet with sliding doors at a right angle on the left
    parts += [B('closet_a', (-1.05, 1.445, low+.01), (-.02, 1.47, over-.02), trim),
              B('closet_b', (-2.1, 1.42, low+.01), (-.98, 1.443, over-.02), trim),
              B('closet_back', (-3.2, 1.472, low), (.10, 1.50, over), trim)]
    grip = M('lock_closet_grip', (.45, .43, .40), .35, .8)
    parts += [K.move(K.revolve(f'closet_grip_{i}', [(0, 0), (.026, 0), (.026, .002), (.020, .002), (.018, .0006), (0, .0006)], grip, 32),
                     (x, y, -.02), (90, 0, 0)) for i, (x, y) in enumerate(((-.90, 1.4448), (-1.10, 1.4198)))]
    # switch, paper, a wooden cupboard and a sofa on the right
    parts += [B('switch', (-.006, -.2720, .100), (-.0002, -.1830, .238), M('lock_switch', (.88, .87, .85), .35), .002, 2),
              B('switch_key_a', (-.0095, -.2440, .173), (-.0062, -.2110, .205), M('lock_switch', (.88, .87, .85), .35), .001),
              B('switch_key_b', (-.0080, -.2440, .137), (-.0062, -.2110, .172), M('lock_switch', (.88, .87, .85), .35), .001),
              K.extrude('paper', [(-.063, -.175), (-.304, -.204), (-.143, -.379), (-.031, -.374)][::-1], low+.0002,
                        low+.004, M('lock_paper', (.62, .64, .68), .8)),
              B('cupboard', (-.480, -1.20, low+.0002), (-.0135, -.430, .435), M('lock_cupboard', (.33, .165, .065), .55), .003),
              B('sofa', (-2.9, -2.4, low+.0002), (-2.0, -.55, low+.42), M('lock_sofa', (.12, .06, .045), .6), .05, 3),
              B('sofa_back', (-3.15, -2.4, low+.0002), (-2.905, -.55, low+.85), M('lock_sofa', (.12, .06, .045), .6), .05, 3)]
    # lock plate and the knob below it
    out = lambda o, y=0., z=0.: K.move(o, (0, y, z), (0, -90, 0))               # a turned part whose axis points out of the door
    parts += [out(K.revolve('plate',
                            [(0, .0002), (.0328, .0002), (.0328, .0060), (.0318, .0086), (.0290, .0090), (.0270, .0078), (.0120, .0104), (0, .0108)],
                            bronze, 48))]
    parts += [out(K.revolve(f'screw_{i}', [(0, .0108), (.0030, .0108), (.0030, .0114), (0, .0114)], dark, 16), y,
                  .001) for i, y in enumerate((-.0110, .0110))]
    knob = [(0, .0002), (.0356, .0002), (.0356, .0060), (.0345, .0086), (.0315, .0095), (.0250, .0125), (.0190, .0160),
            (.0150, .0165), (.0122, .0180), (.0118, .0370), (.0140, .0400), (.0210, .0440), (.0262, .0500), (.0278, .0570),
            (.0268, .0640), (.0225, .0700), (.0140, .0730), (.0125, .0718), (0, .0718)]
    parts += [out(K.revolve('knob', knob, bronze, 48), .002, -.1130), B('knob_key', (-.0800, .0002, -.1190), (-.0720, .0038, -.1070), bronze, .0008)]
    # the turning piece: half a disc, 53 mm long and 27 high, a little thicker at its foot; points every 4 mm on the faces the jaws hold
    L, H, foot, e = .0263, .0273, .0116, 2/2.6
    a = np.linspace(0, pi, 25)
    edge = np.stack([L*np.sign(np.cos(a))*np.abs(np.cos(a))**e, H*np.sin(a)**e], 1)
    half = lambda h: .0050-.0012*min(1, h/.012)                                # half its thickness: 10 mm at the foot, 7.6 from 12 mm on
    rings = []
    for s in (-1, 1):
        for q in ((.30, .55, .80, .97, 1.) if s < 0 else (1., .97, .80, .55, .30)):
            rings.append([(-(foot+H*.42+(h-H*.42)*q), s*(half(max(0, H*.42+(h-H*.42)*q))-(.0010 if q == 1. else 0)), l*q) for l, h in edge])
    latch = K.loft('latch', rings, bronze)
    K.move(latch, rot=(-start, 0, 0))
    joints = dict(latch=K.hinged(latch, (0, 0, 0), (radians(-2), radians(turn)), axis=(-1., 0., 0.)))
    return parts+[latch], joints
