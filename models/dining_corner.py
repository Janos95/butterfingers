"""The dining corner of a house, DROID's TRI recordings of 29 January 2024: a dark wooden table in a corner of two walls with white wainscot, chairs, a glass door, a fridge; on it a small steel
saucepan with a lid that is wider than it, and what else lay there.

Frame of the room: z = 0 is the table top, the origin its corner at the left wall on the arm's side, x along that wall (y = 0) into the corner, the table towards -y. Both room cameras saw the same places
(table edges, wall corner, chair rail, both ends of the wall) within 1 to 3 cm."""
from math import pi, sin

import numpy as np

from models import kit as K, textures as T
from models.lab_tableware import Heap, _weave
from models.kitchen_island import bar

WIDE, LONG, GROUND = 1.022, 1.473, -.745                 # the table along x and along y; the floor


def _cherry(path):
    n = 1536
    long, fine = T._noise(n, n, (130, 4), 61), T._noise(n, n, (420, 9), 62)
    return T._save(path, T._mix([.105, .040, .020], [.240, .104, .050], np.clip(.6*long+.4*fine, 0, 1)))


def steel(rough=.24):
    return K.material('pan_steel_counter', (.70, .70, .69), rough, .85)


def ladder_chair(name, wood):
    """Dark dining chair with four rungs in its back, facing +x, its origin on the floor under the middle of the seat."""
    parts = [K.box(f'{name}_seat', (-.20, -.21, .430), (.22, .21, .465), wood, .008, 2)]
    for i, y in enumerate((-.19, .19)):
        parts.append(K.box(f'{name}_leg_{i}', (.175, y-.018, 0), (.211, y+.018, .4298), wood, .003, 1))
        parts.append(K.sweep(f'{name}_post_{i}',
                             K.smooth([(-.250, y, .001), (-.222, y, .30), (-.220, y, .47), (-.245, y, .72), (-.300, y, .960)], 4),
                             [(-.017, -.014), (.017, -.014), (.017, .014), (-.017, .014)], wood, (0, 1, 0)))
    for i, (z, h) in enumerate(((.925, .032), (.830, .019), (.740, .019), (.650, .019))):
        x = -.247-(z-.72)*.235
        parts.append(K.box(f'{name}_rung_{i}', (x-.008, -.1725, z-h), (x+.008, .1725, z+h), wood, .003, 1))
    return parts


@K.model
def dining_room(day=11., light=3.2, chairs=((1.30, -.34, 180), (1.30, -.87, 180), (.62, -1.63, 90), (-.02, -.33, 0))):
    """Room and table in one. chairs: middle of each seat and where it looks, in the room's frame."""
    g, h = GROUND, 1.62
    paint, white = K.material('counter_paint', (.70, .70, .68), .9), K.material('counter_white', (.86, .86, .85), .5)
    wood = K.material('counter_chair', (.115, .042, .028), .35)
    top = K.material('counter_cherry', rough=.30, image=_cherry(K.TEX/'counter_cherry.jpg'))
    from models.office import _floorboards
    floor = K.material('floorboards', rough=.28, image=_floorboards(K.TEX/'floorboards.jpg'))
    lamp, dark = K.material('counter_day', (.93, .96, 1.), .4, emit=day), K.material('counter_dark', (.10, .11, .13), .8)
    steel_, black = K.material('counter_fridge', (.84, .85, .86), .35), K.material('counter_black', (.03, .03, .035), .6)
    x0, x1, y0, back = -3.0, 1.564, -3.6, 2.4
    parts = [K.slab('floor', (x0-.1, y0-.1, g-.05), (x1+1.2, back+.1, g), floor, 1.2, 0),
             K.box('ceiling', (x0-.1, y0-.1, h), (x1+1.2, back+.1, h+.05), white)]
    # out of the cameras' sight: the light of the room
    parts += [K.box(f'lamp_{i}', (x-.7, y-.6, h-.012), (x+.7, y+.6, h-.0004),
                    K.material('counter_lamp', (1., .98, .95), .5, emit=light)) for i, (x, y) in enumerate(((-1.4, -2.2), (.55, -1.2), (-1.3, .6)))]
    # The table.
    parts += [K.slab('table', (.001, -LONG, -.030), (WIDE, -.004, 0), top, .55, .004, 1),
              K.box('apron', (.07, -LONG+.07, -.115), (WIDE-.07, -.07, -.0304), wood, .002, 1)]
    parts += [K.box(f'table_leg_{i}', (x-.035, y-.035, g+.0002), (x+.035, y+.035, -.1153), wood, .004,
                    1) for i, (x, y) in enumerate((x, y) for x in (.106, WIDE-.106) for y in (-LONG+.106, -.106))]
    # Left wall with its end, where the living room begins; the wall behind the table up to the glass door, and over it.
    parts += [K.box('wall_left', (-.34, 0, .1552), (x1, .10, h-.0002), paint), K.box('panel_left', (-.34, 0, g+.0002), (x1, .10, .155), white),
              K.box('rail_left', (-.36, -.022, .158), (x1-.0230, -.0002, .186), white, .006, 2),
              K.box('end', (-.36, -.0001, g+.0002), (-.3402, .11, h-.0002), white),
              K.box('wall_back', (x1+.0002, -1.785, .1552), (x1+.10, .10, h-.0002), paint),
              K.box('panel_back', (x1+.0002, -1.785, g+.0002), (x1+.10, .10, .155), white),
              K.box('rail_back', (x1-.022, -1.785, .158), (x1, -.0225, .186), white, .006, 2),
              K.box('wall_over', (x1+.0002, y0, 1.42), (x1+.10, -1.7852, h-.0002), paint),
              K.box('wall_far', (x1+.0002, y0, g+.0002), (x1+.10, -2.84, 1.4198), paint)]
    parts += [K.box(f'groove_{i}', (x-.0012, -.0010, g+.10), (x+.0012, -.0001, .150),
                    K.material('counter_groove', (.62, .62, .61), .7)) for i, x in enumerate(np.arange(-.30, x1-.03, .045))]
    parts += [K.box('casing_l', (x1-.018, -1.86, g+.0002), (x1+.05, -1.7855, 1.40), white, .004, 1),
              K.box('casing_r', (x1-.018, -2.835, g+.0002), (x1+.05, -2.765, 1.40), white, .004, 1),
              K.box('casing_t', (x1-.018, -2.7648, 1.335), (x1+.05, -1.8602, 1.40), white, .004, 1),
              K.box('pane', (x1+.030, -2.7645, g+.10), (x1+.045, -1.8605, 1.3345), lamp),
              K.box('door_low', (x1+.010, -2.7645, g+.0002), (x1+.05, -1.8605, g+.0998), white)]
    # Fridge and cupboards on the arm's right.
    parts += [K.box('fridge', (.36, -3.0, g+.02), (1.10, -2.24, .90), steel_, .02, 3),
              K.box('fridge_gap', (.40, -2.2398, .42), (1.06, -2.238, .428), black),
              K.box('fridge_pull', (.42, -2.2396, -.10), (.445, -2.20, .40), steel_, .006, 2),
              K.box('cupboards', (-.70, -3.0, .96), (1.12, -2.55, 1.50), white, .004, 1)]
    parts += [K.box(f'cupboard_{i}', (-.66+.44*i, -2.5498, .99), (-.26+.44*i, -2.535, 1.47), white, .004, 1) for i in range(4)]
    parts += [K.box('counter', (-1.6, -3.0, g+.0002), (.30, -2.45, .13), white, .003, 1),
              K.box('counter_top', (-1.6, -3.0, .1302), (.30, -2.42, .165), black, .004, 1)]
    parts += [K.box('wall_right', (x0, y0-.1, g+.0002), (x1, y0, h-.0002), paint),
              K.box('wall_behind', (x0-.1, y0, g+.0002), (x0, back, h-.0002), paint),
              K.box('wall_living', (x0, back, g+.0002), (x1+1.2, back+.1, h-.0002), dark)]
    parts += [K.box('switch', (-.136, -.0075, .305), (-.066, -.0002, .420), K.material('counter_switch', (.72, .69, .56), .5), .003, 2),
              K.box('switch_a', (-.118, -.0120, .345), (-.110, -.0077, .380), white),
              K.box('switch_b', (-.092, -.0120, .345), (-.084, -.0077, .380), white)]
    # The living room's dark sofa.
    parts += [K.box('sofa', (-2.4, 1.45, g+.05), (-.35, 2.25, -.33), dark, .05, 3), K.box('sofa_back', (-2.4, 2.0, -.3298), (-.35, 2.3, .08), dark, .05, 3)]
    for i, (x, y, a) in enumerate(chairs):
        parts += [K.move(p, (x, y, g+.0003), (0, 0, a)) for p in ladder_chair(f'chair_{i}', wood)]
    return parts


def _strap(name, rows, mat, power=3.4):
    """Long handle along x: rows of (x, z, half width, half thickness)."""
    return bar(name, [(x, 0, z) for x, z, *_ in rows], [(w, t) for *_, w, t in rows], mat, power, 3)


@K.model
def dining_saucepan(r=.0768, height=.0780, neck=0., cloth=False):
    """cloth: a dark green cloth lies in it, in one piece with the pan. neck: half the handle's width 4 mm from the pan's wall, from where it narrows to 23 mm, with points every 5 mm, for sims that take it there. Steel saucepan, 154 mm wide and 78 mm high, a rolled rim and a long flat handle towards +x that climbs to 110 mm, 27 mm wide where hands take it, with a hole at its end. Stands on z = 0."""
    mat, b, t = steel(), r-.0042, .0020
    foot = .0625
    out = [(0, .0006), (foot*.55, .0006), (foot-.0040, .0006), (foot-.0025, 0), (foot, 0), (foot+.0050, .0014),
           (b-.0035, .0068), (b-.0010, .0115), (b, .0180)]+[(b, z) for z in np.linspace(.026, height-.010, 7)]
    rim = [(b+.0008, height-.0050), (r-.0006, height-.0030), (r, height-.0017), (r-.0005, height-.0004), (r-.0016, height),
           (b-t+.0010, height-.0006), (b-t, height-.0030)]
    inn = [(b-t, z) for z in np.linspace(height-.012, .020, 6)]+[(b-t-.0010, .0140), (b-t-.0035, .0090),
            (foot+.0040, .0045), (foot-.002, .0036), (foot*.55, .0034), (0, .0034)]
    pan = K.revolve('pan', out+rim+inn, mat, 112)
    rows = [(b-.0010, .0635, .0165, .0020), (b+.0060, .0645, .0150, .0025), (b+.0180, .0690, .0105, .0040),
            (b+.0360, .0755, .0115, .0045), (b+.0600, .0830, .0135, .0045), (b+.0900, .0920, .0135, .0042),
                              (b+.1200, .0995, .0125, .0036), (b+.1400, .1070, .0115, .0030), (.2235, .1120, .0060, .0022)]
    if neck:
        way = np.array([(x, z, w, t) for x, z, w, t in (rows[0], (b+.0040, .0641, neck, .0024),
                         (b+.0145, .0677, .0115, .0036), (b+.0360, .0755, .0113, .0045), *rows[4:])])
        xs = np.r_[way[0, 0], np.arange(b+.004, b+.062, .005), way[5:, 0]]
        rows = [(x, *(float(np.interp(x, way[:, 0], way[:, k])) for k in (1, 2, 3))) for x in xs]
    grip = _strap('handle', rows, mat)
    K.cut(grip, K.move(K.extrude('hole', K.circle(.0036, 16), -.02, .02, mat), (.2060, 0, .1035), (0, -19, 0)))
    K.join(pan, grip)
    for y, z in ((-.0095, .0670), (.0095, .0670), (0, .0570)):
        x = ((b-t)**2-y*y)**.5
        K.join(pan, K.move(K.revolve('rivet', [(0, -.0014), (.0038, -.0014), (.0038, .0006), (.0026, .0018), (0, .0022)], mat, 16), (x, y, z), (0, -90, 0)))
    if cloth:                                            # on the side away from the handle, its middle 35 mm off the pan's, over the rim there
        green = K.material('cloth_green_counter', (.200, .250, .100), .97)
        for i, ((x, y), q, h) in enumerate((((-.032, .002), .031, .054), ((-.040, -.008), .024, .078),
                ((-.010, -.024), .033, .036), ((.018, -.026), .026, .026))):
            K.join(pan, K.move(K.revolve('cloth', [(0, 0), (q*.9, .001), (q, h*.35), (q*.86, h*.70), (q*.45, h*.93), (0, h)], green, 14),
                               (x, y, .0040+.0004*i), (0, 0, 31*i+7)))
    pan.name = 'pan'
    return [pan]


@K.model
def steel_pan_lid(r=.0955, plug=.0790, high=.0470, bar_=.0052):
    """Steel lid, 191 mm wide, made for a wider pan: a flat brim, a step 5 mm deep on whose ring (77 mm from the middle) it rests, on the saucepan's rim as on the table, a gently domed middle and a bow along x as a handle, riveted 80 mm apart, its top 47 mm
    over the brim, 2 bar_ wide. z = 0 is the underside of the brim; the step's bottom is the lowest point, -5 mm."""
    mat, s, t = steel(.20), plug, .0014
    top = [(0, .0052), (.020, .0046), (.040, .0024), (.055, -.0004), (s-.0065, -.0031), (s-.0030, -.0036),
           (s-.0010, -.0030), (s+.0012, .0002), (s+.0026, t), (.0850, t+.0002), (r-.0050, t+.0012), (r-.0014, t+.0022),
           (r-.0002, t+.0016), (r, t+.0002)]
    under = [(r-.0005, -.0004), (r-.0014, -.0008), (r-.0022, -.0002), (r-.0034, .0006), (.0855, .0002), (s+.0044, 0),
             (s+.0026, -.0004), (s+.0006, -.0024), (s-.0008, -.0044), (s-.0024, -.0050), (s-.0060, -.0047), (.055, -.0018),
             (.040, .0010), (.020, .0032), (0, .0038)]
    lid = K.revolve('lid', (top+under)[::-1], mat, 120)
    way = [(-.0345, .0010), (-.0350, .0090), (-.0335, .0220), (-.0265, .0345), (-.0140, .0418), (0, high-.0033),
           (.0140, .0418), (.0265, .0345), (.0335, .0220), (.0350, .0090), (.0345, .0010)]
    bow = bar('bow', [(x, 0, z) for x, z in way], [(bar_, .0033)]*len(way), mat, 2.3, 4)
    K.join(lid, bow)
    for q in (-1, 1):
        K.join(lid, K.move(K.extrude('tab', K.rounded_rect((-.0125, -.0095), (.0140, .0095), .004, 4), 0, .0034, mat, .0008, 2),
                           (q*.0370, 0, .0010), (0, 4*q, 0)))
        K.join(lid, K.move(K.revolve('rivet', [(0, -.001), (.0046, -.001), (.0046, .0008), (.0030, .0022), (0, .0027)], mat, 20),
                           (q*.0445, 0, .0036), (0, 4*q, 0)))
    lid.name = 'lid'
    return [lid]


@K.model
def plastic_cup(r=.0385, foot=.0290, height=.090, wall=.0020, rgb=(.98, .36, .01)):
    """Plain plastic beaker, wider at the top."""
    m = K.material(f'beaker_{int(rgb[0]*99)}_{int(rgb[2]*99)}', rgb, .4)
    return [K.revolve('beaker', [(0, .0008), (foot-.004, .0008), (foot-.003, 0), (foot-.0008, 0), (foot, .0012),
                                 (r-.0002, height-.0010), (r-wall/2, height), (r-wall, height-.0010), (foot-wall, .0040),
                                 (foot-wall-.003, .0026), (0, .0026)], m, 56)]


class Towel(Heap):
    """A thicker cloth: a few long folds that lean on each other, and small creases."""

    def height(self, x, y):
        d = np.array([x, y])-self.mid
        s = min(np.hypot(*d)/np.interp(np.arctan2(d[1], d[0]), self.a, self.r, period=2*pi), 1)
        big = [abs(sin(1.7*(f[0]*x+f[1]*y)+p))**1.5 for f, p, _ in self.waves[:3]]
        fine = sum(k*abs(sin(6.*(f[0]*x+f[1]*y)+p)) for f, p, k in self.waves[3:])/sum(k for *_, k in self.waves[3:])
        return self.h*(1-s**4)**.7*(.16+.75*max(big[0], .9*big[1], .8*big[2])+.16*fine)


@K.model
def heap_cloth(outline, mid, h=.055, seed=3, folds=7):
    """Yellow-green waffle towel thrown on the table."""
    return [Towel(outline, mid, h, seed, folds, 200).mesh('towel', K.material('waffle_green', rough=.97, image=_weave(K.TEX/'waffle_green_counter.jpg', [.60, .62, .25], [.36, .39, .12], 10)), 34)]


@K.model
def clear_water_bottle(r=.0315, height=.203):
    """Clear water bottle with a white cap and a label with a red band. Clear plastic is drawn pale and solid."""
    clear, red = K.material('bottle_pale_counter', (.60, .62, .64), .12), K.material('label_red_counter', (.62, .10, .12), .4)
    blue, white = K.material('label_white_counter', (.70, .74, .82), .4), K.material('cap_white_counter', (.88, .88, .88), .45)
    ribs = [(r-(.0010 if i % 2 else 0), .012+.0085*i) for i in range(9)]
    b = K.revolve('bottle', [(0, .003), (r*.6, .003), (r*.8, 0), (r*.95, .002)]+ribs+[(r, .088), (r, .128), (r*.96, .133),
                             (r, .138), (r*.93, .152), (r*.62, .172), (.0125, .182), (.0125, height-.0125),
                             (0, height-.0125)], clear, 48)
    K.paint(b, blue, lambda c, n: .089 < c.z < .127 and abs(n.z) < .1)
    parts = [K.join(b, K.revolve('cap',
                                 [(0, height-.0130), (.0125, height-.0130), (.0130, height-.0125), (.0130, height-.001), (.0122, height), (0, height)],
                                 white, 40))]
    parts += [K.revolve(f'band_{i}', [(r+.0001, z), (r+.0005, z), (r+.0005, z+w), (r+.0001, z+w)], red,
                        48) for i, (z, w) in enumerate(((.0890, .006), (.1200, .005)))]
    return parts


@K.model
def black_tongs(open_=18.2):
    """Kitchen tongs of black nylon and steel lying open on the table: joint at the origin, one arm along x, the other `open_` degrees to its left."""
    black, bright = K.material('tongs_black_counter', (.030, .030, .034), .45), steel()
    parts = [K.revolve('joint', [(0, .001), (.0085, .001), (.0085, .017), (0, .017)], steel(), 24)]
    for i, (q, z) in enumerate(((0, .0012), (open_, .0012))):
        row = [K.box(f'grip_{i}', (.0125, -.0065, z), (.170, .0065, z+.015), black, .003, 2),
               K.box(f'steel_{i}', (.1702, -.0060, z+.001), (.244, .0060, z+.014), bright, .002, 2),
               K.extrude(f'blade_{i}',
                         [(.2442, -.0065), (.262, -.0085), (.288, -.0085), (.299, -.005), (.299, .005), (.288, .0085), (.262, .0085), (.2442, .0065)],
                         z+.0003, .021, black, .0012, 2)]
        parts += [K.move(p, (0, 0, 0), (0, 0, q)) for p in row]
    return parts


@K.model
def yellow_small_bowl(r=.0730, height=.0560):
    """Yellow-green plastic bowl, pale inside."""
    out, inn = K.material('bowl_green_counter', (.50, .56, .06), .35), K.material('bowl_pale_counter', (.72, .80, .72), .4)
    foot = min(.046, r*.64)
    ob = K.revolve('bowl', [(0, .0012), (foot-.006, .0012), (foot-.004, 0), (foot, 0), (foot+.002, .002),
                            (r*.86, height*.38), (r*.96, height*.72), (r, height-.0016), (r-.0010, height),
                            (r-.0026, height-.0008), (r*.96-.0028, height*.70), (r*.86-.0030, height*.40),
                            (foot-.002, .0052), (0, .0040)], out, 72)
    K.paint(ob, inn, lambda c, n: n.z > .02 and c.z > .0036 or n.x*c.x+n.y*c.y < -.01*abs(c.x*c.x+c.y*c.y)**.5 and c.z > .004)
    return [ob]


@K.model
def square_glass_jar(side=.0405, height=.1014, lid=.0216, spice=.050):
    """Square spice jar of clear glass with rounded edges and a round steel screw lid, tan powder in it up to `spice`. The glass is drawn pale and solid."""
    glass, cap = K.material('jar_glass_counter', (.60, .64, .62), .10), steel(.18)
    a = side/2
    n, high = 28, height-.0190
    def ring(h, z, c):
        return [(x, y, z) for x, y in K.rounded_rect((-h, -h), (h, h), c, 6)]
    levels = [(a-.0030, 0, .0060), (a-.0006, .0010, .0075),
              (a, .0035, .0080)]+[(a, z, .0080) for z in np.linspace(.008, high-.012, round((high-.020)/.005)+1)]+[(a-.0010, high-.0070, .0090),
              (a-.0040, high-.0015, .0120), (.0165, high+.0010, .0160), (.0165, high+.0040, .0160)]
    jar = K.loft('jar', [ring(h, z, min(c, h-.0004)) for h, z, c in levels], glass)
    top = high+.0042
    ribs = [(lid, top+.0010), (lid, top+.0050), (lid, top+.0095), (lid, height-.0012), (lid-.0010, height), (lid*.5, height), (0, height)]
    if spice:
        K.paint(jar, K.material('spice_tan_counter', (.62, .44, .20), .35), lambda c, n: .0036 < c.z < spice)
    K.join(jar, K.revolve('lid', [(0, top-.004), (.0160, top-.004), (.0160, top), (lid-.0008, top)]+ribs, cap, 48))
    return [jar]


@K.model
def dining_straw(length=.13, lean=(.028, -.030)):
    """A drinking straw that leans in a cup; z = 0 is its lower end."""
    return [K.sweep('straw', [(0, 0, 0), (lean[0]/2, lean[1]/2, length/2), (*lean, length)], K.circle(.0030, 10),
                    K.material('dining_straw', (.80, .80, .76), .4))]


@K.model
def white_tape_roll():
    """A roll of white labels in a blue holder, 6 cm high, lying on its side, its axis along x."""
    blue, white = K.material('label_blue_counter', (.05, .16, .55), .4), K.material('label_white_counter', (.70, .74, .82), .4)
    out = [K.move(K.revolve('roll', [(0, -.022), (.0240, -.022), (.0240, .022), (0, .022)], white, 48), (0, 0, .0245), (0, 90, 0))]
    return out+[K.box(f'side_{i}', (min(x, x+q*.002), -.025, 0), (max(x, x+q*.002), .025, .052), blue, .0008,
                      1) for i, (x, q) in enumerate(((-.0222, -1), (.0222, 1)))]+[K.box('back', (-.0242, .0252, 0),
                      (.0242, .0272, .060), blue, .0008, 1)]


@K.model
def brass_key():
    """A brass key with a blue label on a steel ring."""
    brass, blue = K.material('brass_key_counter', (.72, .55, .25), .35, .8), K.material('label_blue_counter', (.05, .16, .55), .4)
    return [K.box('blade', (-.050, -.0035, .0004), (-.0122, .0035, .0024), brass, .0005, 1),
            K.extrude('head', K.rounded_rect((-.012, -.010), (.010, .010), .004, 4), .0004, .0020, brass, .0003, 1),
            K.box('label', (-.008, -.007, .0026), (.007, .007, .0034), blue, .0002, 1),
            K.move(K.revolve('ring', [(.0118+x, z) for x, z in K.circle(.0008, 8)], steel(), 32), (.0225, 0, .0012))]


@K.model
def napkin_fork():
    """White paper with a white plastic fork on it."""
    paper, fork = K.material('napkin_counter', (.86, .87, .90), .9), K.material('plastic_fork_counter', (.90, .90, .88), .4)
    parts = [K.box('paper', (-.085, -.055, .0002), (.085, .055, .0014), paper),
             K.box('fork', (-.06, -.0045, .0018), (.055, .0045, .0042), fork, .001, 1),
             K.box('fork_head', (.0552, -.011, .0018), (.075, .011, .0042), fork, .001, 1)]
    return parts+[K.box(f'prong_{i}', (.0752, y-.0017, .0018), (.100, y+.0017, .0042), fork) for i, y in enumerate((-.0085, -.0028, .0028, .0085))]
