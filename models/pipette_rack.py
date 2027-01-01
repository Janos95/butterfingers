"""Pipette rack. Sizes from single film frames, scale from standard parts (96-hole racks have a pitch of 9 mm)."""
from math import cos, pi, radians, sin

import bmesh
import bpy
import numpy as np

from models import kit as K, textures as T

# ---- pipette tip rack (RH20T cfg2 episode 1415)
PITCH, HOLE, TOP, HALF = .009, .0021, .040, (.0395, .059)         # hole spacing, radius of a hole, height of the blue plate's top, half size of the plate


@K.model
def pipette_tip():
    """10 microlitre pipette tip, 31 mm long, collar 5.4 mm across, clear. Origin in the middle of the collar's lower edge, which rests on the plate; point downwards."""
    out = [(.00262, .0045), (.0027, .0041), (.0026, 0), (.0020, 0), *((.0020-.00155*k/4, -.0265*k/4) for k in range(1, 5))]
    bore = [(0, -.0265), (0, -.008), (.0009, -.0075), (.0015, .001), (.0016, .0045)]
    return [K.revolve('tip', [*out, *bore], K.material('pipette_clear_tip', (.96, .96, .97), .12, clear=.90), 12)]


def _tray(name, lo, hi, wall, mat, r=.006, ground=.0015):
    """An open box with rounded upright edges."""
    a = K.extrude(name, K.rounded_rect(lo[:2], hi[:2], r, 5), lo[2], hi[2], mat)
    K.cut(a, K.extrude('in', K.rounded_rect((lo[0]+wall, lo[1]+wall), (hi[0]-wall, hi[1]-wall), r-wall, 5), lo[2]+ground, hi[2]+.01, mat))
    return a


def hole(col, row):
    """Middle of a hole; col 0 beside the lid, row 0 at the end away from the robot."""
    return (3.5-col)*PITCH, (row-5.5)*PITCH


@K.model
def tip_rack(lean=11.7):
    """Clear box 82 x 121 x 40 with a blue plate of 8 x 12 holes of 4.2 mm, and its lid, laid open: it hangs on the hinge at the box's edge and rests on the table with its far edge. x towards the lid."""
    clear, blue = K.material('pipette_frosted', (.93, .94, .96), .25, clear=.86), K.material('pipette_blue', (.02, .27, .80), .45)
    x, y = HALF
    box = _tray('box', (-x-.0015, -y-.0015, 0), (x+.0015, y+.0015, TOP+.0005), .0014, clear)
    plate = K.extrude('plate', K.rounded_rect((-x, -y), (x, y), .005, 5), TOP-.002, TOP, blue)
    K.cut(plate, K.group('holes', [K.move(K.extrude('h', K.circle(HOLE, 16), TOP-.01, TOP+.01, blue),
            (*hole(c, r), 0)) for c in range(8) for r in range(12)]))
    for s in (-1, 1):
        K.cut(plate, K.box('notch', (min(s*(x-.0025), s*(x+.01)), -.009, 0), (max(s*(x-.0025), s*(x+.01)), .009, .1), blue))
    turn = lambda ob: K.move(ob, (x+.0045, 0, TOP-.002), (0, lean, 0))
    lid = turn(_tray('lid', (0, -y-.0015, -.0220), (.0820, y+.0015, 0), .0014, clear))
    latch = turn(K.box('latch', (.0815, -.007, -.010), (.0850, .007, .004), clear, .0008, 2))
    straps = [K.box(f'strap_{k}', (x+.0008, k*.033-.012, TOP-.0035), (x+.0055, k*.033+.012, TOP-.0020), clear) for k in (-1, 1)]
    return [box, plate, lid, latch, *straps]


def _marble(path):
    """Brown and grey printed marble; the rails under the clear mat show through as stripes."""
    n = 2048
    y, x = np.mgrid[0:n, 0:n]
    a, b, c = T._noise(n, n, (7, 4), 41), T._noise(n, n, (12, 7), 42), T._noise(n, n, (40, 30), 43)
    rgb = T._mix([.62, .50, .36], [.63, .64, .68], np.clip(2.2*b-.6+.3*(c-.5), 0, 1))
    rgb = T._mix(rgb, np.broadcast_to([.62, .30, .14], rgb.shape), np.clip(3*(a-.62)+.6*(c-.5), 0, .85))
    rgb = T._mix(rgb, np.broadcast_to([.82, .80, .78], rgb.shape), np.clip(np.exp(-(np.abs(b-.55)*50)**1.1), 0, .7))
    stripe = .88+.12*np.clip(np.abs(((y/n*22) % 1)-.5)*8-1, -1, 1)
    return T._save(path, rgb*stripe[..., None])


@K.model
def marble_table(x0=-.35, x1=1.05, y0=-.6, y1=.6, ground=-.75):
    """A plain table under a shiny marbled mat. Top at z = 0."""
    top = K.box_uv(K.box('top', (x0, y0, -.03), (x1, y1, 0),
                         K.material('pipette_marble', rough=.22, image=_marble(K.TEX/'pipette_marble.jpg')), .002, 1), .62)
    leg = K.material('pipette_leg', (.6, .61, .62), .4, .6)
    return K.cut_up([top, *(K.box(f'leg_{i}', (x-.03, y-.03, ground), (x+.03, y+.03, -.0301),
                                  leg) for i, (x, y) in enumerate(((x0+.06, y0+.06), (x1-.06, y0+.06), (x0+.06, y1-.06), (x1-.06, y1-.06))))])


@K.model
def pipette_room(ground=-.75):
    """Plain walls and floor."""
    from models.room import ceiling, lamps
    wall, floor = K.material('pipette_wall', (.78, .78, .77), .85), K.material('pipette_floor', rough=.5, image=T.concrete(K.TEX/'concrete.jpg'))
    x0, x1, y0, y1, h = -2.2, 2.8, -2.4, 2.4, 2.0
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, y1+.2, ground), floor), 2.4),
             K.box('wall_0', (x0-.2, y0, ground), (x0, y1, h), wall),
             K.box('wall_1', (x1, y0, ground), (x1+.2, y1, h), wall),
             K.box('wall_2', (x0-.2, y0-.2, ground), (x1+.2, y0, h), wall),
             K.box('wall_3', (x0-.2, y1, ground), (x1+.2, y1+.2, h), wall),
             K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall)]
    return K.cut_up(parts)+lamps([(.4, -1.1), (.4, 1.1), (1.9, 0.), (-1.2, 0.)], h)


# ---- spring clamp and stone counter (DROID IRIS+226b9f35+2023-07-18-22h-34m-51s)
@K.model
def spring_clamp():
    """Small spring clamp, 58 mm long, two legs of 1 mm sheet steel on a rivet, handles and tips dipped in teal vinyl. Origin on the rivet, tips towards +x, the rivet along z; it opens in y.
    Handles 21 mm apart at their ends when it is shut (both room cameras, rays within 9 mm). Joint 'leg': angle 0 tips together, .58 handles together, 14 mm between the tips."""
    steel, teal = K.material('pipette_plated', (.74, .75, .77), .30, 1.), K.material('pipette_teal', (.0, .30, .34), .35)
    dark = K.material('pipette_spring', (.42, .43, .45), .35, 1.)

    def tongue(name, a, b, w, t, mat, r):
        """A flat bar from a to b (in xy), w wide along z, t thick, with rounded ends."""
        d = np.subtract(b, a)
        d = d/np.hypot(*d)
        a, d = np.subtract(a, .0004*d), np.subtract(b, a)+.0008*d
        ob = K.extrude(name, K.rounded_rect((0, -w/2), (float(np.hypot(*d)), w/2), r, 5), -t/2, t/2, mat, min(.0008, t*.3), 2, axes='xzy')
        return K.move(ob, (*map(float, a), 0), (0, 0, float(np.degrees(np.arctan2(d[1], d[0])))))

    def leg(name, side):
        line = [(-.0320, .0105), (-.0120, .0073), (.0020, .0052), (.0120, .0031), (.0240, .0015)]
        out = [tongue(f'{name}_bar_{i}', p, q, .0105-.0003*(i % 2), .0010, steel, .0004) for i, (p, q) in enumerate(zip(line, line[1:]))]
        z = (.0053, .0061) if side > 0 else (.0043, .0051)
        for s in (-1, 1):
            out.append(K.extrude(f'{name}_ear_{s}',
                                 [(-.0099, .00705), (-.0045, -.0028), (.0045, -.0028), (.0117, .0031), (.0021, .0053)],
                                 *sorted((s*z[0], s*z[1])), steel, .0001, 1))
        out.append(tongue(f'{name}_handle', (-.0335, .01074), (-.0140, .00762), .0120, .0034, teal, .0055))
        out.append(tongue(f'{name}_tip', (.0160, .00255), (.0250, .00140), .0112, .0027, teal, .0030))
        for ob in out:
            if side < 0:
                K.move(ob, rot=(180, 0, 0))
        return out
    pin = [K.extrude('rivet', K.circle(.0015, 12), -.0061, .0061, steel),
           K.extrude('head_0', K.circle(.0026, 14), -.0063, -.0058, steel),
           K.extrude('head_1', K.circle(.0026, 14), .0058, .0063, steel),
           K.revolve('coil', [(.0019, -.0040), (.0034, -.0040), (.0034, .0040), (.0019, .0040)], dark, 16)]
    return [*leg('a', 1), *pin, _one('leg', leg('b', -1))], {'leg': dict(joint='hinge', axis=[0., 0., -1.], limits=[0., .58], q0=0.)}


def _one(name, parts):
    """Several closed pieces of several materials as one part."""
    bm, mats = bmesh.new(), []
    for ob in parts:
        m, n = ob.data.materials[0], len(bm.faces)
        if m not in mats:
            mats.append(m)
        ob.data.transform(ob.matrix_world)
        bm.from_mesh(ob.data)
        bm.faces.ensure_lookup_table()
        for f in bm.faces[n:]:
            f.material_index = mats.index(m)
        bpy.data.objects.remove(ob)
    out = K._object(name, bm, mats[0])
    for m in mats[1:]:
        out.data.materials.append(m)
    return out


def _speckled_stone(path):
    """Pale grey granite with fine dark and brownish specks, 60 cm x 60 cm."""
    n = 1536
    a, b, c = T._noise(n, n, (9, 9), 51), T._noise(n, n, (90, 90), 52), T._noise(n, n, (210, 210), 53)
    rgb = T._mix([.60, .60, .55], [.72, .71, .67], np.clip(1.6*a-.3+.8*(c-.5), 0, 1))
    rgb = T._mix(rgb, np.broadcast_to([.36, .34, .31], rgb.shape), np.clip(9*(b-.66)+2*(c-.5), 0, .85))
    rgb = T._mix(rgb, np.broadcast_to([.24, .23, .22], rgb.shape), np.clip(12*(c-.72), 0, .9))
    return T._save(path, rgb)


@K.model
def stone_kitchen(ground=-.90, right=-1.7, left=1.5, deep=.585):
    """Stone counter along a stone wall, black stove to its left, maple cupboards above. Origin: the counter's front corner at the stove, on its top; x to the wall, y to the left."""
    stone = K.material('pipette_stone', rough=.28, image=_speckled_stone(K.TEX/'pipette_stone.jpg'))
    maple, black = K.material('pipette_maple', (.80, .62, .40), .45), K.material('pipette_black', (.02, .02, .022), .25)
    glass = K.material('pipette_dark', (.05, .05, .055), .5)
    top = K.box_uv(K.box('top', (0, right, -.032), (deep, -.002, 0), stone, .003, 2), .6)
    splash = K.box_uv(K.box('splash', (deep+.0005, right, -.032), (deep+.02, left, .50), stone), .6)
    parts = [top, splash, K.box('fronts', (.03, right, ground+.10), (deep, -.004, -.0325), maple),
             K.box('plinth', (.08, right, ground), (deep, -.004, ground+.0995), glass)]
    parts += [K.box(f'gap_{i}', (.0290, y-.0015, ground+.12), (.0305, y+.0015, -.04), glass) for i, y in enumerate(np.arange(-.45, right, -.45))]
    parts += [K.box('stove', (.0, .002, ground), (deep-.06, .76, -.002), black, .003, 1),
              K.box('stove_back', (deep-.0595, .002, ground), (deep-.001, .76, .20), black, .006, 2)]
    parts += [K.move(K.revolve(f'coil_{i}', [(r-.004, -.0015), (r+.004, -.0015), (r+.004, .009), (r-.004, .009)], glass, 32),
                     (x, y, 0)) for i, (x, y, r) in enumerate([(.16, .20, r) for r in (.03, .05, .07)]+[(.40, .56, r) for r in (.03, .05, .07, .09)])]
    parts += [K.box('left_counter', (0, .764, -.032), (deep, left, 0), stone), K.box('left_fronts', (.03, .764, ground), (deep, left, -.0325), maple)]
    parts += [K.box(f'cupboard_{i}', (deep-.31, a+.002, .50), (deep+.02, b-.002, 1.20), maple, .004,
                    1) for i, (a, b) in enumerate(((right, -1.25), (-1.25, -.80), (-.80, -.40), (-.40, 0.), (.76, left)))]
    parts += [K.box('hood', (deep-.42, .002, .62), (deep+.02, .758, .74), black, .004, 1),
              K.box('wall_above', (deep+.0205, right-.3, ground), (deep+.10, left+.2, 1.55), K.material('pipette_wall', (.78, .78, .77), .85))]
    return K.cut_up(parts)


@K.model
def clamp_bottles():
    """What stands along the wall: oil and vinegar bottles, a jar, a steel measuring cup and a bowl. Origin like the kitchen's."""
    def turned(name, prof, mat, x, y, n=28):
        return K.move(K.revolve(name, [(0, .0004), *prof, (0, prof[-1][1])], mat, n), (x, y, 0))
    green, brown = K.material('pipette_green', (.05, .09, .04), .12), K.material('pipette_brown', (.07, .04, .02), .12)
    oil, steel = K.material('pipette_oil', (.78, .70, .22), .15), K.material('pipette_steel', (.72, .73, .74), .25, 1.)
    label, blue = K.material('pipette_label', (.86, .85, .76), .6), K.material('pipette_cap', (.05, .16, .62), .4)
    gold, dark = K.material('pipette_gold', (.75, .58, .20), .35, 1.), K.material('pipette_dark', (.05, .05, .055), .5)
    out = []
    for i, (x, y, r, h, m, c) in enumerate(((.520, -.075, .048, .27, oil, blue), (.540, -.170, .031, .29, brown, dark),
            (.515, -.250, .038, .27, green, gold), (.545, -.335, .031, .31, green, dark),
            (.540, -.425, .032, .31, green, dark))):
        out += [turned(f'bottle_{i}', [(r-.003, .0004), (r, .004), (r, h*.55), (r*.8, h*.66), (.014, h*.78), (.013, h*.93)], m, x, y),
                turned(f'cap_{i}', [(.0155, .0004), (.0155, h*.10)], c, x, y)]
        K.move(out[-1], (0, 0, h*.92))
        out.append(K.move(K.revolve(f'label_{i}', [(r-.001, h*.15), (r+.0004, h*.15), (r+.0004, h*.45), (r-.001, h*.45)], label, 28), (x, y, 0)))
    ring = lambda name, r, h, w, m, x, y: turned(name, [(r*.75, .0004), (r, h*.4), (r, h), (r-w, h), (r-w, h*.4), (r*.75-w, .002)], m, x, y, 36)
    out += [ring('measure', .042, .070, .0015, steel, .490, -.640), ring('bowl', .066, .030, .0015, steel, .440, -.520),
            turned('jar', [(.022, .0004), (.024, .003), (.024, .085), (.020, .10), (.020, .115)], label, .455, -.100)]
    return out


# ---- pizza oven, peel and pizza (HD-EPIC P03-20240217-192543, 2579 to 2586 s)
@K.model
def pizza_oven(stone=.155, high=.123, lean=104.):
    """Red table pizza oven: baking stone 310 mm across in a steel ring, top 123 mm over the counter, black handle in front (+x). Origin on the counter under the middle of the stone.
    Joint 'lid': red dome with a black grip at each side, 0 shut, `lean` degrees wide open. On the black housing behind it two knobs, seen from the front left (y < 0) for the heat, fixed, and right for the time: joint 'timer',
    0 with its white mark to the front, minus is clockwise from above."""
    red, black = K.material('pipette_red', (.62, .03, .04), .30), K.material('pipette_black', (.02, .02, .022), .25)
    steel = K.material('pipette_steel', (.72, .73, .74), .25, 1.)
    clay, burnt = K.material('pipette_clay', (.82, .68, .52), .9), K.material('pipette_burnt', (.16, .13, .11), .9)
    glow = K.material('pipette_element', (.75, .10, .12), .5)
    parts = [K.revolve('stone', [(0, high-.018), (stone-.002, high-.018), (stone, high-.016), (stone, high-.0015), (stone-.0015, high), (0, high)], clay, 72),
             K.revolve('ring', [(stone+.0004, high-.022), (stone+.0030, high-.022), (stone+.0030, high-.002), (stone+.0004, high-.002)], steel, 72),
             K.revolve('pan', [(0, high-.050), (.100, high-.050), (stone-.004, high-.0225), (0, high-.0225)], red, 64),
             K.revolve('foot', [(0, .012), (.090, .012), (.105, high-.0505), (0, high-.0505)], red, 48),
             K.box('housing', (-.235, -.085, .012), (-.1605, .085, high+.030), black, .012, 3)]
    parts += [K.move(K.revolve(f'foot_{i}', [(0, .0002), (.012, .0002), (.012, .0118), (0, .0118)], black, 16),
                     (x, y, 0)) for i, (x, y) in enumerate(((.05, -.05), (.05, .05), (-.215, -.06), (-.215, .06)))]
    parts += [K.extrude('grip_low', K.oval(.1700, 0, .030, .024, .024, 2.6, 28), high-.075, high-.050, black, .006, 2),
              K.box('grip_neck', (.080, -.014, high-.070), (.145, .014, high-.0515), black, .002, 1)]
    parts += [K.extrude(f'burn_{i}', K.oval(x, y, a, b, b, 2.4, 20), high-.0004, high+.00015,
                        burnt) for i, (x, y, a, b) in enumerate(((.128, .015, .018, .032), (.03, .134, .026, .012), (.088, .088, .012, .010)))]
    shell = lambda up, dn: [(r, z+up) for r, z in up_side]+[(r, z-dn) for r, z in reversed(up_side)]
    up_side = [(0, .062), (.060, .059), (.110, .048), (.146, .026), (.1625, .0025)]
    lid = [K.revolve('dome', shell(.0022, 0), red, 72),
           K.revolve('inside', [(r*.985 if r else 0, z-.0004) for r, z in up_side]+[(r*.985 if r else 0, z-.0020) for r, z in reversed(up_side)], steel, 72),
           K.revolve('lip', [(.1570, 0), (.1660, 0), (.1660, .0024), (.1570, .0024)], steel, 72),
           K.revolve('element', [(.098, .036), (.105, .036), (.105, .043), (.098, .043)], glow, 48)]
    for k in (-1, 1):                                    # grips: 80 mm along the lid, 30 mm out, 14 mm thick
        lid += [K.extrude(f'grip_{k}', K.rounded_rect((-.040, min(k*.1665, k*.1965)), (.040, max(k*.1665, k*.1965)), .010, 5), .0030, .0170, black, .003, 2),
                K.box(f'root_{k}', (-.030, min(k*.150, k*.168), .0032), (.030, max(k*.150, k*.168), .0160), black)]
    for ob in lid:                                       # hinge at the housing's front edge
        K.move(ob, (.172, 0, 0))
    knob = lambda n: [K.revolve(n, [(0, 0), (.0150, 0), (.0140, .018), (.0125, .020), (0, .020)], black, 32),
                      K.box(n+'_mark', (.002, -.0012, .0196), (.0120, .0012, .0208), K.material('pipette_mark', (.9, .9, .9), .5))]
    lid, timer = _one('lid', lid), _one('timer', knob('time'))
    heat = [K.move(ob, (-.208, -.045, high+.0302)) for ob in knob('heat')]
    return [*parts, *heat, lid,
            timer], {'lid': K.hinged(lid, (-.176, 0, high+.004), (0., float(np.radians(lean))), 0., (0., -1., 0.)),
            'timer': K.hinged(timer, (-.208, .045, high+.0302), (-5.2, 0.), 0., (0., 0., 1.))}


@K.model
def pizza_peel(blade=.330, wide=.302, thick=.008, handle=.125):
    """Bamboo pizza peel: 302 mm wide, round front with a bevelled edge, shoulders that narrow to a handle 32 mm wide. Origin in the middle of the blade's under side; the handle points to +x."""
    wood = K.material('pipette_bamboo', rough=.5, image=T.wood(K.TEX/'pipette_bamboo.jpg'))
    r, x1 = wide/2, blade/2
    front = [(-x1+r-r*cos(a), r*sin(a)) for a in np.linspace(-pi/2, pi/2, 25)]     # from -y round the front to +y
    side = [(x1-.055, r-.002), (x1-.040, r-.010), (x1-.006, .042), (x1+.018, .018), (x1+.030, .016), (x1+handle-.012, .016), (x1+handle, .008)]
    line = front+side+[(x, -y) for x, y in side[::-1]]
    ob = K.extrude('peel', line[::-1], 0, thick, wood, .0015, 2)
    K.cut(ob, K.box('bevel', (-x1-.05, -.2, thick*.35), (-x1+.0001, .2, .05), wood))
    return [K.box_uv(ob, .5)]


@K.model
def pizza(r=.130, thick=.006, rim=.010):
    """Raw pizza, 260 mm across: pale dough with a thicker rim, tomato and white cheese inside. Only its shape at rest: the dough is to be soft. Origin in the middle of its under side."""
    dough, sauce = K.material('pipette_dough', (.90, .80, .60), .75), K.material('pipette_sauce', (.60, .05, .03), .35)
    a = K.revolve('dough',
                  [(0, 0), (r-.006, 0), (r-.001, .002), (r, .005), (r-.004, rim-.001), (r-.012, rim), (r-.026, thick+.001), (r-.036, thick), (0, thick)],
                  dough, 72)
    line = [((.086+.004*sin(5*t)+.003*sin(3*t+1))*cos(t), (.086+.004*sin(5*t)+.003*sin(3*t+1))*sin(t)) for t in np.linspace(0, 2*pi, 73)[:-1]]
    return [a, K.extrude('sauce', line, thick-.0005, thick+.0010, sauce, .0004, 1)]


@K.model
def pizza_topping(kind='egg'):
    """egg: a third of a boiled egg; cube: fried aubergine or potato, 17 mm; leaf: a dark piece of mushroom; cheese: a white crumb. Origin in the middle of the under side."""
    if kind == 'egg':
        white, yolk = K.material('pipette_white', (.95, .94, .90), .4), K.material('pipette_yolk', (.95, .62, .05), .5)
        a = K.extrude('white', K.oval(0, 0, .0215, .0150, .0150, 2., 28), 0, .010, white, .003, 3)
        return [a, K.extrude('yolk', K.oval(.003, 0, .0110, .0095, .0095, 2., 24), .0095, .0112, yolk, .0006, 2)]
    size, rgb = dict(cube=((.017, .015, .012), (.50, .34, .14)), leaf=((.030, .021, .007), (.10, .06, .04)),
                     cheese=((.024, .018, .008), (.93, .92, .88)))[kind]
    return [K.box(kind, (-size[0]/2, -size[1]/2, 0), (size[0]/2, size[1]/2, size[2]), K.material(f'pipette_{kind}', rgb, .7), .003, 2)]


@K.model
def pizza_kitchen(ground=-.90):
    """Corner of a white kitchen with oak counters. Origin like the oven's, on the counter; its front edge runs at x = .179 - .119 (y + .075); the second counter begins at y = .50 and runs to +x. Window at the left."""
    oak = K.material('pipette_oak', rough=.4, image=T.wood(K.TEX/'pipette_oak.jpg'))
    white, wall = K.material('pipette_front', (.86, .86, .87), .35), K.material('pipette_wall_p', (.86, .82, .79), .85)
    glass = K.material('pipette_night', (.02, .025, .04), .08)
    at = lambda x, y: (.179+x*.993-(y+.075)*.119, -.075+y*.993+x*.119)     # x in front of the edge, y along it
    turn = 6.83
    def slab(name, x0, x1, y0, y1, z0, z1, mat, r=.002):
        return K.move(K.box(name, (x0, y0, z0), (x1, y1, z1), mat, r, 1), (.179+.075*-.119, -.075, 0), (0, 0, turn))
    parts = [K.box_uv(slab('left', -.62, 0, -.44, 1.20, -.038, 0, oak), .6), K.box_uv(slab('right', .0004, 1.45, .584, 1.20, -.038, 0, oak), .6)]
    parts += [slab('left_front', -.62, -.03, -.42, 1.20, ground, -.0385, white), slab('right_front', -.0295, 1.43, .614, 1.20, ground, -.0385, white)]
    parts += [slab('dishwasher', -.0290, -.012, -.40, .19, ground+.10, -.05, white, .004),
              slab('back', -.72, -.6205, -1.6, 1.32, ground, 1.5, wall),
              slab('side', -.62, 1.8, 1.2005, 1.30, ground, 1.5, wall)]
    parts += [slab('window', -.6203, -.612, -.62, -.12, .02, 1.05, glass),
              slab('window_side', -.6203, -.590, -.12, -.06, -.0, 1.10, white),
              slab('window_top', -.6203, -.590, -.68, -.06, 1.05, 1.11, white)]
    return K.cut_up(parts)


@K.model
def pizza_things():
    """Around the oven: rice cooker, red kettle, red plate upside down, white bowl, grey container, a grey pizza cutter tray. Origin like the oven's."""
    def turned(name, prof, mat, x, y, n=40):
        return K.move(K.revolve(name, [(0, .0004), *prof, (0, prof[-1][1])], mat, n), (x, y, 0))
    steel, red = K.material('pipette_steel', (.72, .73, .74), .25, 1.), K.material('pipette_red', (.62, .03, .04), .30)
    black, white = K.material('pipette_black', (.02, .02, .022), .25), K.material('pipette_front', (.86, .86, .87), .35)
    grey, clear = K.material('pipette_grey', (.42, .44, .47), .5), K.material('pipette_box', (.45, .52, .62), .3)
    out = [turned('cooker', [(.112, .0004), (.118, .006), (.120, .150), (.120, .1505)], steel, -.335, .275),
           turned('cooker_ring', [(.124, .1510), (.128, .158), (.126, .196), (.110, .210)], black, -.335, .275),
           turned('cooker_lid', [(.108, .2105), (.100, .2160)], grey, -.335, .275)]
    for ob, z in ((out[1], .1510), (out[2], .2105)):
        for v in ob.data.vertices:
            v.co.z = max(v.co.z, z)
    out += [turned('kettle', [(.075, .0004), (.076, .02), (.062, .205), (.055, .215)], red, -.340, .480),
            K.box('kettle_grip', (-.268, .470, .05), (-.250, .490, .20), black, .005, 2)]
    out += [turned('plate', [(.108, .0004), (.110, .004), (.080, .022), (.050, .026)], red, -.045, .325),
            turned('bowl', [(.055, .0004), (.105, .070), (.110, .078), (.104, .078), (.053, .006)], white, -.20, .640)]
    out += [K.box('container', (-.36, -.46, .0004), (-.16, -.265, .13), clear, .015, 3),
            K.box('container_lid', (-.365, -.465, .1302), (-.155, -.260, .150), white, .008, 2)]
    return out


# ---- lens and camera (Nikon F bayonet; YouTube V4CDE-s6tSI, 104 to 126 s)
LUGS, TURN, PLAY = ((0., 26.), (126., 24.), (238., 28.)), 60., .10       # middle and half width of the lens's three lugs, degrees; how far it is turned to lock; mm of play at the radius
THROAT, WIDE, DEEP = 22.05, 23.65, 1.50                                  # mm: bore between the camera's lugs, bore in its cut-outs, how thick its lugs are


def _sector(name, a0, a1, section, mat):
    """A closed piece of a ring: section (r, z in mm, counter-clockwise) from angle a0 to a1 (degrees)."""
    n = max(2, round((a1-a0)/5))
    return K.loft(name, [[(r*cos(a)/1e3, r*sin(a)/1e3, z/1e3) for r, z in section] for a in np.radians(np.linspace(a0, a1, n+1))], mat)


@K.model
def lens():
    """Short tele lens with its front cap on, 70 mm across, 77 mm high, standing on its bayonet. z = 0: the face that comes to lie on the camera's ring. Three uneven lugs, a slot for the lock pin, a white dot at 30 degrees."""
    chrome, black, rubber, matt, white, blue = (K.material(*a) for a in (('pipette_chrome', (.66, .66, .65), .28, 1.),
            ('pipette_lens_black', (.030, .030, .033), .35), ('pipette_rubber', (.022, .022, .024), .75),
            ('pipette_cap_black', (.045, .045, .05), .5),
                                                                    ('pipette_dot', (.95, .95, .93), .5), ('pipette_sticker', (.05, .35, .80), .5)))
    m = lambda q: [(r/1e3, z/1e3) for r, z in q]
    b = THROAT-PLAY
    parts = [K.revolve('barrel', m([(19.6, -5.2), (b-.4, -5.2), (b, -4.8), (b, .2), (19.6, .2)]), chrome, 64)]
    for i, (c, w) in enumerate(LUGS):
        parts.append(_sector(f'lug_{i}', c-w, c+w,
                             [(b-.3, -3.1), (WIDE-PLAY-.3, -3.1), (WIDE-PLAY, -2.8), (WIDE-PLAY, -DEEP-.15), (b-.3, -DEEP-.15)],
                             chrome))
    plate = K.revolve('plate', m([(19.6, .0), (29.2, .0), (29.5, .3), (29.5, 2.5), (19.6, 2.5)]), chrome, 48)
    K.cut(plate, K.move(K.box('slot', (.0238, -.00145, -.001), (.0278, .00145, .0018), chrome), (0, 0, 0), (0, 0, SLOT)))
    parts.append(plate)
    parts += [K.revolve('ring', m([(19.6, 2.4), (30.5, 2.4), (31.5, 3.2), (31.5, 13.), (30.5, 14.), (19.6, 14.)]), black, 48),
              K.revolve('glass', m([(0, 1.0), (19.7, 1.0), (19.7, 14.), (0, 14.)]), matt, 64),
              K.revolve('body',
                        m([(0, 13.9), (32.5, 13.9), (35., 17.), (35., 40.), (34.4, 40.4), (34.4, 41.), (35., 41.4), (35., 68.), (34., 69.5), (0, 69.5)]),
                        rubber, 60),
              K.revolve('cap', m([(0, 69.4), (32.8, 69.4), (32.8, 75.6), (31.6, 76.8), (28., 76.8), (27.5, 76.2), (0, 76.2)]), matt, 48)]
    dot = K.move(K.extrude('dot', K.circle(.0013, 16), .0312, .0318, white), rot=(0, 90, 0))
    parts.append(K.move(dot, (0, 0, .0080), (0, 0, DOT)))
    parts.append(_sector('sticker', DOT+100, DOT+145, [(34.8, 19.), (35.15, 19.), (35.15, 31.), (34.8, 31.)], blue))
    parts.append(_sector('scale', DOT-12, DOT+12, [(34.8, 24.), (35.12, 24.), (35.12, 31.), (34.8, 31.)], K.material('pipette_scale', (.55, .56, .54), .15)))
    parts.append(K.box('mark', (-.011, -.0022, .0760), (.011, .0022, .07645), white, .0002, 1))
    return parts


SLOT, DOT = -25., 30.


@K.model
def black_camera(high=.060):
    """Black camera on its back, mount up. Origin on the table under the middle of the mount; y to the top of the camera (finder), the grip at -x. The mount's ring lies `high` over the table. `pin` is the lock: it slides down against its spring."""
    chrome, black, matt, white, dark = (K.material(*a) for a in (('pipette_chrome', (.66, .66, .65), .28, 1.),
            ('pipette_cam_black', (.035, .035, .038), .55), ('pipette_cam_grip', (.022, .022, .024), .8),
            ('pipette_dot', (.95, .95, .93), .5), ('pipette_mirror_box', (.012, .012, .013), .9)))
    h = high*1e3
    body = K.extrude('body', K.rounded_rect((-.0800, -.0560), (.0660, .0420), .012, 6), 0, .0510, black, .004, 2)
    boss = K.extrude('boss', K.circle(.0345, 72), .045, high-.0008, black, .001, 1)
    prism = K.loft('prism', [[(x*s, y0+(y1-y0)*t, z) for x, t in ((-.030, 0), (.030, 0), (.022, 1), (-.022, 1))] for s, y0, y1, z in ((1., .030, .062, .012),
            (1., .030, .061, .050), (.86, .032, .057, .0575))], black)
    grip = K.extrude('grip', K.rounded_rect((-.0800, -.0520), (-.0445, .0420), .011, 6), .010, .0690, matt, .006, 3)
    bore = lambda: K.extrude('bore', K.circle(.0244, 72), .0220, .2, dark)
    parts = [K.cut(ob, bore()) for ob in (body, boss)]+[prism, grip,
            K.extrude('mirror', K.circle(.0243, 48), .0205, .0235, K.material('pipette_mirror', (.30, .32, .35), .10, 1.))]
    m = lambda q: [(r/1e3, (z+h)/1e3) for r, z in q]
    parts.append(K.revolve('ring', m([(WIDE, -9.), (29.8, -9.), (29.8, -.3), (29.5, 0), (WIDE+.3, 0), (WIDE, -.3)]), chrome, 60))
    ends = [(c-w-1.5, c+w+1.5) for c, w in LUGS]         # the cut-outs: 1.5 degrees of play at both ends
    for i in range(3):
        a, b = ends[i][1], ends[(i+1) % 3][0]+(360 if i == 2 else 0)
        parts.append(_sector(f'camera_lug_{i}', a, b, [(THROAT, h-DEEP), (WIDE+.4, h-DEEP), (WIDE+.4, h), (THROAT+.3, h), (THROAT, h-.3)], chrome))
    parts.append(_sector('stop', LUGS[0][1]+TURN+.4, LUGS[0][1]+TURN+6, [(22.4, h-3.4), (WIDE+.4, h-3.4), (WIDE+.4, h-DEEP+.2), (22.4, h-DEEP+.2)], chrome))
    parts.append(K.move(K.extrude('dot', K.circle(.0013, 16), high-.0010, high-.0004, white), (.0322*cos(radians(DOT)), .0322*sin(radians(DOT)), 0)))
    parts += [K.revolve('dial', [(0, .015), (.0085, .015), (.0085, .046), (0, .046)], matt, 32),
              K.box('logo', (-.011, .040, .0573), (.011, .0445, .0581), white, .0002, 1),
              K.move(K.extrude('release', K.circle(.0040, 20), .050, .0535, matt, .0008, 1), (.040, -.020, 0))]
    K.move(parts[-3], (.052, .0435, 0))
    a = radians(SLOT+TURN)
    pin = K.revolve('pin', [(0, -.0040), (.00120, -.0040), (.00120, .0009), (.0009, .0013), (0, .0013)], chrome, 20)
    pin.location = .0258*cos(a), .0258*sin(a), high
    return [*parts, pin], dict(pin=dict(joint='slide', axis=[0., 0., -1.], limits=[0., .0014], q0=0.))


# ---- lever coffee machine with an E61 head, seen from below left (YouTube e31aP1w0jc0, 255 to 320 s)
@K.model
def e61_machine(rim=.230, tray=.095):
    """Chrome coffee machine for a kitchen: E61 brewing head whose lower rim is `rim` above the counter, drip tray `tray` high below it, two steam pipes. Origin on the counter under the middle of the head; the machine's front looks to -x.
    The head from below, heights over its rim: 0 to 6 mm a collar of 74 mm bore with two gaps for the coffee holder's lugs; 6 to 14 mm a chamber of 84 mm; from 14 to 20 mm the groove for the rubber ring, 56.6 to 72.8 mm across, its lips
    broken by .5 mm; inside it the shower screen, its face at 13.5 mm."""
    chrome, dark = K.material('pipette_chrome', (.80, .81, .82), .08, 1.), K.material('pipette_brass_dark', (.16, .13, .10), .45, .6)
    steel, black = K.material('pipette_brushed', (.66, .67, .68), .28, 1.), K.material('pipette_black', (.02, .02, .022), .25)
    n, up = 96, lambda prof: [(r, rim+z) for r, z in prof]
    bell = [(.0420, .0060), (.0420, .0140), (.0369, .0140), (.0364, .0145), (.0364, .0200), (.0283, .0200), (.0283, .0145),
            (.0278, .0140), (.0278, .0135), (.0010, .0135), (.0010, .0330), (.0300, .0330), (.0440, .0260), (.0480, .0120),
            (.0480, .0060)]
    parts = [K.revolve('bell', up(bell), chrome, n)]
    for i, a in enumerate((20., 200.)):                  # two pieces of collar, 130 degrees each; between them the gaps
        arc = [(r*cos(radians(b)), r*sin(radians(b))) for r, bs in ((.0480, np.linspace(a, a+130, 40)), (.0370, np.linspace(a+130, a, 40))) for b in bs]
        parts.append(K.extrude(f'collar_{i}', arc, rim, rim+.0059, chrome))
    parts += [K.move(K.revolve('screen', [(0, .0128), (.0262, .0128), (.0262, .0134), (0, .0134)], dark, 48), (0, 0, rim)),
              K.revolve('neck', up([(0, .0331), (.0230, .0331), (.0230, .0700), (0, .0700)]), chrome, 40)]
    parts += [K.move(K.revolve('body', [(0, -.045), (.024, -.045), (.030, -.030), (.030, .070), (0, .070)], chrome, 40), (0, 0, rim+.0975), (0, 90, 0)),           # the head's thick pipe to the machine
              K.move(K.revolve('valve', [(0, -.045), (.014, -.045), (.016, -.040), (.016, .040), (.014, .045), (0, .045)], chrome, 28),
                     (-.0615, 0, rim+.0975)),
              K.move(K.revolve('lever', [(0, 0), (.0045, 0), (.0045, .070), (.0095, .075), (.0110, .100), (.0080, .125), (0, .125)], black, 24),
                     (0, .0305, rim+.0975), (-75, 0, 0))]
    parts += [K.box('case', (.0705, -.150, .030), (.400, .150, .385), chrome, .006, 2),
              K.box('panel', (.0690, -.140, tray+.012), (.0702, .140, .375), steel),
              K.box('tray', (-.060, -.145, .020), (.0685, .145, tray-.004), chrome, .004, 2)]
    parts += [K.box(f'bar_{i}', (-.055, y-.002, tray-.0038), (.064, y+.002, tray), steel) for i, y in enumerate(np.linspace(-.135, .135, 28))]
    parts += [K.revolve(f'foot_{i}',
                        [(0, .0002), (.016, .0002), (.016, .0198 if x < .07 else .0298), (0, .0198 if x < .07 else .0298)],
                        black, 20) for i, (x, y) in enumerate(((-.03, -.11), (-.03, .11), (.36, -.11), (.36, .11)))]
    for ob, (x, y) in zip(parts[-4:], ((-.03, -.11), (-.03, .11), (.36, -.11), (.36, .11))):
        K.move(ob, (x, y, 0))
    for i, y in enumerate((-.118, .118)):                # steam and water pipe with their knobs
        line = [(.0685, y, rim+.105), (.030, y, rim+.100), (.012, y, rim+.080), (.004, y, rim+.020), (-.004, y*1.05, tray+.040)]
        parts += [K.sweep(f'pipe_{i}', line, K.circle(.0045, 14),
                          steel), K.move(K.revolve(f'knob_{i}', [(0, 0), (.018, 0), (.021, .006), (.021, .024), (.017, .030), (0, .030)], black, 24),
                          (.0685, y, rim+.128), (0, -90, 0))]
    parts += [K.move(K.revolve(f'gauge_{i}', [(0, 0), (.024, 0), (.024, .008), (0, .008)], m, 32), (.0685, y, .345),
                     (0, -90, 0)) for i, (y, m) in enumerate(((-.04, K.material('pipette_dial', (.9, .9, .88), .4)), (.04, black)))]
    return K.cut_up(parts)


@K.model
def grey_coffee_corner(ground=-.90):
    """Counter of grey steel with a white wall and a red cupboard to the left, as behind the machine in the film. Origin in its top."""
    steel, wall = K.material('pipette_counter_steel', (.56, .57, .58), .35, .8), K.material('pipette_wall', (.78, .78, .77), .85)
    red, front = K.material('pipette_red_door', (.55, .03, .03), .5), K.material('pipette_grey_front', (.45, .46, .47), .6)
    return K.cut_up([K.box('top', (-.25, -.90, -.035), (.47, .90, 0), steel, .003, 1),
                     K.box('front', (-.22, -.90, ground), (.47, .90, -.0355), front),
                     K.box('back', (.4705, -1.0, ground), (.57, 1.0, 1.1), wall),
                     K.box('red', (.16, .42, .0004), (.47, .72, .62), red, .004, 1)])
