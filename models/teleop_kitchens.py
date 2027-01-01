"""The wooden play kitchen of DROID recordings (ILIAD 7ae1bcff, 18 May 2023), and what stands in it."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


# The wooden play kitchen. x runs along its front to the right, y into the wall, z up; its place is the one of recording 11h-16m-51s, seen from the arm.

def _notes(path, w=440, h=560):
    """Blackboard label: white frame, NOTES:, four broken lines."""
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (w*2, h*2), (236, 236, 234))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([44, 44, w*2-44, h*2-44], 60, fill=(16, 17, 26))
    strokes = {'N': [(0, 1, 0, 0), (0, 0, 1, 1), (1, 1, 1, 0)],
               'O': [(0, .1, 0, .9), (0, .9, .2, 1), (.2, 1, .8, 1), (.8, 1, 1, .9), (1, .9, 1, .1), (1, .1, .8, 0), (.8, 0, .2, 0), (.2, 0, 0, .1)],
               'T': [(0, 0, 1, 0), (.5, 0, .5, 1)],
               'E': [(0, 0, 0, 1), (0, 0, 1, 0), (0, .5, .8, .5), (0, 1, 1, 1)], 'S': [(1, 0, 0, 0), (0, 0, 0, .5), (0, .5, 1, .5), (1, .5, 1, 1), (1, 1, 0, 1)], ':': [(.4, .3, .4, .4), (.4, .8, .4, .9)]}
    for i, c in enumerate('NOTES:'):
        for a, b, e, f in strokes[c]:
            x, y = 110+i*68, 170
            d.line([x+a*48, y+b*78, x+e*48, y+f*78], fill=(238, 238, 236), width=13)
    for k in range(4):
        for j in range(13):
            d.rectangle([100+j*52, 420+k*170, 100+j*52+34, 427+k*170], fill=(232, 232, 230))
    im.resize((w, h), Image.LANCZOS).save(path, quality=94)
    return path


def _tiles(path, w=1200, h=420):
    """Printed splash: narrow grey bricks, light joints."""
    from PIL import Image, ImageDraw
    im, r = Image.new('RGB', (w, h), (222, 220, 222)), np.random.default_rng(81)
    d = ImageDraw.Draw(im)
    bw, bh = 78, 26
    for j in range(h//bh+1):
        for i in range(-1, w//bw+1):
            g = int(r.choice([130, 150, 172, 186, 196]))
            x = i*bw+(j % 2)*bw//2
            d.rectangle([x+2, j*bh+2, x+bw-3, j*bh+bh-3], fill=(g, g-3, g+3))
    im.save(path, quality=93)
    return path


def _bow(name, x, z, mat, y=.4975, out=.0240, half=.0465, w=.0089, t=.0033, step=.0035):
    """Upright plastic handle on a front at y: two round feet and a strap between them, a little arched, `out` from the front in its middle, 2 w wide, 2 t thick, a mesh point every `step`."""
    line = [np.array([out-.0085*(u/half)**2-(.004*max(0., abs(u)/half-.86)/.14), u]) for u in np.linspace(-half, half, round(2*half/step)+1)]
    ring = K.subdivide(K.rounded_rect((-w, -t), (w, t), .0030, 4), step)
    ob = K.sweep(name, [(x, y-a, z+b) for a, b in line], ring, mat, (1, 0, 0))
    for s in (-1, 1):
        foot = K.move(K.revolve('foot', [(0, 0), (.0055, 0), (.0050, .010), (.0050, out-.0085), (0, out-.0085)], mat, 20), (0, 0, 0), (90, 0, 0))
        K.join(ob, K.move(foot, (x, y, z+s*(half-.0082))))
    return ob


@K.model
def toy_stove_kitchen(open_door=True, sink='pans', stove=False):
    """Wooden play kitchen on an oak bench: a black tower with two grey fridge doors on the left, a white counter with a sink and four painted stove plates, an oven, a hutch with a microwave.
    `door`: the upper fridge door, hinged at its left edge, 0 shut. open_door False: it is a fixed part. sink: what lies in it, 'pans', 'bowl' or 'steel' (a steel bowl with a green bar).
    stove: the four plates as the wrist camera sees them from above (): bigger, further forward and apart as in a square. False: as measured first, from the room cameras."""
    black, grey = K.material('toy_black', (.075, .068, .068), .45), K.material('toy_grey', (.79, .78, .77), .5)
    white = K.material('toy_white', (.93, .93, .94), .35)
    blue, slate = K.material('toy_blue', (.55, .59, .67), .4), K.material('toy_slate', (.40, .45, .52), .5)
    chrome = K.material('toy_hinge', (.66, .67, .68), .35, .5)
    red, wood, brown = K.material('toy_red', (.86, .16, .06), .4), K.material('toy_wood', (.80, .62, .40), .6), K.material('toy_brown', (.42, .33, .27), .6)
    f, B, t = .4975, .8556, .012
    L, R, T1, E = -.372, -.057, .4385, .541               # the tower's sides, its top, the kitchen's right end
    e = .0002
    parts = [K.box('tower_l', (L, f, -.410), (L+t, B-t, T1-t-e), black, .0008, 1), K.box('tower_r', (R-t, f, -.410), (R, B-t, T1-t-e), black, .0008, 1),
             K.box('back', (L, B-t+e, -.410), (E, B, T1-t-e), black), K.box('tower_top', (L-.001, f-.004, T1-t), (R+.001, B, T1), black, .001, 2),
             K.box('shelf_mid', (L+t+e, f+.014, .130), (R-t-e, B-t-e, .142), black), K.box('shelf_up', (L+t+e, f+.10, .280), (R-t-e, B-t-e, .290), black),
             K.box('plinth', (L+t+e, f+.004, -.410), (R-t-e, f+.016, -.362), black)]
    # Lower door with its ice dispenser.
    low = K.box('door_low', (-.357, .4935, -.357), (-.078, .5055, .141), grey, .0012, 2)
    parts += [low, _bow('bow_low', -.0985, .015, blue, .4933)]
    parts.append(K.extrude('ice',
                           [(-.292, -.100), (-.165, -.100), (-.165, .088), (-.195, .104), (-.228, .109), (-.262, .104), (-.292, .088)],
                           .4875, .4933, blue, .0015, 2, axes='xzy'))
    parts += [K.box('ice_dark', (-.280, .4868, -.085), (-.177, .4873, .010), slate),
              K.box('ice_nose', (-.285, .470, .012), (-.172, .4868, .050), blue, .004, 2),
              K.box('ice_button', (-.240, .4655, .050), (-.217, .4866, .066), red, .003, 2),
              K.box('ice_print', (-.252, .4866, .070), (-.205, .4873, .094), white)]
    # Counter with sink, apron, knobs, stove.
    zc, front = .0765, .4585
    out = [(R+e, front), (.560, front), (.583, .464), (.594, .478), (.597, .495), (.597, .640), (.590, .672), (.572, .6875),
           (.5412, .6885), (.5412, .690), (.5288, .690), (.5288, B-t-e), (R+e, B-t-e)]
    top = K.extrude('counter', out, zc-.016, zc, white, .003, 2)
    x0, x1, y0, y1 = -.007, .240, .487, .690
    K.cut(top, K.extrude('hole', K.rounded_rect((x0, y0), (x1, y1), .020, 6), 0, .2, white))
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((x0+d, y0+d), (x1-d, y1-d), max(.008, .020-d*.4), 6)]
    parts += [top, K.loft('basin', [ring(.019, zc-.0572), ring(.0032, zc-.018), ring(.0008, zc-.0165),
                                    ring(.0006, zc+.0012), ring(.0065, zc+.0016), ring(.0072, zc-.004),
                                    ring(.021, zc-.0545)], blue)]
    parts.append(K.box('apron', (R+e, front+.004, -.018), (E-.012-e, front+.016, zc-.0162), white, .001, 1))
    for i, x in enumerate((.287, .353, .420, .487)):
        k = K.join(K.revolve('knob', [(0, 0), (.0205, 0), (.0205, .004), (.0185, .006), (0, .006)], blue, 32),
                   K.box('grip', (-.0075, -.0195, .003), (.0075, .0195, .021), blue, .003, 2))
        parts.append(K.move(K.move(k, (0, 0, 0), (90, 0, (0)),), (x, front+.0038, .028)))
        parts += [K.box(f'tick_{i}_{j}', (x+.028*cos(a)-.0022, front+.0032, .028+.028*sin(a)-.0022),
                        (x+.028*cos(a)+.0022, front+.0038, .028+.028*sin(a)+.0022),
                        black) for j, a in enumerate(np.linspace(-.3, pi+.3, 7))]
        parts[-8].name = f'knob_{i}'
    lo, hi, places, wide = ((.254, .470), (.512, .732), ((.3165, .5350), (.4485, .5350), (.3165, .6625), (.4485, .6625)),
                            1.13) if stove else ((.262, .499), (.510, .745),
                            ((.3165, .5685), (.4545, .5685), (.3165, .678), (.4545, .678)), 1.)
    parts.append(K.extrude('stove', K.rounded_rect(lo, hi, .016, 6), zc+e, zc+.0010, slate))
    for i, (x, y) in enumerate(places):
        disc = lambda n, r0, r1, z, m: K.move(K.revolve(n,
                [(r0, z), (r1, z), (r1, z+.0004), (r0, z+.0004)] if r0 else [(0, z), (r1, z), (r1, z+.0004), (0, z+.0004)],
                m, 48), (x, y, zc))
        parts += [disc(f'plate_{i}', 0, .0520*wide, .0012, white), disc(f'plate_in_{i}', 0, .0375*wide, .0018, slate)]
        parts += [disc(f'coil_{i}_{j}', r*wide, r*wide+.0032, .0024, black) for j, r in enumerate((.0065, .0145, .0225, .0305))]
    parts.append(K.box('slot', (.520, .531, zc+e), (.573, .5335, zc+.0006), black))
    # Under the counter: open bay, oven.
    parts += [K.box('bay_r', (.244, f+.004, -.410), (.2558, B-t-e, zc-.0162), black),
              K.box('side_r', (E-.012, f-.002, -.410), (E, B-t-e, zc-.0162), black),
              K.box('foot', (R+e, f+.004, -.410), (.2438, f+.016, -.362), black),
              K.box('foot_r', (.256, f+.004, -.410), (E-.0122, f+.016, -.362), black),
              K.box('bay_floor', (R+e, f+.0162, -.374), (.2438, B-t-e, -.362), black),
              K.box('bay_box', (.10, .70, -.3618), (.20, .82, -.12), brown),
              K.box('oven_in', (.258, f+.0162, -.350), (.526, B-t-.01, -.340), black)]
    oven = K.box('oven', (.2565, f-.004, -.352), (.5275, f+.008, -.022), grey, .0012, 2)
    K.cut(oven, K.box('window', (.312, f-.02, -.295), (.472, f+.02, -.095), grey))
    parts += [oven] + [K.box(f'slat_{i}', (.3122, f+.0005, z), (.4718, f+.0055, z+.018),
                             wood if i % 2 else white) for i, z in enumerate(np.linspace(-.290, -.1175, 7))]
    parts.append(K.box('oven_dark', (.306, f+.0085, -.300), (.478, f+.012, -.090), brown))
    parts.append(K.sweep('oven_bow', K.smooth([(.335, f-.0042, -.052), (.338, f-.020, -.054), (.352, f-.032, -.057),
            (.392, f-.036, -.060), (.432, f-.032, -.057), (.446, f-.020, -.054),
            (.449, f-.0042, -.052)], 6), K.rounded_rect((-.0075, -.005), (.0075, .005), .003, 3), blue, (0, 0, 1)))
    parts.append(K.box('oven_hinge', (.508, f-.007, -.0215), (.5275, f-.0042, -.004), chrome))
    # Hutch: splash, spatula, tap, microwave, open shelf.
    splash = K.box('splash', (R+e, B-t-.003, zc+e), (E-.012-e, B-t-e, .2598), K.material('toy_tiles', rough=.55, image=_tiles(K.TEX/'toy_tiles.jpg')))
    K.fit_uv(splash, (R, zc), (E-.012, .26), (0, 2))
    parts.append(splash)
    h0 = .640
    parts += [K.box('board_r', (E-.0118, .6902, zc+e), (E, B-t-e, T1-t-e), black, .0008, 1),
              K.box('hutch_floor', (R+e, h0, .260), (E-.012-e, B-t-e, .272), black, .0008, 1),
              K.box('hutch_top', (R+.0012, h0-.003, T1-t), (E+.001, B, T1), black, .001, 2),
              K.box('hutch_mid', (.205, h0+.002, .2722), (.217, B-t-e, T1-t-e), black)]
    micro = K.box('micro', (R+.004, h0-.004, .2725), (.2045, h0+.008, T1-t-.003), grey, .001, 1)
    parts += [micro, K.box('micro_frame', (-.040, h0-.0052, .296), (.085, h0-.0042, .404), black),
              K.box('micro_glass', (-.028, h0-.0060, .308), (.073, h0-.0054, .392), slate),
              K.box('micro_keys', (.105, h0-.0052, .300), (.143, h0-.0042, .408), black),
              K.box('micro_print', (.108, h0-.0060, .380), (.140, h0-.0054, .400), white), _bow('micro_bow', .176, .350, blue, h0-.0042, .024, .040)]
    parts += [K.box('spatula', (.448, B-t-.009, .150), (.456, B-t-.0034, .245), wood, .001, 1),
              K.box('spatula_blade', (.434, B-t-.009, .098), (.470, B-t-.0034, .1498), wood, .002, 2)]
    tx, ty = .085, .742
    parts.append(K.box('tap_foot', (tx-.055, ty-.018, zc+e), (tx+.055, ty+.018, zc+.022), blue, .004, 2))
    parts.append(K.sweep('tap', K.smooth([(tx, ty, zc+.0222), (tx, ty, zc+.08), (tx, ty, zc+.125),
            (tx-.004, ty-.012, zc+.150), (tx-.012, ty-.036, zc+.160), (tx-.020, ty-.060, zc+.150),
            (tx-.023, ty-.070, zc+.125), (tx-.023, ty-.070, zc+.110)], 6), K.circle(.0085, 16), blue, (1, 0, 0)))
    for n, x, m in (('tap_blue', tx-.036, K.material('toy_tap_blue', (.05, .32, .85), .4)), ('tap_red', tx+.036, red)):
        parts.append(K.join(K.move(K.revolve(n, [(0, 0), (.0065, 0), (.0065, .030), (0, .030)], m, 20),
                                   (x, ty, zc+.0222)), K.join(K.box('a', (x-.0165, ty-.0045, zc+.040), (x+.0165, ty+.0045, zc+.050), m, .002, 2),
                                   K.box('b', (x-.0045, ty-.0165, zc+.0402), (x+.0045, ty+.0165, zc+.0498), m, .002, 2))))
    # What stands in it.
    cup = lambda n, x, y, z, r, h, m, w=.0025: K.move(K.revolve(n, [(0, 0), (r*.8, 0), (r, h), (r-w, h), (r*.8-w, w), (0, w)], m, 40), (x, y, z))
    if sink == 'pans':
        steel = K.material('toy_pan', (.36, .37, .39), .35, .6)
        parts += [K.move(cup('pan_a', 0, 0, 0, .070, .032, steel), (.062, .600, .061), (0, 52, 10)),
                  K.move(cup('pan_b', 0, 0, 0, .068, .030, K.material('toy_lid', (.23, .06, .06), .15)), (.150, .585, .0245), (0, 0, 0))]
        for n, x, m in (('salt_a', .300, red), ('salt_b', .435, K.material('toy_cap', (.10, .50, .78), .4))):
            parts += [K.move(K.revolve(n, [(0, 0), (.018, 0), (.0195, .003), (.0175, .040), (.0135, .052), (0, .052)], white, 32), (x, .705, .2722)),
                      K.move(K.revolve(n+'_cap', [(0, .0522), (.0135, .0522), (.0135, .066), (.010, .072), (0, .073)], m, 32), (x, .705, .2722))]
    elif sink == 'steel':
        parts += [cup('bowl', .165, .600, .0222, .050, .030, K.material('toy_steel', (.62, .62, .60), .25,
                .9)), K.move(K.box('bar', (-.030, -.011, 0), (.030, .011, .020),
                K.material('toy_green', (.02, .50, .22), .45), .002, 1), (.158, .585, .0530), (0, 0, 20))]
    else:
        parts += [cup('bowl', .165, .600, .0222, .046, .036, red),
                  cup('glass', .30, .70, .2722, .024, .075, K.material('toy_glass', (.60, .62, .64), .1)),
                  cup('mug', .365, .70, .2722, .024, .040, white)]
    if not open_door:
        parts.append(K.box('door_shut', (-.357, f, .152), (-.078, f+t, T1-t-.004), grey, .0012, 2))
        parts += [_bow('bow_shut', -.1050, .3255, blue, f-.0002)]
    for i, z in enumerate((-.350, .118)):
        parts.append(K.box(f'plate_low_{i}', (-.359, .4895, z), (-.322, .4930, z+.020), chrome, .001, 1))
    # The oak bench it stands on and the room.
    oak, wall = K.material('toy_bench', (.74, .52, .28), .45), K.material('toy_wall', (.86, .87, .88), .8)
    floor_m, metal = K.material('toy_floor', (.30, .30, .31), .8), K.material('toy_metal', (.62, .63, .60), .5)
    card = K.material('toy_card', (.72, .55, .36), .8)
    g = -.86
    parts += [K.box('bench', (-.42, .300, -.4402), (.86, .90, -.4102), oak, .004, 2)]+[K.box(f'bench_leg_{i}', (x, y, g+e),
                    (x+.05, y+.05, -.4404),
                    oak) for i, (x, y) in enumerate(((-.40, .32), (.79, .32), (-.40, .83), (.79, .83)))]
    parts += [K.box('wall_back', (-3.0, 1.02, g), (2.0, 1.08, 1.7), wall),
              K.box('wall_l', (-3.06, -2.6, g), (-3.0002, 1.0798, 1.7), wall),
              K.box('wall_r', (2.0002, -2.6, g), (2.06, 1.0798, 1.7), wall),
              K.box('wall_front', (-3.0, -2.66, g), (2.0, -2.6002, 1.7), wall),
              K.box('floor', (-3.0, -2.6, g-.05), (2.0, 1.0198, g-e), floor_m), K.box('ceiling', (-3.0, -2.6, 1.7002), (2.0, 1.0198, 1.75), wall)]
    parts += [K.box('locker', (1.02, -.75, g+e), (1.48, .62, .18), metal, .004, 1)]+[K.box(f'locker_{i}', (1.0145, y, -.60),
                    (1.0198, y+.25, .06), black) for i, y in enumerate((-.62, -.02, .30))]
    parts += [K.box('side_table', (-1.25, .42, -.215), (-.48, 1.0, -.19), oak, .003, 1),
              K.box('side_leg', (-.92, .68, g+e), (-.86, .74, -.2152), metal),
              K.box('carton', (-1.20, .52, -.1898), (-.52, .98, .215), card, .003, 1)]
    lamp = K.material('toy_lamp', (1., .98, .95), .5, emit=13.)
    parts += [K.box(f'lamp_{i}', (x-.6, y-.15, 1.688), (x+.6, y+.15, 1.7), lamp) for i, (x, y) in enumerate(((.1, -.25), (.1, -1.5), (-1.7, -.6)))]
    parts = K.cut_up(parts, .25)
    note = K.box('note', (-.281, f-.0012, .213), (-.153, f-.0002, .373), K.material('toy_notes', rough=.5, image=_notes(K.TEX/'toy_notes.jpg')))
    K.fit_uv(note, (-.281, .213), (-.153, .373), (0, 2))
    if not open_door:
        return parts+[note, K.box('plate_up', (-.357, f-.0045, .402), (-.322, f-.0002, .4215), chrome, .001, 1)]
    door = K.box('door', (-.357, f, .152), (-.078, f+t, T1-t-.004), grey, .0012, 2)
    a, b = K.box('plate_up', (-.357, f-.0045, .402), (-.322, f-.0002, .4215), chrome, .001, 1), _bow('bow', -.1050, .3255, blue, f-.0002)
    for ob in (note, a, b):
        ob.name = 'door_'+ob.name
    door = K.gather('door', [door, note, a, b])
    door.location = (-.355, f, 0)
    door.data.transform(K.Matrix.Translation((.355, -f, 0)))
    return parts+[door], dict(door=dict(joint='hinge', axis=[0., 0., -1.], limits=[0., radians(110)], q0=0.))


@K.model
def pressure_cooker(size=.643):
    """Grey toy pressure cooker with a lid and a long black handle towards -x; at size 1 its pot is 168 mm wide."""
    r, height = .084, .118
    grey, black = K.material('cooker_grey', (.62, .63, .67), .4), K.material('cooker_black', (.05, .05, .055), .35)
    h = height
    pot = K.revolve('pot', [(0, 0), (r-.012, 0), (r-.004, .003), (r, .010), (r, h-.006), (r+.0035, h-.005), (r+.0035, h), (0, h)], grey, 72)
    lid = K.revolve('lid', [(0, h+.0002), (r+.0045, h+.0002), (r+.0045, h+.0065), (r-.004, h+.011), (.050, h+.019), (.020, h+.022), (0, h+.022)], grey, 72)
    ring = lambda x, w, a, b: [(x, y, z) for y, z in K.rounded_rect((-w, a), (w, b), .007, 4)]
    low = K.loft('handle_low', [ring(-r+.004, .017, h-.052, h-.010), ring(-r-.030, .016, h-.040, h-.010),
                                ring(-r-.060, .015, h-.030, h-.0105), ring(-r-.150, .017, h-.034, h-.0105),
                                ring(-r-.162, .012, h-.030, h-.014)], black)
    high = K.loft('handle_high', [ring(-r+.060, .015, h+.0225, h+.036), ring(-r+.020, .016, h+.0225, h+.036),
                                  ring(-r-.010, .016, h-.0098, h+.031), ring(-r-.060, .016, h-.0098, h+.016),
                                  ring(-r-.150, .017, h-.0098, h+.015), ring(-r-.162, .012, h-.006, h+.010)], black)
    parts = [K.join(pot, low), K.join(lid, high)]
    for p in parts:
        p.data.transform(K.Matrix.Scale(size, 4))
    return parts
