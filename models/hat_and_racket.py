"""Models of sims that were dropped for the Franka alone and taken up again in things of a shoe rack (TRI), a bookcase and a clear case (WEIRD), a wire shelf with toy food (RAIL),
a milk carton (RAIL), a broccoli floret (IRIS). Taken from the builders of packages 3, 55, 79, 80 and 81, unchanged but for fewer points on the milk carton."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.rail import _floor


W, L, TOP, LOW, HOOP = .291, .800, .3185, .1440, .4110      # width, length, middle of the upper and lower rails, of the hoops, above the feet

@K.model
def tube_hanger(rgb=(.05, .60, .72), w=.410, h=.120, r=.0038, hook=.0215):
    """Plastic clothes hanger lying flat: the bar along x through the origin, the hook towards +y, the middle of the tube at z = 0."""
    m = K.material('rolltop_hanger_%02d%02d%02d' % tuple(round(99*c) for c in rgb), rgb, .30)
    a = w/2-.012
    lobe = [(a+.012*sin(t), .012-.012*cos(t)) for t in np.linspace(0, 2.62, 8)]
    arm = lobe+[(.120, .055), (.108, .055), (.098, .068), (.055, .088), (.016, h-.010), (0, h)]
    path = [(-x, y) for x, y in arm[::-1]]+arm
    path = [p for i, p in enumerate(path) if i == 0 or p != path[i-1]]
    ob = [K.sweep('hanger', [(x, y, 0) for x, y in path], K.circle(r, 12), m, up=(0, 0, 1))]
    neck = [(0, h-.008), (0, h+.022)]+[(hook-hook*cos(t), h+.030+hook*sin(t)) for t in np.linspace(0, 3.9, 14)]
    ob.append(K.sweep('hook', [(x, y, 0) for x, y in neck], K.circle(r, 12), m, up=(0, 0, 1)))
    ob.append(K.extrude('gusset', [(-.030, h-.0165), (.030, h-.0165), (.004, h+.004), (-.004, h+.004)], -.0012, .0012, m))
    return ob

@K.model
def straw_hat():
    """Straw hat standing on its brim, crown up; the origin is the middle of its underside."""
    straw = K.material('rolltop_straw', (.76, .62, .34), .9)
    h = K.revolve('hat', [(0, .106), (.040, .107), (.070, .100), (.080, .080), (.086, .024), (.094, .014), (.130, .012),
                          (.160, .024), (.163, .022), (.133, .0065), (.090, .0070), (.080, .018), (.074, .078),
                          (.064, .094), (0, .100)], straw, 56)
    return [h]

@K.model
def rack_things():
    """What lies on the rack behind the ball and is not touched, in the rack's frame: a black cap under a green cloth."""
    from models.lab_tableware import Heap
    black, green = K.material('rolltop_black', (.05, .05, .055), .4), K.material('rolltop_mint', (.30, .68, .45), .95)
    cap = K.loft('cap', [[(.150+a*cos(t), .625+b*sin(t), z) for t in np.linspace(0, 2*pi, 40, endpoint=False)] for a, b, z in ((.095, .080, 0),
            (.100, .085, .010), (.092, .078, .035), (.060, .050, .052), (.012, .010, .058))], black)
    cloth = K.move(Heap([(.02, .58), (.03, .66), (.12, .67), (.21, .62), (.23, .53), (.15, .50), (.06, .52)], (.12, .585), .022, 6, 4).mesh('mint', green),
                   (0, 0, .0582))
    return [K.move(p, (0, 0, TOP+.0030)) for p in (cap, cloth)]

@K.model
def hat_table_accessories():
    """What stands on the dining table on the second afternoon and is not touched, in the rack's frame."""
    from models.lab_tableware import Heap
    from models.rolltop_desk import _towel
    black, steel = K.material('rolltop_black', (.05, .05, .055), .4), K.material('rolltop_steel', (.62, .64, .66), .35, .6)
    green, paper = K.material('rolltop_tin', (.07, .45, .32), .5), K.material('rolltop_sheet', (.90, .92, .95), .8)
    white, red = K.material('rolltop_tub_lid', (.92, .92, .92), .5), K.material('rolltop_tub', (.62, .05, .07), .35)
    cream, dark = K.material('rolltop_oven', (.86, .85, .80), .35), K.material('rolltop_oven_glass', (.05, .035, .03), .2)
    towel = Heap([(.56, .52), (.60, .66), (.58, .80), (.70, .84), (.86, .82), (.84, .66), (.78, .50), (.66, .46)],
                 (.70, .65), .05, 4, 6).mesh('towel',
                 K.material('rolltop_towel', rough=.95, image=_towel(K.TEX/'rolltop_towel.jpg')))
    K.fit_uv(towel, (.5, .4), (.82, .72))
    d = -.0042
    parts = [K.move(towel, (0, 0, d)), K.move(K.box('packet', (-.12, -.022, 0), (.12, .022, .012), green, .004, 2), (.505, .690, d), (0, 0, 78))]
    parts += [K.box('paper_0', (.895, .53, d), (1.075, .83, d+.004), paper),
              K.box('paper_1', (1.095, .51, d), (1.19, .72, d+.004), paper),
              K.box('stapler', (.90, .60, d+.0042), (.95, .72, d+.030), black, .006, 2)]
    parts.append(K.move(K.revolve('mug', [(0, 0), (.036, 0), (.040, .085), (.036, .085), (.032, .005), (0, .005)], black, 32), (.590, .270, d)))
    parts += [K.move(K.revolve('tub', [(0, 0), (.055, 0), (.062, .080), (0, .080)], red, 36), (.700, .045, d)),
              K.move(K.revolve('tub_lid', [(0, .0802), (.066, .0802), (.066, .104), (0, .106)], white, 36), (.700, .045, d))]
    parts.append(K.move(K.revolve('lid', [(0, 0), (.022, 0), (.022, .010), (0, .010)], steel, 28), (.245, .400, .0004)))
    parts += [K.move(K.revolve(f'nut_{i}', [(0, 0), (.008, 0), (.008, .006), (0, .006)], steel, 6),
                     (x, y, .0004)) for i, (x, y) in enumerate(((.225, .310), (.245, .325), (.330, .350)))]
    oven = [K.box('oven', (1.02, -.12, d), (1.24, .28, .200), cream, .012, 3),
            K.box('oven_door', (1.014, -.015, .030), (1.0198, .260, .165), dark, .002, 1),
            K.sweep('oven_handle', [(1.005, 0, .173), (1.005, .245, .173)], K.circle(.007, 10), cream, up=(0, 0, 1))]
    return parts+oven+[K.move(K.revolve(f'oven_knob_{i}', [(0, 0), (.017, 0), (.014, .016), (0, .017)], cream, 20),
                              (1.0198, -.068, z), (0, -90, 0)) for i, z in enumerate((.052, .105, .160))]

@K.model
def green_tennis_ball(r=.0330):
    """Lime-green tennis ball with its white seam."""
    felt, seam = K.material('rolltop_ball', (.66, .80, .16), .9), K.material('rolltop_seam', (.78, .80, .62), .8)
    ob = K.revolve('ball', [(0, -r)]+[(r*cos(a), r*sin(a)) for a in np.linspace(-pi/2, pi/2, 41)[1:-1]]+[(0, r)], felt, 72)

    def on_seam(p, n):
        t = np.linspace(0, 2*pi, 160)
        c = np.stack([.75*np.cos(t)+.25*np.cos(3*t), .75*np.sin(t)-.25*np.sin(3*t), .866*np.sin(2*t)], 1)
        return np.linalg.norm(c/np.linalg.norm(c, axis=1)[:, None]-np.array(p)/r, axis=1).min() < .060
    return [K.paint(ob, seam, on_seam)]


@K.model
def clear_case(length=.172, width=.104, thick=.026):
    """Flat box of milky clear plastic with small compartments: x from the end that is taken (0) to the other, y across, z through it; a white label with an orange rim on the face at -z."""
    clear, rib = K.material('headphones_clear', (.62, .64, .66), .25), K.material('headphones_clear_rib', (.78, .80, .81), .3)
    paper, rim = K.material('headphones_label', (.86, .85, .82), .6), K.material('headphones_label_rim', (.82, .24, .05), .55)
    h, w, c = thick/2, width/2, .0022
    line = [(-w+c, -h), (w-c, -h), (w, -h+c), (w, h-c), (w-c, h), (-w+c, h), (-w, h-c), (-w, -h+c)]
    line = K.subdivide(line, .0052)
    xs = [0, *np.linspace(.005, .050, 10), *np.linspace(.0625, length, 10)]
    ob = K.loft('clear_case', [[(x, y, z) for y, z in line] for x in xs], clear)
    K.paint(ob, rib, lambda p, n: abs(n[0]) < .5 and abs(n[1]) > .5 and any(abs(p[0]-k*length/4) < .0075 for k in (1, 2, 3)))
    K.paint(ob, rim, lambda p, n: n[2] < -.9 and .045 < p[0] < .140 and abs(p[1]) < .037)
    K.paint(ob, paper, lambda p, n: n[2] < -.9 and .056 < p[0] < .128 and abs(p[1]) < .030)
    ob.name = 'clear_case'
    return [ob]

@K.model
def case_cradle(length=.172, width=.104, thick=.026):
    """What the clear case leans on in its bin, in the case's own frame: a second clear case under it and a red box at its lower edge. Fixed: only their places matter."""
    clear, red = K.material('headphones_clear_2', (.50, .52, .54), .3), K.material('headphones_red_box', (.55, .06, .05), .5)
    h, w = thick/2, width/2
    return [K.box('under', (.062, -w+.001, h+.0003), (length-.004, w-.022, h+.0220), clear, .002, 1),
            K.box('beside', (.066, -w-.0190, -.012), (length-.022, -w-.0003, h+.0100), red, .002, 1)]

@K.model
def bookcase(ground=-.74, h=2.0, light=10.):
    """Black bookcase in a robot lab: x goes into it from the front edge of its shelves, y to the left from its right cheek, z as in the arm's frame. The second shelf (top at .195) carries two rows of milky
    stacking bins one on the other, the top shelf (.5605) books and a bundle in blue tape, the ones below cartons. Round it a grey partition, a yellow rack, a long table with orange stools, dark walls."""
    M, B = K.material, K.box
    black, back = M('headphones_oak_black', (.050, .048, .048), .55), M('headphones_oak_deep', (.032, .031, .031), .7)
    bin_, tag = M('headphones_bin', (.50, .52, .58), .35), M('headphones_tag', (.86, .86, .85), .6)
    W, D, T = .862, .330, .0238
    parts = [B('cheek_r', (0, -.026, ground+.0002), (D+.012, -.0002, 1.32), black, .001, 1),
             B('cheek_l', (0, W+.0002, ground+.0002), (D+.012, W+.026, 1.32), black, .001, 1),
             B('back', (D, 0, ground+.0002), (D+.0118, W, 1.32), back)]
    tops = (-.535, -.170, .195, .5605, .926, 1.29)
    parts += [B(f'board_{i}', (0, 0, z-T), (D-.0002, W, z), black, .001, 1) for i, z in enumerate(tops)]

    def bin_at(name, x, y0, y1, z, deep=.276, label=None, high=.110):
        t = .0028
        p = [B(name+'_floor', (0, y0, z), (deep, y1, z+t), bin_),
             B(name+'_lip', (-.004, y0, z+.0002), (-.004+t, y1, z+.046), bin_, .0008, 1),
             B(name+'_back', (deep-t, y0+t+.0002, z+t+.0002), (deep, y1-t-.0002, z+high), bin_)]
        side = [(-.0010, z+t+.0002), (-.0010, z+.046), (.034, z+high), (deep, z+high), (deep, z+t+.0002)]
        p += [K.extrude(f'{name}_side_{k}', side, a, a+t, bin_, axes='xzy') for k, a in enumerate((y0, y1-t))]
        if label:
            p.append(B(name+'_tag', (-.0050, label[0], z+.010), (-.0041, label[1], z+.036), tag))
        return [K.move(q, (x, 0, 0)) for q in p]

    turn = lambda ps, x, y, a: [K.move(p, (x, y, 0), (0, 0, a)) for p in ps]
    lo, up = .1953, .3090
    parts += turn(bin_at('bin_a0', 0, 0, .264, lo), .062, .006, 5.2)+turn(bin_at('bin_a1', 0, 0, .264, up, label=(.088, .182)), .062, .006, 5.2)
    parts += bin_at('bin_b0', .040, .284, .546, lo, label=(.37, .45))+bin_at('bin_b1', .040, .284, .546,
                    up)+bin_at('bin_c0', .045, .556, .818, lo)+bin_at('bin_c1', .045, .556, .818, up, label=(.65, .73))
    # In the bins.
    white, blue = M('headphones_carton_white', (.70, .69, .66), .6), M('headphones_blue', (.03, .10, .42), .5)
    orange = M('headphones_orange_tool', (.80, .22, .03), .45)
    dark, straw = M('headphones_camera', (.018, .018, .020), .45), M('headphones_straw', (.62, .52, .22), .7)
    brown = M('headphones_board_brown', (.42, .27, .15), .85)
    parts += [B('staples', (.105, .150, lo+.004), (.165, .235, lo+.060), white, .001, 1),
              B('blue_box', (.100, .050, lo+.004), (.170, .115, lo+.055), blue, .001, 1),
              B('camera', (.225, .204, up+.004), (.268, .258, up+.088), dark, .006, 2),
              B('reel', (.06, .33, lo+.004), (.26, .50, lo+.040), M('headphones_steel', (.50, .51, .52), .3, .8), .004, 1),
              B('rod', (.050, .58, lo+.060), (.062, .80, lo+.072), orange, .002, 1),
              K.move(K.revolve('basket', [(0, .0004), (.055, .0004), (.078, .062), (.074, .062), (.052, .004), (0, .004)], straw, 32),
                     (.150, .400, up+.0032)), B('carton_b', (.180, .485, up+.0034), (.280, .538, up+.080), brown, .001, 1)]
    ring = [(.030, -.032), (.085, -.032), (.085, -.026), (.072, -.026), (.072, .026), (.085, .026), (.085, .032), (.030, .032)]
    parts.append(K.move(K.revolve('spool', ring+[ring[0]], M('headphones_spool', (.02, .16, .50), .45), 40), (.170, .690, up+.0890), (0, 90, 12)))
    # On the top shelf: the bundle in blue tape, books.
    z = tops[3]+.0003
    parts += [B('bundle', (.118, .262, z), (.300, .455, z+.170), M('headphones_paper', (.72, .71, .66), .8), .001, 1)]
    parts += [B(f'tape_{i}', (.1168, a, z+.001), (.1178, b, z+.169),
                M('headphones_tape_blue', (.03, .13, .60), .6)) for i, (a, b) in enumerate(((.2622, .300), (.400, .4548)))]
    cols = ((.62, .14, .03), (.05, .22, .20), (.10, .10, .11), (.30, .31, .32), (.06, .06, .07), (.45, .12, .04),
            (.08, .10, .09), (.03, .03, .03), (.50, .16, .05), (.40, .06, .03))
    y = .470
    for i, c in enumerate(cols):
        w = (.030, .024, .028, .022, .030, .032, .026, .030, .024, .040)[i]
        hh, d = (.215, .235, .240, .225, .230, .245, .215, .235, .225, .205)[i], (.17, .18, .20, .17, .19, .18, .16, .20, .18, .17)[i]
        parts.append(B(f'book_{i}', (.110, y, z), (.110+d, y+w, z+hh), M(f'headphones_book_{i}', c, .6), .001, 1))
        y += w+.0012
    # Below: cartons.
    z = tops[1]+.0003
    parts += [B('low_carton', (.02, .30, z), (.29, .60, z+.155), brown, .002, 1),
              B('low_dark', (.02, .03, z), (.30, .27, z+.110), M('headphones_foil', (.03, .03, .035), .3), .012, 2),
              B('low_tray', (.03, .64, z), (.28, .84, z+.105), dark, .002, 1),
              B('low_sheet', (.05, .66, z+.1052), (.26, .82, z+.112), M('headphones_circuits', (.05, .20, .26), .5)),
              B('low_2', (.03, .10, tops[0]+.0003), (.28, .75, tops[0]+.18), dark, .004, 1)]
    # The lab.
    rug, wall = M('headphones_carpet_grey', (.16, .165, .16), .95), M('headphones_wall_dark', (.10, .105, .11), .9)
    X0, X1, Y0, Y1, H = -2.6, 2.2, -4.6, 2.6, h
    parts += [B('floor', (X0-.1, Y0-.1, ground-.06), (X1+.1, Y1+.1, ground), rug),
              B('ceiling', (X0-.1, Y0-.1, H), (X1+.1, Y1+.1, H+.06), wall),
              B('wall_n', (X1, Y0-.1, ground+.0002), (X1+.1, Y1+.1, H-.0002), M('headphones_wall_bright', (.66, .67, .67), .9)),
              B('wall_s', (X0-.1, Y0-.1, ground+.0002), (X0, Y1+.1, H-.0002), wall),
              B('wall_e', (X0+.0002, Y0-.1, ground+.0002), (X1-.0002, Y0, H-.0002), wall),
              B('wall_w', (X0+.0002, Y1, ground+.0002), (X1-.0002, Y1+.1, H-.0002), wall)]
    lamp = M('headphones_lab_lamp', (1., .985, .96), .5, emit=light)
    parts += [B(f'lamp_{i}', (x-.6, y-.12, H-.04), (x+.6, y+.12, H-.0004),
                lamp) for i, (x, y) in enumerate(((-.7, .6), (-.7, -.8), (.9, -1.6), (-.7, -2.4), (.9, -3.2)))]
    panel, oak = M('headphones_partition', (.60, .61, .61), .7), M('headphones_bench_oak', (.62, .43, .24), .5)
    frame, seat = M('headphones_stool', (.72, .10, .03), .4), M('headphones_seat', (.70, .50, .26), .5)
    parts += [B('partition', (.62, -1.60, ground+.0002), (.66, -.42, .33), panel, .003, 1),
              B('desk', (.02, -1.55, -.065), (.60, -.62, -.030), oak, .003, 1),
              B('desk_leg_a', (.05, -.70, ground+.0002), (.10, -.65, -.0652), black),
              B('desk_leg_b', (.50, -.70, ground+.0002), (.55, -.65, -.0652), black),
              B('speaker_a', (.36, -.86, -.0298), (.46, -.77, .115), dark, .006, 1),
              B('speaker_b', (.40, -1.02, -.0298), (.50, -.93, .110), dark, .006, 1),
              B('green_pack', (.14, -.98, -.0298), (.30, -.72, -.004), M('headphones_green_pack', (.02, .42, .16), .4), .008, 2),
              B('penbox', (.44, -.74, -.0298), (.52, -.67, .060), M('headphones_blue_tub', (.02, .08, .45), .4), .004, 1),
              B('carton_c', (.50, -.75+.09, -.0298), (.58, -.63+.0, .100), white, .002, 1)]
    parts += [B('bench', (-1.30, -4.2, -.02), (-.62, -2.0, .02), oak, .003, 1)]+[B(f'bench_leg_{i}', (x, y, ground+.0002),
                (x+.05, y+.05, -.0202),
                black) for i, (x, y) in enumerate(((-1.28, -4.15), (-.70, -4.15), (-1.28, -2.06), (-.70, -2.06)))]
    for i, (x, y) in enumerate(((-.42, -2.3), (-.42, -2.9), (-.42, -3.5))):
        parts += [K.move(K.revolve(f'stool_{i}', [(0, -.022), (.150, -.022), (.158, -.010), (.150, 0), (0, 0)], seat, 32), (x, y, -.14))]
        parts += [K.sweep(f'stool_leg_{i}{k}', [(x+.10*a, y+.10*b, -.1624), (x+.17*a, y+.17*b, ground+.0004)],
                          K.circle(.013, 8), frame,
                          (1, 0, 0) if a*b else (0, 0, 1)) for k, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    yellow, wire = M('headphones_yellow', (.72, .60, .02), .45), M('headphones_wire', (.42, .43, .44), .35, .7)
    parts += [B(f'rack_{i}', (-.05, W+.14, z-.02), (.40, W+1.15, z), wire) for i, z in enumerate((-.60, -.25, .10, .45, .80))]
    parts += [K.sweep(f'rack_post_{i}', [(x, y, ground+.0004), (x, y, 1.3)], K.circle(.012, 10), wire,
                      (1, 0, 0)) for i, (x, y) in enumerate(((-.065, W+.125), (-.065, W+1.165), (.415, W+.125), (.415, W+1.165)))]
    parts += [B(f'crate_{i}{j}', (-.03, W+.16+.33*j, z+.0003), (.36, W+.46+.33*j, z+.17),
                (yellow, yellow, frame)[(i+j) % 3], .010,
                1) for i, z in enumerate((-.60, -.25, .10, .45, .80)) for j in range(3)]
    return K.cut_up(parts)


@K.model
def chrome_wire_shelf(pitch=.01988, first=-46, last=19, half=.273, under=(-.218, -.116, .116, .218), posts=(.398, -.934),
                      dense=(-.32, .24), lower=-.46, ground=-.7580, top=1.2):
    """Shelf of thin chrome wires. Local x: across, the way the upper wires run, 0 = the middle truss; local y: along, a wire every `pitch`; z = 0 is the wires' upper side.
    The wires have points every 8 mm between y = dense, where things lie on them. A second, coarser shelf at `lower`, four posts."""
    chrome, r = K.material('milk_chrome', (.50, .51, .53), .32, .75), .0021
    y0, y1 = pitch*first-.012, pitch*last+.012
    parts = []
    for k in range(first, last+1):
        y = k*pitch
        n = int(2*half/.008) if dense[0] < y < dense[1] else 2
        parts.append(K.sweep(f'wire_{k-first}', [(x, y, -r) for x in np.linspace(-half, half, n)], K.circle(r, 8), chrome, (0, 0, 1)))
    rod = lambda name, a, b, s=.0024: K.sweep(name, [a, b], K.circle(s, 8), chrome,
            (0, 0, 1) if abs(b[2]-a[2]) < .5*np.linalg.norm(np.subtract(b, a)) else (1, 0, 0))
    for i, x in enumerate(under):
        parts.append(rod(f'under_{i}', (x, y0, -2*r-.0021), (x, y1, -2*r-.0021), .0022))
    for i, x in enumerate((-half, 0, half)):                      # trusses: two rods and a zigzag between them
        a, b = -2*r-.0025, -.0335
        parts += [rod(f'truss_{i}_a', (x, y0, a), (x, y1, a)), rod(f'truss_{i}_b', (x, y0, b), (x, y1, b))]
        ys = np.linspace(y0+.02, y1-.02, 33)
        for j, (p, q) in enumerate(zip(ys, ys[1:])):
            parts.append(rod(f'zig_{i}_{j}', (x, p, a if j % 2 else b), (x, q, b if j % 2 else a), .0016))
    for i, y in enumerate((y0, y1)):
        parts += [rod(f'end_{i}_a', (-half, y, -2*r-.0025), (half, y, -2*r-.0025)), rod(f'end_{i}_b', (-half, y, -.0335), (half, y, -.0335))]
    for i, (x, y) in enumerate((x, y) for x in (-.245, .245) for y in posts):
        parts.append(K.move(K.revolve(f'post_{i}', [(0, ground), (.0127, ground), (.0127, top), (0, top)], chrome, 16), (x, y, 0)))
        parts.append(K.move(K.revolve(f'collar_{i}', [(0, -.040), (.0165, -.040), (.0150, -.001), (0, -.001)], chrome, 16), (x, y, 0)))
    for k in range(first, last+1, 2):
        parts.append(rod(f'low_{k-first}', (-half, k*pitch, lower-r), (half, k*pitch, lower-r), r))
    for i, x in enumerate((-half, -.12, .12, half)):
        parts.append(rod(f'low_under_{i}', (x, y0, lower-2*r-.003), (x, y1, lower-2*r-.003), .003))
    return parts

@K.model
def soft_cube(a=.0703, b=.0757, h=.0741):
    """Child's cloth cube on z = 0: blue lid with a fish, green side with cupcakes (-x), purple side with a bus (+y), red (-y), yellow."""
    col = lambda n, c: K.material('milk_cloth_'+n, c, .9)
    blue, green, red = col('blue', (.035, .075, .52)), col('green', (.27, .50, .055)), col('red', (.62, .045, .02))
    purple, yellow = col('purple', (.16, .075, .24)), col('yellow', (.80, .60, .05))
    dark, orange, white, sky = col('brown', (.10, .045, .025)), col('orange', (.85, .27, .03)), col('white', (.80, .80, .76)), col('sky', (.07, .30, .42))
    lime = col('lime', (.36, .62, .06))
    body = K.box('cube', (-a/2, -b/2, 0), (a/2, b/2, h), green, .005, 2)
    K.paint(body, blue, lambda c, n: n.z > .75 or n.z > .3 and c.z > h-.004)
    K.paint(body, red, lambda c, n: n.y < -.75)
    K.paint(body, purple, lambda c, n: n.y > .75)
    K.paint(body, yellow, lambda c, n: n.x > .75)
    parts = [body]
    for i, (y, z) in enumerate(((-.022, .056), (.006, .057), (-.031, .036), (-.006, .037), (.020, .036), (-.020, .016), (.010, .017))):
        q = lambda pts: [(y+u, z+v) for u, v in pts]
        parts += [K.extrude(f'cake_{i}', q([(-.0035, -.003), (.0035, -.003), (.0050, .0005), (-.0050, .0005)]), -a/2-.0005, -a/2-.0001, orange, axes='yzx'),
                  K.extrude(f'top_{i}', q([(-.0052, .0007), (.0052, .0007), (.0030, .0040), (0, .0075), (-.0030, .0040)]),
                            -a/2-.0005, -a/2-.0001, dark, axes='yzx')]
    y = b/2
    parts += [K.box('bus', (-.026, y+.0001, .012), (.026, y+.0004, .058), yellow),
              K.box('bus_window', (-.022, y+.0005, .034), (.022, y+.0008, .054), sky),
              K.box('bus_band', (-.026, y+.0005, .026), (.026, y+.0008, .032), white),
              K.extrude('wheel', [(.010+.010*cos(t), .014+.010*sin(t)) for t in np.linspace(0, 2*pi, 20, endpoint=False)], y+.0010, y+.0013, red, axes='xzy')]
    parts += [K.extrude(f'stripe_{i}', [(u, .026), (u+.004, .026), (u+.008, .032), (u+.004, .032)], y+.0010, y+.0012, dark,
                        axes='xzy') for i, u in enumerate(np.arange(-.025, .014, .009))]
    parts += [K.extrude(f'face_{i}',
                        [(u+.0075*cos(t), .043+.0075*sin(t)) for t in np.linspace(0, 2*pi, 16, endpoint=False)], y+.0010,
                        y+.0013, orange, axes='xzy') for i, u in enumerate((-.010, .009))]
    z = h+.0002
    fish = [(-.004, .024), (-.006, .008), (-.013, .012), (-.010, .002), (-.013, -.006), (-.004, -.004), (.004, -.012),
            (.010, -.004), (.011, .008), (.005, .017), (.006, .025)]
    parts += [K.extrude('fish', fish, z, z+.0004, orange),
              K.extrude('fish_head', [(.0005+.0095*cos(t), -.0165+.0075*sin(t)) for t in np.linspace(0, 2*pi, 20, endpoint=False)], z+.0005, z+.0009, lime)]
    return parts

@K.model
def peach_bowl(r=.0590, foot=.0325, height=.0564, wall=.0030):
    """Child's bowl of peach silicone with two flat ears along +-x a little under its rim, on z = 0."""
    peach = K.material('milk_peach', (.80, .40, .235), .55)
    wide = lambda z: foot+(r-foot)*(z/height)**.48
    rise = np.linspace(.0010, height-.0008, 9)
    bowl = K.revolve('bowl', [(0, 0), (foot-.002, 0)]+[(wide(z), z) for z in rise]+[(r-.0012, height),
                              (r-wall, height-.0008)]+[(wide(z)-wall, z) for z in rise[-2:1:-1]]+[(foot-.004, .0045),
                              (0, .0040)], peach, 56)
    parts = [bowl]
    for s in (1, -1):
        out = [(s*.0550, -.0230), (s*.0730, -.0190), (s*.0790, -.0100), (s*.0790, .0100), (s*.0730, .0190), (s*.0550, .0230)]
        parts.append(K.extrude(f'ear{s}', out if s > 0 else out[::-1], height-.0125, height-.0075, peach, .0015, 2))
    return parts

@K.model
def green_lime(a=.0368, b=.0321, rgb=(.02, .56, .27)):
    """Large green plastic toy lime lying along x on z = 0, a blunt tip at -x."""
    skin, loops = K.material('milk_lime', rgb, .42), []
    for t in np.linspace(.12, pi-.12, 21):
        u = cos(t)
        w = b*sin(t)*(1 if u > 0 else 1+.10*u*u)+(.0045 if t > pi-.3 else 0)
        loops.append([(a*u, w*cos(q), b+w*sin(q)) for q in np.linspace(0, 2*pi, 40, endpoint=False)])
    return [K.loft('lime', loops, skin)]

@K.model
def fruit_slice(w=.0293, h=.0340, t=.023):
    """Half a round slice of toy fruit standing on its cut: white faces towards +-y, orange skin around."""
    white, orange = K.material('milk_flesh', (.80, .76, .70), .7), K.material('milk_rind', (.95, .30, .01), .5)
    arc = [(w*cos(q), h*sin(q)) for q in np.linspace(0, pi, 25)]
    ob = K.extrude('slice', arc, -t/2, t/2, white, .0015, 2, axes='xzy')
    return [K.paint(ob, orange, lambda c, n: abs(n.y) < .8 and c.z > .004)]

@K.model
def carton_open(size=(.362, .280, .222), wall=.004):
    """Open cardboard box full of black and white odds and ends, its corner over the origin, on z = 0, reaching to +x and -y."""
    a, b, h = size
    card, black = K.material('milk_card', (.40, .27, .15), .85), K.material('milk_black_things', (.02, .02, .022), .6)
    white, grey = K.material('milk_white_things', (.75, .75, .74), .6), K.material('milk_grey_things', (.20, .21, .23), .6)
    w = wall
    parts = [K.box('bottom', (0, -b, 0), (a, 0, w), card), K.box('side_0', (0, -b, w+.0001), (w, 0, h), card),
             K.box('side_1', (a-w, -b, w+.0001), (a, 0, h), card),
             K.box('side_2', (w+.0001, -w, w+.0001), (a-w-.0001, 0, h), card), K.box('side_3', (w+.0001, -b, w+.0001), (a-w-.0001, -b+w, h), card)]
    parts.append(K.box('filling', (w+.001, -b+w+.001, w+.001), (a-w-.001, -w-.001, h-.03), black))
    rng = np.random.default_rng(4)
    for i in range(9):
        x, y, s = .03+rng.random()*(a-.14), -.04-rng.random()*(b-.13), .03+.05*rng.random()
        parts.append(K.move(K.box(f'odd_{i}', (0, 0, 0), (.09, .035, .02+s), (black, white, grey, black)[i % 4], .004, 1),
                            (x, y-.02, h-.0295+.0004*i), (0, 0, 0)))
    return parts

@K.model
def hat_white_corner(ground=-.842, h=1.95):
    """White panel walls ahead (x = 1.80) and at the right (y = -1.07), the lab with dark things and a concrete pillar at the left, grey bins behind the shelf, and boxes with toys on the shelf's lower level. x and y are the arm's."""
    floor = K.material('lab_floor', rough=.35, image=_floor(K.TEX/'lab_floor.jpg'))
    wall, seam = K.material('milk_white_panel', (.72, .74, .75), .6), K.material('milk_seam', (.02, .02, .022), .7)
    dark, sky = K.material('lab_dark', (.045, .045, .052), .7), K.material('window_bright', (.80, .92, 1.), .3, emit=2.0)
    pillar, lamp = K.material('pillar', (.42, .40, .37), .85), K.material('panel_light', (1., .98, .95), .5, emit=8.)
    white = K.material('lab_wall', (.70, .71, .72), .8)
    x0, x1, y0, y1, X, Y, g = -2.4, 4.2, -1.07, 4.2, 1.80, .52, ground+.0002
    room = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor, 1.6, 0),
            K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), white),
            K.box('wall_back', (x0-.1, y0, g), (x0, y1, h-.0002), white),
            K.box('wall_left', (x0-.1, y1, g), (x1+.1, y1+.1, h-.0002), dark),
            K.box('wall_lab', (x1, Y, g), (x1+.1, y1-.0002, h-.0002), dark),
            K.box('wall_right', (x0-.1, y0-.1, g), (X+.1, y0-.0082, h-.0002), seam), K.box('wall_far', (X+.0082, y0, g), (X+.12, Y, h-.0002), seam)]
    for i, (a, b) in enumerate(((-1.07, -.452), (-.446, -.126), (-.120, .519))):
        room.append(K.box(f'panel_{i}', (X, a, g+.01), (X+.008, b, h-.001), wall, .001, 1))
    for i, (a, b) in enumerate(((-2.3, -.6), (-.594, .306), (.312, 1.204), (1.21, 1.795))):
        room.append(K.box(f'panel_r{i}', (a, y0-.008, g+.01), (b, y0, h-.001), wall, .001, 1))
    room += [K.box('pillar', (2.0, 1.58, g), (2.7, 2.3, h-.0002), pillar, .01, 1)]
    room += [K.box(f'window_{i}', (x1-.02, y, .10), (x1-.0002, y+.80, 1.5), sky) for i, y in enumerate((.75, 1.65, 2.55, 3.35))]
    room += [K.box(f'lamp_{i}', (x-.3, y-.3, h-.02), (x+.3, y+.3, h-.0002), lamp, .004,
                   1) for i, (x, y) in enumerate(((.9, .0), (-.6, .8), (-.6, -.5), (.9, 1.8), (2.6, 2.8)))]
    parts = K.cut_up(room)
    bin_, red = K.material('milk_bin', (.10, .11, .125), .6), K.material('milk_red_things', (.70, .05, .02), .5)
    tub, black = K.material('milk_clear_tub', (.62, .63, .66), .4), K.material('milk_black_things', (.02, .02, .022), .6)
    cream, orange = K.material('milk_cream', (.72, .68, .55), .6), K.material('milk_orange_card', (.85, .20, .02), .6)
    blue, wood = K.material('milk_navy', (.03, .035, .16), .6), K.material('milk_crate', (.62, .48, .31), .6)
    parts += [K.box('bin_low', (1.20, -.85, g), (1.72, -.20, -.32), bin_, .02, 2),
              K.box('bin', (1.22, -.82, -.3198), (1.70, -.24, .02), bin_, .02, 2),
              K.box('tub', (1.26, -.78, .0202), (1.68, -.28, .10), tub, .015, 2),
              K.box('red_thing', (1.36, -.62, .1002), (1.58, -.36, .19), red, .02, 2)]
    lay = -.5436                                                  # the lower shelf's upper side
    parts += [K.box('lidded_0', (.62, -.36, lay), (1.02, -.10, lay+.09), cream, .015, 2),
              K.box('lidded_1', (.62, -.70, lay), (1.02, -.40, lay+.10), blue, .015, 2),
              K.box('orange_card', (.63, -.33, lay+.0902), (.75, -.17, lay+.13), orange, .003, 1),
              K.box('house', (.80, -.36, lay+.0902), (.98, -.20, lay+.20), cream, .004, 1),
              K.extrude('roof', [(.79, lay+.2002), (.99, lay+.2002), (.89, lay+.25)], -.37, -.19, red, .002, 1, axes='xzy')]
    parts += [K.box(f'rainbow_{i}', (.72+.032*i, .23, lay), (.7515+.032*i, .33,
            lay+.10-.006*abs(i-3)), K.material(f'milk_rainbow_{i}', c, .5), .003, 1) for i, c in enumerate(((.35, .02, .03),
            (.65, .03, .02), (.80, .15, .01), (.80, .42, .02), (.25, .45, .05), (.02, .28, .20), (.02, .20, .28)))]
    parts += [K.box('oven_toy', (.10, .72, g), (.46, .84, -.02), tub, .06, 4),
              K.box('crate', (.45, 1.25, g), (.95, 1.75, .05), wood, .004, 1),
              K.box('crate_drawer', (.50, 1.2398, -.25), (.90, 1.2498, -.03), red, .003, 1),
              K.box('desk', (1.2, 2.5, -.14), (3.2, 3.3, -.10), white, .003, 1),
              K.box('desk_foot', (1.4, 2.8, g), (3.0, 2.86, -.1402), dark),
              K.box('screen_0', (1.35, 2.75, .02), (1.95, 2.79, .38), black, .004, 1),
              K.box('screen_1', (2.15, 2.75, .02), (2.75, 2.79, .38), black, .004, 1),
              K.box('screen_foot_0', (1.6, 2.70, -.0998), (1.7, 2.84, .0198), black), K.box('screen_foot_1', (2.4, 2.70, -.0998), (2.5, 2.84, .0198), black)]
    return parts

@K.model
def corn_cob(length=.0940, r=.0170, rows=14, kernels=22, deep=.0010, rgb=(.90, .80, .03)):
    """Toy corn cob with straight sides, blunt round ends and `rows` rows of `kernels` rounded kernels. Lies on z = 0 along x."""
    skin = K.material('milk_corn_skin', rgb, .42)
    loops, n = [], 4*kernels
    for k in range(n+1):
        u = -.985*cos(pi*k/n) if k in (0, n) else -1+2*k/n
        w = r*(1-abs(u)**4.5)**.5*(1-.05*u) if abs(u) < 1 else 0
        along = .5+.5*cos(2*pi*(k/4+.5))                 # 0 between two kernels, 1 on top of one
        loops.append([(.5*length*u, (w-dent)*cos(q), r+(w-dent)*sin(q)) for q in np.linspace(0, 2*pi, 5*rows, endpoint=False)
                      for dent in [min(deep, .15*w)*(1-min(1, 1.35*along)*min(1, 1.35*(.5+.5*cos(rows*q))))]])
    return [K.loft('corn', loops, skin)]


def _milk_print(path):
    """The four sides of the carton beside each other: on the left the one with the cow, on the right the one with the name; each .040 m wide and .080 m high."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (1024, 1024), (226, 226, 224))
    d, blue = ImageDraw.Draw(im), (12, 98, 188)
    d.rectangle([0, 0, 1024, 75], fill=blue)                                    # from the roof down: blue, pale stripe, blue, white field, blue
    d.rectangle([0, 170, 1024, 350], fill=blue)
    d.rectangle([0, 366, 1024, 374], fill=blue)
    d.rectangle([0, 770, 1024, 778], fill=blue)
    d.rectangle([0, 800, 1024, 1010], fill=blue)
    d.ellipse([110, 420, 470, 900], fill=(232, 230, 224), outline=(60, 90, 130), width=9)
    d.ellipse([230, 520, 330, 640], fill=(24, 22, 26))
    d.ellipse([330, 530, 420, 740],
              fill=(24, 22, 26))
    d.ellipse([255, 545, 345, 700], fill=(240, 238, 232))
    d.ellipse([170, 640, 330, 780], fill=(198, 96, 92))
    d.ellipse([215, 570, 250, 620],
              fill=(20, 20, 24))
    d.ellipse([240, 760, 340, 830], fill=(170, 110, 60))
    d.ellipse([610, 80, 930, 250], fill=(230, 224, 214))
    d.rectangle([660, 130, 880, 195],
              fill=(170, 70, 40))
    d.rectangle([700, 145, 800, 180], fill=(210, 170, 60))
    d.text((680, 480), 'fresh', fill=(40, 110, 200), font=ImageFont.load_default(120), anchor='mm')
    d.text((770, 610), 'MILK', fill=(20, 90, 190), font=ImageFont.load_default(175), anchor='mm', stroke_width=6, stroke_fill=(20, 90, 190))
    im.save(path)
    return path

@K.model
def hat_milk(w=.0380, d=.0370, h=.0755, top=.1055, fin=.0060):
    """Toy milk carton with a gabled roof, blue and white, a cow on its two sides under the slopes (+x, -x), the name on the two under the gables. Stands on z = 0, its ridge runs along y.
    w is its width along the ridge, d across. The upper half of the sides, where the jaws hold them, has points every 8 mm (the jaws themselves have more); every 5 all over was more contacts than the solver takes."""
    printed, white = K.material('milk_print', rough=.42, image=_milk_print(K.TEX/'toy_table_milk_print.png')), K.material('milk_white', (.88, .88, .87), .45)
    a, b, n, t = d/2, w/2, 4, .0012

    def ring(x, z):
        """Counterclockwise from above, upright edges rounded as on the toy."""
        q, e = min(.0026, .8*x), []
        for cx, cy, turn in ((x-q, b-q, 0), (-x+q, b-q, 90), (-x+q, -b+q, 180), (x-q, -b+q, 270)):
            e.append([(cx+q*cos(radians(turn+k*30)), cy+q*sin(radians(turn+k*30))) for k in range(4)])
        out = []
        for i in range(4):
            p, q = e[i][-1], e[(i+1) % 4][0]
            out += e[i]+[(p[0]+(q[0]-p[0])*k/n, p[1]+(q[1]-p[1])*k/n) for k in range(1, n)]
        return [(u, v, z) for u, v in out]
    loops = [ring(a, z) for z in np.r_[0, .012, .024, np.linspace(.036, h, 6)]]+[ring(a+(t-a)*k/5, h+(top-fin-h)*k/5) for k in range(1, 6)]+[ring(t, top)]
    ob = K.loft('milk', loops, white)
    K.paint(ob, printed, lambda c, q: 0 < c.z < h and abs(q.z) < .2)
    uv, me = ob.data.uv_layers.new(name='UVMap').data, ob.data
    for f in me.polygons:
        q = f.normal
        for i in f.loop_indices:
            p = me.vertices[me.loops[i].vertex_index].co
            cow = abs(q.x) > abs(q.y)
            u = (p.y*np.sign(q.x)/w if cow else -p.x*np.sign(q.y)/d)+.5
            uv[i].uv = .5*(min(max(u, .002), .998)+(0 if cow else 1)), min(max(p.z/h, .001), .999)
    return [ob]

@K.model
def broccoli(neck=.0133, crown=.0315, length=.062, lean=22.):
    """A floret of cooked broccoli lying along +x: the cut end of the stem at x = 0, the crown towards +x. neck: radius where jaws hold it, 16 to 38 mm from the cut end; crown: radius of the head;
    lean: the head's end is cut flat so that the floret stands on its head with the stem leaning by so many degrees. The axis lies crown above z = 0."""
    stem, green = K.material('colander_broccoli_stem', (.34, .50, .16), .6), K.material('colander_broccoli_head', (.13, .27, .06), .9)
    s = [(0, .0088), (.0015, .0100), (.006, .0108), (.011, .0115), (.016, .0122), (.021, neck-.0006), (.026, neck-.0003),
         (.031, neck), (.034, neck+.0004), (.038, neck+.0020), (.041, .0195), (.044, .0230)]
    n, z, slope = 24, crown, sin(radians(lean))/cos(radians(lean))
    ob = K.loft('floret',
                [[(x, r*cos(a)*(1+.03*cos(5*a)*(x > .012)), z+r*sin(a)*(1+.03*cos(5*a)*(x > .012))) for a in 2*pi*np.arange(n)/n] for x, r in s],
                stem)
    loops = []
    for x, r in ((.0370, .0140), (.0382, .0215), (.0405, .0280), (.0440, crown-.0012), (.0480, crown), (.0530, crown-.0005),
                 (.0580, crown-.0030), (.0630, crown-.0085), (.0670, crown-.0150), (.0690, crown-.0220), (.0695, .0040)):
        ring = [(r*cos(a)*(1+.045*sin(6*a+260*x)*(r > .015)), r*sin(a)*(1+.045*sin(6*a+260*x)*(r > .015)),
                 x+.0012*sin(5*a+300*x)) for a in 2*pi*np.arange(36)/36]
        loops.append([(min(u, length+slope*w), v, z+w) for v, w, u in ring])
    K.join(ob, K.loft('head', loops, green))
    return [ob]
