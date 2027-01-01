"""Things of build (DROID: ILIAD sbd7d2c6 of 7 May, PennPAL, WEIRD). Names start with cutlery_."""
from math import cos, pi, sin

import numpy as np

from models import kit as K


def _tan(path):
    """Yellow chipboard: fine grain of no direction."""
    from models.textures import _noise, _save, _mix
    n = 768
    f = .55*_noise(n, n, (150, 150), 4)+.45*_noise(n, n, (24, 24), 9)
    f = (f-f.min())/(f.max()-f.min())
    _save(path, _mix(np.array((.60, .46, .17)), np.array((.72, .575, .24)), f))
    return path


@K.model
def bench_room(ground=-.70, h=1.75):
    """Yellow workbench with a white cloth over its right half, seen from the arm: x away from it, y to the left, the corner nearest to the arm on the left is the origin, z = 0 the top.
    Behind the far end a black curtain, to the left an orange sofa, to the right the lab."""
    tan = K.material('cutlery_bench', rough=.5, image=_tan(K.TEX/'cutlery_bench.png'))
    cloth, leg = K.material('cutlery_cloth', (.86, .86, .85), .85), K.material('cutlery_leg', (.42, .43, .45), .5, .4)
    black, floor = K.material('cutlery_curtain', (.055, .057, .065), .95), K.material('cutlery_floor', (.085, .088, .095), .9)
    wall, white = K.material('cutlery_wall', (.70, .71, .72), .85), K.material('cutlery_white', (.80, .81, .82), .6)
    orange, foot = K.material('cutlery_sofa', (.60, .29, .002), .95), K.material('cutlery_sofa_foot', (.05, .05, .05), .5)
    green, lamp = K.material('cutlery_tape', (.05, .52, .20), .6), K.material('cutlery_lamp', (1., .98, .95), .5, emit=14.)
    L, W, C = .945, 1.30, -.535                          # length, width, where the cloth begins
    top = K.box_uv(K.box('top', (0, -W, -.030), (L, 0, 0), tan, .0015, 1), .55)
    seam = K.box('cloth', (-.004, -W-.004, -.34), (L+.004, C, -.0301), cloth)
    K.paint(top, cloth, lambda c, n: False)
    sheet = K.box('sheet', (-.004, -W-.004, .0001), (L+.004, C, .0011), cloth)
    parts = [top, seam, sheet]
    for i, (x, y) in enumerate(((.05, -.05), (L-.05, -.05))):
        parts.append(K.box(f'leg_{i}', (x-.025, y-.025, ground+.0005), (x+.025, y+.025, -.0305), leg, .002, 1))
    parts.append(K.box('under', (.03, -W+.05, ground+.0005), (L-.03, C-.05, -.3405), leg))
    for i, (x, y, t) in enumerate(((.262, -.352, 10.), (.250, -.505, 35.))):       # green tape, an L each
        parts.append(K.move(K.extrude(f'tape_{i}',
                                      [(-.030, -.012), (.030, -.012), (.030, .008), (-.006, .008), (-.006, .034), (-.030, .034)],
                                      .0001, .0005, green), (x, y, 0), (0, 0, t)))
    # room
    parts += [K.box('floor', (-2.2, -3.0, ground-.05), (3.0, 2.4, ground), floor),
              K.box('wall_back', (3.0, -3.0, ground), (3.05, 2.4, h), wall),
              K.box('wall_front', (-2.25, -3.0, ground), (-2.2, 2.4, h), wall),
              K.box('wall_left', (-2.2, 2.4, ground), (3.0, 2.45, h), wall),
              K.box('wall_right', (-2.2, -3.05, ground), (3.0, -3.0, h), wall),
              K.box('ceiling', (-2.2, -3.0, h), (3.0, 2.4, h+.05), wall)]
    n = 64                                               # the curtain, in folds
    line = [(1.16+.018*sin(2*pi*k/6.3)+.008*sin(k*1.7), -1.15+k*2.15/n) for k in range(n+1)]
    parts.append(K.extrude('curtain', [(x+.006, y) for x, y in line]+[(x, y) for x, y in line[::-1]], ground+.001, h-.001, black))
    parts += [K.box('sofa_base', (.10, .78, ground+.08), (2.0, 1.62, ground+.40), orange, .03, 2),
              K.box('sofa_back', (.10, 1.42, ground+.41), (2.0, 1.66, ground+.82), orange, .05, 3),
              K.box('sofa_arm', (2.02, .78, ground+.08), (2.20, 1.66, ground+.60), orange, .04, 3),
              K.box('sofa_feet', (.2, .9, ground+.0005), (1.9, 1.5, ground+.0795), foot)]
    parts += [K.box('desk', (1.35, -2.4, ground+.70), (2.15, -1.35, ground+.735), tan, .002, 1),
              K.box('desk_side', (1.38, -2.37, ground+.0005), (2.12, -1.38, ground+.6995), white),
              K.box('shelf', (2.4, -1.3, ground+.0005), (2.95, -.5, ground+1.3), white, .01, 1),
              K.box('rack', (.2, -2.6, ground+.0005), (.9, -2.1, ground+1.1), black, .01, 1)]
    parts += [K.box(f'lamp_{i}', (x-.10, y-.45, h-.030), (x+.10, y+.45, h-.002),
                    lamp) for i, (x, y) in enumerate(((-.3, -.5), (.75, -.5), (1.7, -1.7), (.5, 1.2)))]
    return K.cut_up(parts)


@K.model
def cutlery_crate(l=.445, w=.318):
    """A bamboo cutlery tray taped on a grey plastic crate; ladles, spoons and a knife lie in it, all fixed. Origin under its middle, the long side along x."""
    grey, dark = K.material('cutlery_crate', (.33, .34, .36), .55), K.material('cutlery_crate_hole', (.05, .05, .055), .8)
    wood, red = K.material('cutlery_bamboo', (.66, .47, .23), .45), K.material('cutlery_red_tape', (.72, .05, .02), .5)
    steel, brown = K.material('cutlery_steel', (.62, .62, .62), .2, .9), K.material('cutlery_brown', (.20, .055, .03), .35)
    blue = K.material('cutlery_blue', (.10, .33, .75), .4)
    parts = [K.box('crate', (-.200, -.147, 0), (.200, .147, .1195), grey, .008, 2),
             K.box('crate_foot', (-.206, -.153, .004), (.206, .153, .014), grey, .003, 1)]
    for i, (x, y) in enumerate(((-.115, 1), (.115, 1), (-.115, -1), (.115, -1))):
        parts.append(K.box(f'hole_{i}', (x-.036, y*.1475-.0012, .042), (x+.036, y*.1475+.0012, .096), dark))
    z, a, b, t = .1200, l/2, w/2, .009
    parts.append(K.box('tray_floor', (-a+.001, -b+.001, z), (a-.001, b-.001, z+.006), wood))
    parts += [K.box('tray_1', (-a, -b, z+.0061), (a, -b+t, z+.050), wood, .0015, 1), K.box('tray_2', (-a, b-t, z+.0061), (a, b, z+.050), wood, .0015, 1),
              K.box('tray_3', (-a, -b+t+.0001, z+.0061), (-a+t, b-t-.0001, z+.050), wood),
              K.box('tray_4', (a-t, -b+t+.0001, z+.0061), (a, b-t-.0001, z+.050), wood),
              K.box('tray_5', (-a+t+.0001, -.022, z+.0061), (a-t-.0001, -.015, z+.044), wood)]
    parts += [K.box(f'tray_{6+i}', (x-.0035, -b+t+.0001, z+.0061), (x+.0035, -.0221, z+.040), wood) for i, x in enumerate((-.12, -.04, .05, .13))]
    for i, (x, y) in enumerate(((-.150, 1), (.150, 1), (.150, -1), (-.150, -1))):
        parts.append(K.box(f'tape_{i}', (x-.030, y*(b+.0008)-.0006, z-.020), (x+.030, y*(b+.0008)+.0006, z+.018), red))
    for i, (x, y, t, mat) in enumerate(((-.10, .070, 12, steel), (-.07, .100, 5, brown), (.09, .080, -8, steel), (.06, .040, 3, blue))):
        parts.append(K.move(K.box(f'handle_{i}', (-.085, -.006, 0), (.045, .006, .010), mat, .003, 2), (x, y, z+.0065), (0, 0, t)))
        parts.append(K.move(K.move(K.revolve(f'bowl_{i}', [(0, 0), (.018, .002), (.026, .010), (.024, .011), (0, .006)],
                steel if mat is not brown else brown, 24), (.070, 0, 0)), (x, y, z+.0065), (0, 0, t)))
    return parts


@K.model
def cutlery_grey_pot(r=.0606, height=.0547, wall=.0024):
    """Small grey pot with a black band and two black ears (along y); a red marker lies in it and belongs to it. Origin under its middle."""
    grey, black = K.material('cutlery_pot', (.47, .49, .52), .62), K.material('cutlery_pot_black', (.016, .016, .019), .5)
    red, white = K.material('cutlery_pen_red', (.75, .035, .02), .35), K.material('cutlery_pen_white', (.86, .86, .85), .4)
    inner = K.material('cutlery_pot_inside', (.27, .28, .31), .35)
    prof = [(0, 0), (r-.006, 0), (r-.0022, .0012),
            (r-.0008, .005)]+[(r, z) for z in np.linspace(.012, height-.0010, 6)]+[(r-.0008, height),
            (r-wall+.0006, height), (r-wall, height-.0010)]
    prof += [(r-wall, z) for z in np.linspace(height-.012, .012, 4)]+[(r-wall-.003, .0045), (r-wall-.008, .0028), (0, .0028)]
    pot = K.revolve('pot', prof, grey, 72)
    K.paint(pot, inner, lambda c, n: (c.x**2+c.y**2)**.5 < r-wall+.0003 and c.z > .002)
    band = K.revolve('band', [(r-.0004, height-.0190), (r+.0008, height-.0184), (r+.0008, height-.0032), (r-.0004, height-.0026)], black, 72)
    K.join(pot, band)
    for s in (-1, 1):
        ear = K.extrude('ear',
                        [(-.0185, .0588), (.0185, .0588), (.0135, .0745), (.0095, .0775), (-.0095, .0775), (-.0135, .0745)],
                        .0365, .0460, black, .0018, 2)
        if s < 0:
            K.move(ear, rot=(0, 0, 180))
        K.join(pot, ear)
    q, l = .0076, .116
    pen = K.revolve('pen', [(0, -l/2), (q*.8, -l/2), (q, -l/2+.002)]+[(q, z) for z in (-.036, .012, .038)]+[(q, l/2-.002), (q*.8, l/2), (0, l/2)], white, 20)
    pen = K.move(pen, rot=(0, 78, 0))
    K.paint(pen, red, lambda c, n: -.036 < c.x < .012 or c.x > .038)
    pen = K.move(K.move(pen, rot=(0, 0, 7)), (0, 0, .0215))
    return [K.join(pot, pen)]


@K.model
def round_black_lid(r=.0628, knob=.0155, top=.0255):
    """Smoked lid with a round black knob, drawn solid and black. A low ring under it fits into the pot. Origin under its middle, at the lower edge of the ring (z = .001: what lies on the pot's rim)."""
    glass, black = K.material('cutlery_lid', (.030, .026, .024), .10), K.material('cutlery_knob', (.016, .016, .018), .32)
    dome = [(q, .0042+.0078*(1-(q/.0600)**2)) for q in (.0585, .054, .047, .039, .030, .021, .013)]
    prof = [(0, .0072)]+[(q, z-.0030) for q, z in dome[::-1] if q < .056]+[(.0555, .0008), (.0556, 0), (.0570, 0),
            (.0572, .0010), (r-.0006, .0010), (r, .0016), (r, .0032), (r-.0006, .0038)]+dome+[(0, .0121)]
    lid = K.revolve('lid', prof, glass, 72)
    side = [(knob-.0012*sin(pi*k/4), .0122+(top-.0012-.0122)*k/4) for k in range(5)]
    return [K.join(lid, K.revolve('knob',
                                  [(0, .0112), (knob+.002, .0112)]+side+[(knob-.0014, top), (.0095, top), (.0085, top-.0012), (0, top-.0012)],
                                  black, 40))]


@K.model
def black_pen_box(size=(.105, .075, .055)):
    """Black wire box for pens, drawn with full walls. Origin under its middle."""
    mat, (a, b, c), t = K.material('cutlery_wire', (.022, .022, .024), .5, .3), size, .0022
    body = K.box('box', (-a/2, -b/2, 0), (a/2, b/2, c), mat, .003, 2)
    return [K.cut(body, K.box('hollow', (-a/2+t, -b/2+t, t), (a/2-t, b/2-t, c+.01), mat))]


@K.model
def blue_spoon(length=.165):
    """Pale blue plastic spoon, lying. Origin under the middle of its handle, the bowl towards +x."""
    blue = K.material('cutlery_pale_blue', (.36, .66, .82), .4)
    s = K.box('handle', (-.085, -.0065, .001), (.060, .0065, .0052), blue, .002, 2)
    bowl = K.revolve('bowl', [(0, 0), (.012, .0008), (.021, .0060), (.0195, .0072), (.011, .0030), (0, .0024)], blue, 32)
    bowl.scale = (1.35, 1, 1)
    import bpy
    bpy.context.view_layer.objects.active = bowl
    bpy.ops.object.select_all(action='DESELECT')
    bowl.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return [K.join(s, K.move(bowl, (.078, 0, 0)))]


def _through(x, y, at):
    """A smooth curve through the points that never swings past them."""
    d = np.diff(y)/np.diff(x)
    m = np.concatenate([[d[0]], np.where(d[1:]*d[:-1] > 0, 2*d[1:]*d[:-1]/np.where(d[1:]+d[:-1] == 0, 1, d[1:]+d[:-1]), 0), [d[-1]]])
    i = np.clip(np.searchsorted(x, at, 'right')-1, 0, len(x)-2)
    h = x[i+1]-x[i]
    u = (at-x[i])/h
    return (1+2*u)*(1-u)**2*y[i]+u*(1-u)**2*h*m[i]+u*u*(3-2*u)*y[i+1]+u*u*(u-1)*h*m[i+1]


def _speckled(path):
    """Beige stone with small dark and pale chips."""
    from models.textures import _noise, _save, _mix
    n = 1536
    base = np.clip(.5*_noise(n, n, (40, 40), 71)+.5*_noise(n, n, (110, 100), 72), 0, 1)
    rgb = _mix([.40, .345, .245], [.60, .535, .405], np.clip(1.7*base-.35, 0, 1))
    chip, dark, pale = _noise(n, n, (170, 160), 73), _noise(n, n, (260, 240), 74), _noise(n, n, (150, 160), 75)
    rgb = np.where((chip > .70)[..., None], [.24, .195, .135], rgb)
    rgb = np.where((dark > .76)[..., None], [.055, .045, .038], rgb)
    rgb = np.where((pale > .74)[..., None], [.68, .64, .53], rgb)
    return _save(path, rgb)


@K.model
def bath_vanity(ground=-.770, h=1.60):
    """Bathroom vanity with a speckled stone top, an oval basin, a mirror in a wooden frame and a lever tap (all fixed), and the room around it: a toilet's corner, an open door and the office behind it.
    x points from the mirror into the room, y to the counter's open end, z = 0 is the stone, the origin at the foot of the stone's splash behind the middle of the basin."""
    from models.motions import _strips, granite_vanity
    old, _ = granite_vanity(y0=-.40, y1=.433, depth=.556)
    keep = {p.name: p for p in old if p.name in ('tap', 'lever')}
    import bpy
    for p in old:
        if p.name not in keep:
            bpy.data.objects.remove(p)
    stone = K.material('cutlery_stone', rough=.28, image=_speckled(K.TEX/'cutlery_stone.jpg'))
    lever = keep['lever']; lever.data.transform(K.Matrix.Translation(lever.location)); lever.location = (0, 0, 0)
    parts = [K.move(p, (.004, 0, 0)) for p in keep.values()]
    top = K.extrude('stone', [(-.020, -.40), (.560, -.40), (.560, .433), (-.020, .433)], -.034, 0, stone, .004, 3)
    K.cut(top, K.extrude('hole', [(.290+.172*cos(2*pi*k/72), .202*sin(2*pi*k/72)) for k in range(72)], -.1, .1, stone))
    K.box_uv(top, .55)
    # the basin, measured: its floor slopes gently to the drain, which sits behind its middle. z, half along x, half along y, middle in x
    glaze, bowl = K.material('cutlery_glaze', (.80, .80, .75), .12), np.array([(-.0342, .168, .198, .290), (-.0460, .166, .196, .290), (-.0880, .150, .176, .284), (-.1150, .120, .142, .265), (-.1280, .085, .100, .235), (-.1380, .040, .046, .185)])
    t = np.linspace(0, 5, 26)
    rows = np.stack([_through(np.arange(6), c, t) for c in bowl.T], 1)
    ring = lambda z, a, b, x, n=72: [(x+a*cos(2*pi*k/n), b*sin(2*pi*k/n), z) for k in range(n)]
    out = [ring(z-(.010 if i else 0), a+.012, b+.012, x) for i, (z, a, b, x) in enumerate(rows[::5])]
    parts += [top, K.loft('basin', out[::-1]+[ring(*r) for r in rows]+[ring(-.1386, .030, .030, .179)], glaze)]
    parts += [K.move(K.revolve('drain', [(0, 0), (.0285, 0), (.0285, .0006), (0, .0006)], K.material('cutlery_drain_dark', (.02, .02, .02), .5), 40), (.178, 0, -.1385)),
              K.move(K.revolve('plug', [(0, 0), (.0185, 0), (.0190, .003), (.0150, .0055), (0, .0062)], K.material('cutlery_plug', (.55, .55, .55), .18, .95), 40), (.178, 0, -.1378))]
    wood, rod, white = K.material('cutlery_vanity_wood', (.30, .175, .095), .45), K.material('cutlery_vanity_rod', (.68, .67, .64), .3, .9), K.material('cutlery_vanity_side', (.62, .60, .57), .6)
    maple, wall, frame = K.material('cutlery_mirror_wood', (.74, .54, .29), .45), K.material('cutlery_bath_wall', (.66, .64, .61), .9), K.material('cutlery_door_frame', (.62, .55, .44), .6)
    dark, grey = K.material('cutlery_skirting', (.022, .015, .012), .6), K.material('cutlery_grey_door', (.42, .44, .46), .6)
    for name, lo, hi in (('splash', (-.020, -.3798, .0002), (0, .433, .0850)), ('splash_side', (.0002, -.40, .0002), (.545, -.3800, .0850))):
        parts.append(K.box_uv(K.box(name, lo, hi, stone, .002, 1), .55))
    parts += [K.box('face', (.505, -.398, ground+.10), (.522, .420, -.0345), wood, .001, 1), K.box('end', (.0, .400, ground+.0002), (.5048, .420, -.0345), white, .001, 1), K.box('plinth', (.44, -.398, ground+.0002), (.46, .399, ground+.0998), dark)]
    for i, (a, b, y) in enumerate(((-.392, .006, -.035), (.010, .416, .052))):
        parts += [K.box(f'door_{i}', (.5223, a, -.520), (.540, b, -.045), wood, .002, 2),
                  K.sweep(f'rod_{i}', [(.5403, y, -.262), (.565, y, -.262), (.566, y, -.261), (.566, y, -.069), (.565, y, -.068), (.5403, y, -.068)], K.circle(.0055, 14), rod, (0, 1, 0))]
    parts += [K.box('low_drawer', (.5223, -.392, ground+.115), (.540, .416, -.525), wood, .002, 2),
              K.sweep('low_pull', [(.5403, -.066, -.585), (.565, -.066, -.585), (.566, -.065, -.585), (.566, .118, -.585), (.565, .119, -.585), (.5403, .119, -.585)], K.circle(.0055, 14), rod, (0, 0, 1))]
    # mirror
    for name, lo, hi in (('frame_low', (-.398, .094), (.420, .148)), ('frame_high', (-.398, .90), (.420, .955)), ('frame_l', (-.398, .1482), (-.352, .8998)), ('frame_r', (.348, .1482), (.420, .8998))):
        parts.append(K.box(name, (-.0198, lo[0], lo[1]), (.004, hi[0], hi[1]), maple, .002, 1))
    parts.append(K.box('mirror', (-.0195, -.3518, .1483), (-.010, .3478, .8997), K.material('cutlery_mirror', (.86, .88, .88), .02, 1.)))
    # socket, plug and cord on the wall beside the mirror
    ivory, cord = K.material('cutlery_ivory', (.78, .74, .64), .4), K.material('cutlery_cord', (.80, .80, .79), .4)
    parts += [K.box('socket', (-.0198, .505, .165), (-.014, .600, .290), ivory, .002, 1), K.move(K.revolve('plug', [(0, 0), (.016, 0), (.018, .004), (.016, .030), (.006, .036), (0, .036)], cord, 24), (-.0138, .552, .228), (0, 90, 0)),
              K.sweep('cord', K.smooth([(.020, .552, .228), (.030, .560, .15), (.02, .60, -.10), (.03, .63, -.35), (.05, .60, -.60), (.10, .68, ground+.02), (.14, .80, ground+.0045)], 6), K.circle(.0032, 10), cord, (0, 1, 0))]
    # the room
    X, Y = 2.40, 1.55
    floor = K.material('cutlery_bath_floor', rough=.4, image=_strips(K.TEX/'cutlery_bath_floor.jpg', [.33, .17, .085], [.20, .098, .048], 14, 2, 17))
    parts += [K.slab('floor', (-.12, -1.2, ground-.08), (X+.1, Y+.10, ground), floor, 1.2, 0), K.box('wall_back', (-.12, -.50, ground), (-.0202, Y+.0998, h), wall), K.box('wall_side', (-.020, -.50, ground), (.755, -.4002, h), wall),
              K.box('grey_door', (.76, -.62, ground+.0002), (1.62, -.58, h-.001), grey), K.box('wall_front', (X, -1.2, ground), (X+.1, Y+.0998, h), wall), K.box('wall_low', (1.6202, -1.25, ground), (X+.1, -1.2002, h), wall),
              K.box('wall_door', (1.13, Y, ground), (X-.0002, Y+.0998, h), wall), K.box('wall_over', (-.0200, Y, 1.27), (1.1298, Y+.0998, h), wall), K.box('ceiling', (-.12, -1.25, h), (X+.1, Y+.10, h+.08), K.material('cutlery_ceiling', (.80, .79, .77), .9)),
              K.box('skirting', (1.135, Y-.012, ground+.0002), (X-.001, Y-.0002, ground+.10), dark)]
    parts += [K.box('jamb_l', (-.0199, Y-.012, ground+.0002), (.100, Y+.112, 1.2698), frame, .003, 1), K.box('jamb_r', (1.02, Y-.012, ground+.0002), (1.1298, Y+.112, 1.2698), frame, .003, 1), K.box('jamb_o', (.1002, Y-.012, 1.20), (1.0198, Y+.112, 1.2698), frame, .003, 1)]
    leaf = K.box('leaf', (0, 0, ground+.012), (.040, .86, 1.19), K.material('cutlery_door_leaf', (.56, .60, .64), .5), .002, 1)
    parts.append(K.move(leaf, (.145, Y+.125, 0), (0, 0, -8)))
    carpet, lit = K.material('cutlery_carpet', (.105, .115, .125), .95), K.material('cutlery_window', (.86, .93, 1.), .5, emit=5.)
    parts += [K.box('carpet', (-1.0, Y+.1002, ground-.08), (2.6, 4.4, ground+.002), carpet), K.box('office_back', (-1.0, 4.4, ground), (2.6, 4.45, h), wall), K.box('office_left', (-1.05, Y+.1002, ground), (-1.0, 4.4, h), wall), K.box('office_right', (2.6, Y+.1002, ground), (2.65, 4.4, h), wall),
              K.box('office_front', (-1.0, Y+.1002, ground+.0022), (-.021, Y+.12, h), wall), K.box('office_ceiling', (-1.0, Y+.1002, h), (2.6, 4.4, h+.08), wall), K.box('window', (.30, 4.385, .05), (1.9, 4.3998, 1.1), lit), K.box('sill', (.0, 4.25, -.10), (2.2, 4.3998, .03), wall, .01, 1),
              K.box('desk_side', (1.25, 3.55, ground+.0022), (1.29, 4.20, .02), maple, .002, 1), K.box('desk_top', (1.20, 3.50, .0205), (2.3, 4.24, .05), K.material('cutlery_desk_top', (.75, .72, .66), .5), .002, 1)]
    parts += [K.move(K.box('carton', (-.06, -.14, 0), (.06, .14, .38), K.material('cutlery_carton', (.76, .77, .78), .6), .003, 1), (.62, 2.80, ground+.0025), (0, 0, 20)), K.box('pack', (1.00, 2.70, ground+.0025), (1.28, 2.92, ground+.42), K.material('cutlery_pack', (.02, .022, .028), .8), .06, 3),
              K.box('sack', (.70, 1.95, ground+.0025), (1.05, 2.25, ground+.17), K.material('cutlery_sack', (.42, .52, .70), .4), .06, 3), K.move(K.revolve('bin_g', [(0, 0), (.09, 0), (.12, .26), (0, .26)], K.material('cutlery_green', (.05, .42, .16), .5), 28), (.32, 3.35, ground+.0025))]
    # beside the vanity's end: a green box and a bin
    parts += [K.box('green_box', (.10, .445, ground+.0005), (.36, .535, -.360), K.material('cutlery_green', (.05, .42, .16), .5), .003, 1), K.move(K.revolve('bin', [(0, 0), (.105, 0), (.130, .29), (.124, .29), (.10, .01), (0, .01)], K.material('cutlery_bin', (.018, .018, .020), .4), 32), (.17, .72, ground+.0005))]
    lamp = K.material('cutlery_bath_lamp', (1., .97, .92), .5, emit=15.)
    parts += [K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((((.25, -.30, h-.04), (.55, .45, h-.0005)), ((1.2, .2, h-.04), (1.7, .7, h-.0005)), ((.4, 2.6, h-.04), (1.2, 3.2, h-.0005))))]
    return K.cut_up(parts)


def _behind_the_tap():
    """What stands left of the tap on that vanity: mouthwash, a foam pump, an open box of sachets, a long toothpaste box against the end wall, a small carton."""
    white, ink = K.material('cutlery_white_things', (.82, .82, .81), .4), K.material('cutlery_things_ink', (.20, .21, .26), .5)
    red = K.material('cutlery_things_red', (.62, .04, .04), .4)
    blue, violet = K.material('cutlery_floss_blue', (.03, .12, .55), .3), K.material('cutlery_violet', (.075, .045, .30), .35)
    black = K.material('cutlery_black_things', (.02, .02, .022), .4)
    Z, parts = .0003, []
    wash, clear = K.material('cutlery_wash', (.02, .16, .30), .15), K.material('cutlery_clear', (.50, .56, .62), .15)
    b = K.loft('mouthwash', [[(a*x, .72*a*y, z) for x, y in K.circle(1., 40)] for z, a in ((0, .044), (.004, .049),
            (.10, .049), (.15, .049), (.180, .044), (.205, .028), (.216, .020), (.222, .019))], wash)
    K.paint(b, clear, lambda c, n: c.z > .150)
    K.paint(b, white, lambda c, n: .055 < c.z < .140 and n.x > .35)
    parts.append(K.move(K.join(b, K.revolve('cap', [(0, .2222), (.020, .2222), (.020, .262), (.017, .266), (0, .266)], black, 32)),
                        (.122, -.225, Z), (0, 0, 20)))
    p = K.revolve('pump', [(0, 0), (.026, 0), (.028, .003), (.028, .108), (.020, .122), (.020, .128), (0, .128)],
                  K.material('cutlery_pump_clear', (.38, .37, .46), .2), 36)
    p = K.join(p, K.revolve('collar', [(0, .1282), (.021, .1282), (.021, .150), (.012, .158), (.010, .172), (0, .172)], white, 32))
    parts.append(K.move(K.join(p, K.box('nozzle', (-.018, -.012, .1722), (.034, .012, .195), white, .005, 2)), (.066, -.138, Z), (0, 0, 25)))
    # sachets
    teal = K.material('cutlery_teal', (.05, .36, .40), .5)
    box = K.box('sachets', (-.065, -.050, 0), (.065, .050, .100), white, .001, 1)
    K.cut(box, K.box('hole', (-.0635, -.0485, .0015), (.0635, .0485, .2), white))
    K.paint(box, teal, lambda c, n: n.x > .7 and c.z < .06 and c.x > .06)
    foil = K.material('cutlery_foil', (.17, .20, .19), .4)
    for i in range(14):
        K.join(box, K.box(f'bag_{i}', (-.058+.0085*i, -.044, .0020), (-.0525+.0085*i, .044, .088+.006*sin(i*2.1)), foil, .0006, 1))
    for name, lo, hi, at, rot in (('flap_a', (0, -.050, 0), (.055, .050, .0012), (.0655, 0, .100), (0, -28, 0)),
                                  ('flap_b', (-.055, -.050, 0), (0, .050, .0012), (-.0655, 0, .100), (0, 38, 0)),
                                  ('flap_c', (-.065, 0, 0), (.065, .045, .0012), (0, .0508, .100), (25, 0, 0))):
        K.join(box, K.move(K.box(name, lo, hi, white), at, rot))
    parts.append(K.move(box, (.184, -.303, Z), (0, 0, 20)))
    # boxes
    parts += [K.box('long_box', (.375, -.3795, Z), (.595, -.3360, .100), white, .001, 1)]
    K.paint(parts[-1], blue, lambda c, n: False)
    parts += [K.box('long_band', (.3752, -.3358, .012), (.594, -.3350, .040), K.material('cutlery_pale_blue', (.30, .42, .66), .4)),
              K.box('long_red', (.40, -.3358, .055), (.57, -.3350, .082), red),
              K.box('long_blue', (.3752, -.3358, .0405), (.40, -.3350, .098), violet)]
    small = K.box('small_box', (-.064, -.019, 0), (.064, .019, .032), white, .001, 1)
    K.join(small, K.box('small_print', (-.05, .0191, .006), (.02, .0194, .012), black))
    K.join(small,
           K.box('small_print', (-.05, -.010, .0321), (.045, -.002, .0324), ink))
    parts.append(K.move(small, (.330, -.262, Z), (0, 0, -62)))
    return parts


def _towel_over_the_edge(cloth, ink, inside=(-.150, 0), front=(-.262, -.057), thick=.0022):
    """A thin striped towel: from inside the basin over the stone and the counter's front edge, hanging down in front."""
    rim = lambda y: .290+.172*max(1-(y/.202)**2, 0)**.5
    nu, nv, up, low = 44, 56, [], []
    for j in range(nv+1):
        v = j/nv
        yi, ye = inside[0]+(inside[1]-inside[0])*v, front[0]+(front[1]-front[0])*v                                    # its two ends: in the basin, and in front
        way = lambda y: [(rim(yi)-.0075, -.0330), (rim(yi)-.0060, -.0080), (rim(yi)+.0040, .0050), (.500, .0045),
                         (.553, .0045), (.5655, -.0040), (.5700, -.0300), (.5715, -.1150-.02*v)]
        p = np.array(way(yi))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        at = np.linspace(0, s[-1], nu+1)
        x, z = np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])
        t = at/s[-1]
        y = yi+(ye-yi)*np.clip(1.7*t-.42, 0, 1)
        wave = .0022*(1+np.sin(9*v+14*t))*np.clip((t-.15)*4, 0, 1)*(x < .55)+.0022*(1+np.sin(26*v))*(x > .5655)
        out = np.stack([np.where(x > .5655, x+wave, x), y, np.where(x > .5655, z, z+wave)], 1)
        d = np.gradient(np.stack([x, z], 1), axis=0)
        n = np.stack([-d[:, 1], d[:, 0]], 1)
        n /= np.linalg.norm(n, axis=1)[:, None]
        n = np.where((n[:, 1]+np.where(x > .5, .3, -.3)*n[:, 0] < 0)[:, None], -n, n)
        up.append(out+np.stack([thick*n[:, 0], 0*x, thick*n[:, 1]], 1))
        low.append(out)
    loops = [[tuple(q) for q in np.concatenate([a, b[::-1]])] for a, b in zip(up, low)]
    t = K.loft('towel', loops, cloth)
    cell = {}
    for j, a in enumerate(up):
        for i, q in enumerate(a):
            cell[tuple(np.round(q, 4))] = (i, j)
    keys, vals = np.array(list(cell)), np.array(list(cell.values()))

    def dash(c, n):
        i, j = vals[np.argmin(((keys-np.array(c))**2).sum(1))]
        return j % 8 == 3 and i % 5 < 2 and np.sqrt(((keys-np.array(c))**2).sum(1).min()) < .004
    K.paint(t, ink, dash)
    return t


def _towel_heap(cloth):
    """The same towel thrown down in a heap with folds, at the counter's far end."""
    rows = []
    for k in range(15):
        t = pi/2*k/14
        rows.append([((.080+.010*sin(3*a+1)+.006*sin(7*a))*cos(a)*max(sin(t), .02)**.7,
                      (.072+.010*sin(2*a+2)+.006*sin(6*a+1))*sin(a)*max(sin(t), .02)**.7,
                      .066*cos(t)**.8*(1+.12*sin(5*a+4*t))+(.0005 if k == 14 else .001)) for a in np.linspace(0, 2*pi, 48,
                      endpoint=False)])
    return K.move(K.loft('towel', rows[::-1], cloth), (.462, -.292, .0003), (0, 0, 15))


def _small_tube(body, tip, white):
    """A little toothpaste tube lying on its side, its flat end towards -x, its cap towards +x; 108 mm long, 33 mm wide, up to 20 mm thick."""
    c = K.move(K.revolve('cap', [(0, 0), (.0085, 0), (.0085, .016), (0, .016)], white, 24), (.034, 0, .0100), (0, 90, 0))
    t = K.loft('little', [[(q, a*u, zz+b*v) for u, v in K.circle(1., 28)] for q, a, b, zz in ((-.058, .0165, .0010, .0014),
            (-.050, .0165, .0022, .0024), (-.045, .0164, .0027, .0029), (-.039, .0163, .0033, .0035),
            (-.026, .0159, .0050, .0053), (-.021, .0157, .0056, .0059), (0, .0145, .0080, .0084),
            (.024, .0120, .0098, .0100), (.0338, .0070, .0065, .0100))], body)
    K.paint(t, tip, lambda c_, n: n.z > .3 and (-.045 < c_.x < -.039 and abs(c_.y) < .013 or -.026 < c_.x < -.021))
    return K.join(t, c)


@K.model
def bath_things_b(towel='edge', paste=(.3997, .3718, 4.4), tubes=((.339, .345, 82.8, 'white'), (.3205, .3952, 48.8, 'grey')), stand=(.1745, .3545), peg=True):
    """What stands on the vanity of bath_vanity in the recordings from 17:29 on, all fixed, in its frame: what is left of the tap, a towel over the counter's edge, a soap dish with soap, two tubes of cream that
    lie with their caps under a black plug, its cable over the counter's end, the stand of an electric toothbrush, a toothpaste box and two small tubes.
    towel: 'edge' over the counter's edge, 'folded' in four over the edge nearer the middle, 'heap' at the far end; paste and tubes: x, y, turn; stand: x, y; peg=False: the stand without the peg that goes into the
    toothbrush, for scenes in which the brush stands on it (its foot is flat)."""
    white, ink, red = K.material('cutlery_white_things', (.82, .82, .81), .4), K.material('cutlery_things_ink', (.20, .21, .26), .5), K.material('cutlery_things_red', (.62, .04, .04), .4)
    blue, black = K.material('cutlery_floss_blue', (.03, .12, .55), .3), K.material('cutlery_black_things', (.02, .02, .022), .4)
    Z, parts = .0003, _behind_the_tap()
    cloth = K.material('cutlery_towel', (.72, .66, .42), .95)
    parts.append(_towel_heap(cloth) if towel == 'heap' else _towel_over_the_edge(cloth, ink) if towel == 'edge' else _towel_over_the_edge(cloth, ink, (.005, .085), (-.025, .080), .0090))
    box = K.box('paste_box', (-.0156, -.0695, 0), (.0156, .0695, .034), white, .0008, 1)
    for i in range(5):
        K.join(box, K.box(f'lines_{i}', (-.0115+.0050*i, -.061, .0341), (-.0095+.0050*i, .031, .0344), ink))
    K.join(box, K.box('bars', (-.0100, .040, .0341), (.0110, .060, .0344), ink)); K.join(box, K.box('paste_end', (-.0135, -.0701, .0005), (.0135, -.0696, .009), red))
    parts.append(K.move(box, (*paste[:2], Z), (0, 0, paste[2])))
    grey = K.material('cutlery_tube_grey', (.60, .62, .62), .4)
    for x, y, turn, kind in tubes:
        parts.append(K.move(_small_tube(*((white, red) if kind == 'white' else (grey, ink)), white), (x, y, Z), (0, 0, turn)))
    dish = K.revolve('dish', [(0, 0), (.028, 0), (.043, .010), (.046, .012), (.044, .0135), (.028, .005), (0, .005)], K.material('cutlery_dish', (.72, .69, .58), .5), 40)
    K.join(dish, K.revolve('soap', [(0, .0052), (.026, .0052), (.031, .010), (.030, .017), (.024, .0195), (0, .0200)], K.material('cutlery_soap', (.70, .62, .42), .7), 36))
    parts.append(K.move(dish, (.056, .223, Z)))
    lie = lambda t, foot, flat, low: K.move(K.move(t, rot=(90+np.degrees(np.arcsin(low[1])), 0, 0)), (*foot, low[0]+Z), (0, 0, np.degrees(np.arctan2(flat[1]-foot[1], flat[0]-foot[0]))+90))
    parts += [lie(cutlery_blue_tube()[0], (.070, .283), (.168, .211), (.0180, .1290)), lie(white_tube()[0], (.089, .309), (.2085, .284), (.0150, .1138))]
    parts.append(K.move(K.box('floss_b', (-.022, -.018, 0), (.022, .018, .018), blue, .003, 2), (.078, .262, .0245), (12, 8, 60)))
    base = K.revolve('base', [(0, 0), (.0275, 0), (.0290, .003), (.0275, .017), (.0225, .022), (0, .022)], white, 36)
    if peg:
        base = K.join(base, K.revolve('peg', [(0, .0222), (.0060, .0222), (.0050, .033), (0, .034)], white, 20))
    parts.append(K.move(base, (*stand, Z)))
    parts.append(K.sweep('cord', K.smooth([(stand[0]-.010, stand[1]+.032, .0045), (.158, .410, .0040), (.150, .428, .0040), (.146, .442, .0020), (.144, .447, -.020), (.146, .447, -.20), (.150, .447, -.345)], 6), K.circle(.0030, 10), white, (1, 0, 0)))
    parts.append(K.move(K.box('plug_black', (-.040, -.026, 0), (.040, .026, .046), black, .010, 3), (.055, .335, .0255), (0, 0, 35)))
    parts.append(K.sweep('coil', K.smooth([(.092, .345, .050), (.106, .372, .020), (.118, .405, .0085), (.132, .436, .0085), (.150, .456, -.004), (.166, .466, -.026), (.160, .472, -.040), (.128, .468, -.034), (.104, .456, -.010), (.094, .440, .0085), (.092, .410, .0085), (.080, .372, .024), (.070, .350, .060)], 6), K.circle(.0070, 12), black, (0, 0, 1)))
    return parts


@K.model
def electric_brush(round_foot=False):
    """Electric toothbrush, standing on its foot: a grey round grip with a purple front (+x), a white neck, the small round head towards +x; 228 mm high. round_foot: the foot's edge rounded by 4 mm, so that it stays
    leaning in a mug as in the recording; with a sharp edge it rights itself."""
    grey, violet, white = K.material('cutlery_brush_grey', (.17, .18, .23), .4), K.material('cutlery_brush_violet', (.06, .045, .27), .35), K.material('cutlery_brush_white', (.74, .78, .80), .35)
    r = [(0, .0135), (.0015, .0147), (.012, .0150), (.024, .0152), (.036, .0152), (.048, .0151), (.060, .0150), (.072, .0148), (.084, .0145), (.096, .0142), (.108, .0138), (.118, .0135), (.128, .0131), (.138, .0128), (.147, .0120), (.152, .0095)]
    if round_foot:
        r = [(0, .0103), (.0008, .0121), (.0020, .0135), (.0042, .0147)]+r[2:]
    b = K.loft('grip', [[(a*x, a*y, z) for x, y in K.circle(1., 36)] for z, a in r], grey)
    K.paint(b, violet, lambda c, n: c.z > .050 and c.x > .0055+.0055*max(0, (.075-c.z)/.025) and n.z < .7)
    K.join(b, K.move(K.revolve('button', [(0, 0), (.0042, 0), (.0036, .0012), (0, .0014)], white, 20), (.0126, 0, .112), (0, 88, 0)))
    K.join(b, K.loft('neck', [[(x0+a*x, a*y, z) for x, y in K.circle(1., 24)] for z, a, x0 in ((.1515, .0070, 0), (.156, .0068, 0), (.175, .0056, 0), (.195, .0044, 0), (.208, .0038, .0002), (.213, .0055, .0004), (.221, .0060, .0004), (.2255, .0040, .0004))], white))
    K.join(b, K.move(K.revolve('head', [(0, 0), (.0066, 0), (.0066, .0085), (0, .0085)], K.material('cutlery_bristles', (.35, .62, .78), .8), 24), (.0035, 0, .2175), (0, 90, 0)))
    b.name = 'brush'
    return [b]


@K.model
def cutlery_green_cup(r=.0405, foot=.0335, height=.0930, wall=.0034):
    """Green plastic mug, cream inside, its handle towards +x."""
    green, cream = K.material('cutlery_mug_green', (.075, .52, .10), .3), K.material('cutlery_mug_cream', (.78, .76, .62), .35)
    prof = lambda z: foot+(r-foot)*(z/height)**.6
    zs = np.linspace(.004, height-.001, 18)
    m = K.revolve('mug', [(0, .0015), (foot-.005, .0015), (foot-.004, 0), (foot-.001, 0)]+[(prof(z), z) for z in zs]+[(prof(height)-.001, height), (prof(height)-wall+.001, height)]+[(prof(z)-wall, z) for z in zs[::-1] if z > .008]+[(foot-wall-.004, .0065), (0, .0065)], green, 56)
    K.paint(m, cream, lambda c, n: c.z > height-.0008 or (c.x*n.x+c.y*n.y < 0 and c.z > .003) or (c.z > .005 and c.x**2+c.y**2 < (foot-wall-.003)**2))
    line = K.smooth([(r-.004, 0, .076), (r+.008, 0, .078), (r+.022, 0, .070), (r+.024, 0, .050), (r+.018, 0, .030), (r+.004, 0, .021), (foot, 0, .021)], 5)
    m = K.join(m, K.sweep('handle', line, [(.0075*cos(2*pi*i/12), .0040*sin(2*pi*i/12)) for i in range(12)], green, (0, 1, 0)))
    m.name = 'mug'
    return [m]


def _cream_tube(name, height, cap, shoulder, crimp, cap_h, body, lid, label, bars):
    """A tube of cream standing on its cap, its flat end up and along x, the print on +y. cap, shoulder, crimp: half sizes along x and y."""
    white, c, ink = K.material(f'cutlery_{name}_body', body, .35), K.material(f'cutlery_{name}_cap', lid, .3), K.material(f'cutlery_{name}_ink', bars, .5)
    foot = K.loft('cap', [[(cap[0]*a*x, cap[1]*a*y, z) for x, y in K.circle(1., 48)] for z, a in ((0, .93), (.0012, 1.),
            (.0060, 1.), (.0110, 1.), (cap_h-.001, 1.), (cap_h, .97))], c)
    z0, z1 = cap_h+.0032, height-.0085
    rows = [(cap_h+.0002, cap[0]*.8, cap[1]*.8), (cap_h+.0010, (cap[0]+shoulder[0])/2*.95, (cap[1]+shoulder[1])/2*.95)]
    for z in np.linspace(z0, z1, int((z1-z0)/.0045)):
        t = (z-z0)/(z1-z0)
        rows.append((z, shoulder[0]+(crimp[0]-shoulder[0])*t, crimp[1]+(shoulder[1]-crimp[1])*(1-t)))
    rows += [(z1+.0008, crimp[0], .0011), (height, crimp[0], .0010)]
    tube = K.loft('tube', [[(a*x, b*y, z) for x, y in K.circle(1., 48)] for z, a, b in rows], white)
    if label:
        pale = K.material(f'cutlery_{name}_label', label, .4)
        K.paint(tube, pale, lambda c_, n: n.y > .25 and .36*height < c_.z < .80*height and abs(c_.x) < .62*crimp[0])
    for lo, hi, w in ((.66, .70, .50), (.50, .52, .40), (.44, .46, .45), (.33, .35, .35)):
        K.paint(tube, ink, lambda c_, n: abs(n.y) > .25 and lo*height < c_.z < hi*height and abs(c_.x) < w*crimp[0])
    t = K.join(tube, foot)
    t.name = 'tube'
    return [t]


@K.model
def white_tube(height=.122):
    """Small white tube of body lotion, standing on its round cap; 27 mm wide at the shoulder, 49 mm at the flat end."""
    return _cream_tube('white_tube', height, (.0115, .0115), (.0138, .0130), (.0245, .0014), .0160, (.80, .82, .84), (.62, .68, .74), None, (.42, .44, .47))


@K.model
def cutlery_blue_tube(height=.121):
    """Blue tube of sun cream, standing on its oval cap; 40 mm wide at the cap, 53 mm at the flat end."""
    return _cream_tube('blue_tube', height, (.0197, .0152), (.0203, .0155), (.0265, .0016), .0185, (.150, .300, .490), (.46, .53, .60), (.50, .60, .70), (.09, .17, .27))


@K.model
def small_grey_shaker(r=.0243, body=.0213, foot=.0172, height=.0745):
    """Small shaker of dull grey plastic, standing on its narrow end: a wide flat end with a pinhole on top, a body that gets a little thinner, a step to the narrow end; a dark label with a pale edge towards +x."""
    grey, pale = K.material('cutlery_shaker', (.31, .32, .32), .55), K.material('cutlery_shaker_end', (.36, .37, .385), .55)
    dark, edge = K.material('cutlery_shaker_label', (.035, .030, .028), .5), K.material('cutlery_shaker_edge', (.66, .66, .63), .5)
    ink = K.material('cutlery_shaker_hole', (.02, .02, .02), .8)
    zs = np.arange(.0165, height-.0060, .0018)
    side = [(body-.0008+.0008*(z-.0165)/(height-.0225), z) for z in zs]
    ob = K.revolve('shaker', [(0, 0), (foot-.0020, 0), (foot-.0004, .0012), (foot+.0004, .0120),
                              (body-.0010, .0150)]+side+[(body, height-.0058), (r-.0008, height-.0050), (r, height-.0040),
                              (r, height-.0012), (r-.0010, height), (.0016, height), (.0014, height-.0003),
                              (0, height-.0003)], grey, 72)
    K.paint(ob, pale, lambda c, n: c.z > height-.0045)
    K.paint(ob, ink, lambda c, n: c.z > height-.0006 and c.x**2+c.y**2 < .0015**2)
    turn = lambda c: abs(np.degrees(np.arctan2(c.y, c.x)))
    K.paint(ob, edge, lambda c, n: .0225 < c.z < height-.0082 and turn(c) < 48)
    K.paint(ob, dark, lambda c, n: .0243 < c.z < height-.0100 and turn(c) < 43)
    K.paint(ob, edge, lambda c, n: (.0315 < c.z < .0345 and turn(c) < 26) or (.0390 < c.z < .0425 and 4 < turn(c) < 16))
    return [ob]


def _steel_rod(name, line, width, thick, mat):
    return K.sweep(name, line, [(-thick/2, -width/2), (thick/2, -width/2), (thick/2, width/2), (-thick/2, width/2)], mat, (0, 0, 1))


@K.model
def table_tools():
    """Tongs, a black turner with slots and a steel serving spoon that lie side by side on the far edge of the cafe table; x and y are those of the arm, the table at z = 0. One piece."""
    steel, black = K.material('cutlery_tool_steel', (.56, .56, .55), .28, .88), K.material('cutlery_tool_black', (.03, .03, .032), .4)
    def at(a, b, t, z):
        return (a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, z)
    parts = []
    a, b = (1.085, .100), (.905, .270)                   # tongs, two arms one above the other
    parts.append(_steel_rod('tongs_low', [at(a, b, t, .0015+.0010*t) for t in np.linspace(0, 1, 5)], .022, .0025, steel))
    parts.append(_steel_rod('tongs_high', [at(a, b, t, .0045+.030*t*(1-.35*t)) for t in np.linspace(0, 1, 9)], .020, .0025, steel))
    a, b = (1.015, .125), (.868, .300)                   # turner: handle, neck, blade
    parts.append(_steel_rod('turner_steel', [at(a, b, t, .0095) for t in (0, .38)], .021, .014, steel))
    parts.append(_steel_rod('turner_grip', [at(a, b, t, .0095) for t in (.381, .78)], .018, .012, black))
    c, d = np.array(at(a, b, .782, 0)[:2]), np.array(b)
    u = (d-c)/np.linalg.norm(d-c)
    v = np.array((-u[1], u[0]))
    parts.append(K.extrude('turner_blade',
                           [tuple(c+u*p+v*q) for p, q in ((0, -.010), (.034, -.040), (.110, -.046), (.110, .046), (.034, .040), (0, .010))],
                           .0050, .0085, black))
    a, b = (.950, .100), (.850, .232)                    # spoon
    parts.append(_steel_rod('spoon_stem', [at(a, b, t, .0040+.004*np.sin(np.pi*t)) for t in np.linspace(0, 1, 7)], .014, .0030, steel))
    m = K.revolve('spoon_bowl', [(0, 0), (.012, .0010), (.022, .0050), (.028, .0110), (.0268, .0112), (.021, .0066), (.0115, .0028), (0, .0020)], steel, 40)
    parts.append(K.move(m, (.838, .250, 0)))
    return parts


@K.model
def crate_boxes(ground=-.90):
    """Black transport crate against the wall with two big brown cartons on it, each with a dark band; x and y are those of the arm."""
    black, card = K.material('cutlery_crate_black', (.018, .018, .020), .5), K.material('cafe_pot_cardboard', (.46, .34, .21), .88)
    band = K.material('cutlery_carton_band', (.030, .040, .070), .6)
    parts = [K.box('crate', (1.28, .507, ground), (1.80, 1.52, -.062), black, .015, 2)]
    for i in range(4):
        parts.append(K.box(f'rib_{i}', (1.268, .58, ground+.12+.19*i), (1.2799, 1.44, ground+.17+.19*i), black, .004, 1))
    for i, (z0, z1) in enumerate(((-.0618, .52), (.5202, 1.02))):
        parts += [K.box(f'carton_{i}', (1.29, .520+.03*i, z0), (1.78, 1.36, z1), card, .004, 1),
                  K.box(f'band_{i}', (1.2885, .66, z0+.0002), (1.2899, .86, z1-.0002), band)]
    return parts


def _white_mats():
    return K.material('casserole_pan_white', (.80, .78, .70), .22), K.material('casserole_pan_inside', (.16, .16, .165),
                      .3), K.material('casserole_pan_steel', (.60, .60, .59), .25, .9)


@K.model
def cutlery_white_pan(r=.1025, height=.110, handle=.185):
    """The open white saucepan of casserole_pan, rice and a piece of broccoli on its bottom (one piece with it). Handle towards +x, on z = 0."""
    from models.casserole_kitchen import casserole_pan
    rice, green = K.material('cutlery_rice', (.62, .60, .52), .9), K.material('cutlery_broccoli', (.06, .13, .03), .95)
    pan = casserole_pan(r=r, height=height, lid=False, handle=handle)
    pan.append(K.revolve('rice', [(0, .0050), (.066, .0050), (.060, .0130), (.040, .0185), (0, .0205)], rice, 40))
    for i, (x, y, z, q) in enumerate(((-.030, .030, .026, .019), (-.012, .040, .027, .016), (-.034, .010, .025, .015), (-.050, .034, .022, .013))):
        pan.append(K.move(K.revolve(f'green_{i}', [(0, -q), (q*.7, -q*.7), (q, 0), (q*.75, q*.65), (0, q*.95)], green, 12), (x, y, z)))
    return pan


@K.model
def cutlery_white_lid(r=.1030, ring=.0940, half=.075, high=.0265):
    """White lid of the saucepan with an arched strap of steel along x to hold it by; a ring 4 mm deep with a round outer edge under it sits inside the pan (its play and its round edge are guessed). z = 0 is the lower face of its edge."""
    from models.casserole_kitchen import _strap
    white, _, steel = _white_mats()
    line = [(0, -.0010), (ring-.0085, -.0010), (ring-.0070, -.0040), (ring-.0030, -.0040), (ring-.0010, -.0028),
            (ring, -.0008), (ring+.0002, 0), (r-.0010, 0), (r, .0012), (r, .0028), (r-.0012, .0040), (r*.85, .0063),
            (r*.7, .0085), (r*.35, .0110), (0, .0118)]
    lid = K.revolve('lid', line, white, 72)
    hole = K.move(K.revolve('hole', [(0, 0), (.0030, 0), (.0030, .0005), (0, .0005)], K.material('cutlery_dark', (.02, .02, .02), .8), 12),
                  (-.030, -.066, .0082))
    strap = K.move(_strap('strap', half, high, steel), (0, 0, .0062))
    lid = K.join(lid, strap)
    lid.name = 'lid'
    return [lid, hole]


@K.model
def veg_board():
    """What lies on the counter right of the stove, in the axes of white_kitchen with the origin at the board's corner next to the stove's front: a grey glass board with three shallots, two pieces of broccoli and a clear cup with rice (drawn solid). One picture of still things."""
    glass, edge = K.material('cutlery_board', (.44, .47, .44), .15), K.material('cutlery_board_edge', (.10, .12, .11), .3)
    brown, green = K.material('cutlery_shallot', (.20, .085, .045), .5), K.material('cutlery_broccoli', (.06, .13, .03), .95)
    cup, rice = K.material('cutlery_cup', (.60, .61, .58), .15), K.material('cutlery_rice', (.62, .60, .52), .9)
    q = [(0, 0), (.2896, -.0145), (.2521, -.2375), (-.0279, -.1879)]
    top = K.extrude('board', q[::-1], 0, .006, glass, .0012, 1)
    K.paint(top, edge, lambda c, n: abs(n.z) < .4)
    parts = [top]
    for i, (x, y, s) in enumerate(((.187, -.058, .022), (.180, -.108, .020), (.225, -.125, .026))):
        parts.append(K.move(K.revolve(f'shallot_{i}', [(0, 0), (s*.7, .003), (s, s*.75), (s*.75, s*1.35), (s*.2, s*1.7), (0, s*1.75)], brown, 20),
                            (x, y, .0062)))
    for i, (x, y, s) in enumerate(((.075, -.145, .026), (.110, -.150, .022), (.055, -.158, .017))):
        parts.append(K.move(K.revolve(f'broccoli_{i}', [(0, 0), (s*.7, .002), (s, s*.8), (s*.8, s*1.4), (0, s*1.7)], green, 12), (x, y, .0062)))
    body = K.revolve('cup', [(0, 0), (.026, 0), (.028, .002), (.0335, .050), (.0320, .050), (.0290, .034), (0, .036)], cup, 32)
    K.paint(body, rice, lambda c, n: n.z > .5 and c.z < .040)
    return parts+[K.move(body, (.030, -.078, .0062))]


LAST = (-.0722, .0464), -4.72                            # the same for `last=True`, whose table lies 139.5 mm below the arm's foot (the arm stood higher)
LATER = (.023, .010), 4.                                  # where `flag_nook(later=True)` stands before the arm: x, y and degrees


@K.model
def flag_nook(ground=-.750, h=1.75, later=False, last=False):
    """The table under the flag in the IRIS flat of 11 July 2023 (the flat of `mug_corner`; table, walls, doors and furniture measured anew), in the arm's frame, z = 0 on the maple table.
    `later`: 20 minutes on, the front chair pushed in, the cooker's cord and the bin lying otherwise (place the room at LATER then: the arm had been moved a little).
    `last`: half an hour later again (place it at LAST), no cooker; the bin stands with its narrow side to the arm, a bottle and a cup in it, and a paper bag beside the blue one.
    At its back the grey bin, a blue bag and a jar; the white cord of the cooker; a pine chair at two sides, a brown armchair with clothes, the fridge behind the arm. All of it is fixed."""
    from models.kitchen_robot_stand import _oak_floor
    from models.peninsula_kitchen import _maple
    from models.copper_pot_kitchen import _lump
    from models.frog_mug_office import T_flag
    top = K.material('frog_mug_maple', rough=.42, image=_maple(K.TEX/'peninsula_maple.jpg'))
    edge, wall = K.material('frog_mug_maple_edge', (.72, .52, .30), .45), K.material('frog_mug_corner_wall', (.70, .69, .64), .9)
    floor = K.material('frog_mug_corner_floor', rough=.5, image=_oak_floor(K.TEX/'oak_floor.jpg'))
    door, steel = K.material('frog_mug_door', (.66, .67, .62), .6), K.material('frog_mug_hinge', (.45, .45, .46), .4, .6)
    black, wood = K.material('frog_mug_jacket', (.012, .012, .014), .95), K.material('frog_mug_pine', (.66, .47, .27), .5)
    brown, seat = K.material('cutlery_armchair', (.23, .15, .095), .85), K.material('frog_mug_seat', (.10, .11, .11), .95)
    white = K.material('cutlery_white_paint', (.80, .80, .79), .6)
    x0, x1, y0, y1, X, Y0, Y1 = .443, 1.330, -.197, .688, 1.355, -.975, 2.000
    parts = [K.slab('top', (x0+.030, y0+.030, -.030), (x1-.030, y1-.030, 0), top, .9, 0)]
    parts += [K.box(n, a, b, edge, .003, 2) for n, a, b in (('rim_0', (x0, y0, -.032), (x0+.0298, y1, 0)),
                    ('rim_1', (x1-.0298, y0, -.032), (x1, y1, 0)), ('rim_2', (x0+.030, y0, -.032), (x1-.030, y0+.0298, 0)),
                    ('rim_3', (x0+.030, y1-.0298, -.032), (x1-.030, y1, 0)))]
    parts += [K.box(f'leg_{i}', (x, y, ground+.0002), (x+.055, y+.055, -.0322), edge, .004,
                    2) for i, (x, y) in enumerate(((x0+.05, y0+.05), (x1-.105, y0+.05), (x0+.05, y1-.105), (x1-.105, y1-.105)))]
    parts += [K.slab('floor', (-1.9, Y0-.1, ground-.05), (X+.1, Y1+.1, ground), floor, 1.1, 0),
              K.box('wall_flag', (X, Y0-.1, ground+.0002), (X+.1, Y1+.1, h), wall),
              K.box('wall_right', (-1.9, Y0-.1, ground+.0002), (X-.0002, Y0, h), wall),
              K.box('wall_door', (-1.9, Y1, ground+.0002), (X-.0002, Y1+.1, h), wall),
              K.box('wall_behind', (-2.0, Y0-.1, ground+.0002), (-1.9002, Y1+.1, h), wall),
              K.box('ceiling', (-2.0, Y0-.1, h+.0002), (X+.1, Y1+.1, h+.05), wall)]
    flag = K.box('flag', (X-.0040, -.465, .672), (X-.0012, .990, 1.572),
                 K.material('frog_mug_flag', rough=.85, image=T_flag(K.TEX/'frog_mug_flag.jpg', 1.445, .90)))
    parts += [K.fit_uv(flag, (.990, .672), (-.465, 1.572), (1, 2)) or flag]
    dark, blue = K.material('cutlery_keypad', (.03, .03, .035), .35), K.material('frog_mug_blueprint', (.035, .060, .28), .5)
    frame = K.material('frog_mug_frame', (.02, .018, .018), .4)
    # the door left of the flag, the other one opposite, each with a lever and a keypad
    for i, (a, b, y, s, lx) in enumerate(((.300, 1.170, Y1, -1, .400), (-.640, .270, Y0, 1, .200))):
        box = lambda n, u, v, d0, d1, z0, z1, m, r=0.: parts.append(K.box(f'{n}_{i}', (u, min(y+s*d0, y+s*d1), z0), (v, max(y+s*d0, y+s*d1), z1), m, r, 1))
        box('door', a, b, .0002, .020, ground+.012, 1.52, door, .002)
        box('jamb_l', a-.050, a-.002, .0002, .030,
            ground+.0002, 1.57, white, .003)
        box('jamb_r', b+.002, b+.050, .0002, .030, ground+.0002, 1.57, white, .003)
        box('keypad', lx-.055, lx-.005, .0202, .034, .250, .370, dark, .004)
        box('lever_plate', lx-.045, lx+.005, .0202, .034, .070, .130, steel, .010)
        box('lever', lx-.030, lx+.095, .0420, .058, .092, .110, steel, .004)
        box('lever_pin', lx-.030, lx-.012, .0342, .0418, .092, .110, steel)
    parts += [K.box('closer', (.900, Y1-.075, 1.45), (1.150, Y1-.0204, 1.53), steel, .004, 2),
              K.box('photo', (.655, Y1-.0212, .335), (.850, Y1-.0202, .640), white),
              K.box('photo_in', (.690, Y1-.0220, .370), (.810, Y1-.0213, .560), K.material('cutlery_photo', (.35, .27, .24), .6)),
              K.box('switch_0', (.140, Y1-.008, .315), (.205, Y1-.0002, .425), white, .002, 1),
              K.box('switch_1', (.395, Y0+.0002, .335), (.465, Y0+.008, .450), white, .002, 1),
              K.box('poster', (-.240, Y1-.0020, .78), (.060, Y1-.0002, 1.18), K.material('cutlery_poster', (.52, .54, .56), .7))]
    parts += [K.box('frame', (.525, Y0+.0002, .625), (1.165, Y0+.018, 1.500), frame, .002, 1),
              K.box('mount', (.548, Y0+.0182, .648), (1.142, Y0+.0190, 1.477), white),
              K.box('print', (.600, Y0+.0192, .700), (1.080, Y0+.0200, 1.430), blue)]
    # chairs: seats of dark cloth, pine frames; one in front of the table, one behind it with a black jacket
    for i, (sx, sy, by, up, coat) in enumerate(((.700, 1.000, 1.360, .100, True), (.470, .123 if later else .100 if last else .300, None, .060, False))):
        dx = .050 if later and not by else 0.
        if by:
            parts += [K.box(f'seat_{i}', (sx, sy, -.330), (sx+.42, sy+.36, -.290), seat, .008, 2)]+[K.box(f'post_{i}{j}',
                            (x, by+.004, ground+.0002), (x+.035, by+.039, up), wood, .005,
                            2) for j, x in enumerate((sx-.040, sx+.425))]
            parts += [K.box(f'rail_{i}{j}', (sx-.0048, by+.011, z), (sx+.4248, by+.031, z+.055), wood, .004,
                            2) for j, z in enumerate((.040, -.150))]+[K.box(f'leg_c{i}{j}', (x, sy+.01, ground+.0002),
                            (x+.035, sy+.045, -.3302), wood, .004, 1) for j, x in enumerate((sx+.005, sx+.38))]
            parts += [K.box('jacket', (sx+.15, by-.023, -.260), (sx+.37, by+.0035, .115), black, .010, 3)]
        else:                                                # its back stands at x = .33 in front of the table
            parts += [K.box(f'seat_{i}', (.372+dx, sy, -.330), (.740+dx, sy+.36, -.290), seat, .008,
                            2)]+[K.box(f'post_{i}{j}', (.332+dx, y, ground+.0002), (.367+dx, y+.035, up), wood, .005,
                            2) for j, y in enumerate((sy-.040, sy+.365))]
            parts += [K.box(f'rail_{i}{j}', (.340+dx, sy-.0048, z), (.360+dx, sy+.3648, z+.055), wood, .004,
                            2) for j, z in enumerate((.000, -.150))]+[K.box(f'leg_c{i}{j}', (.700+dx, y, ground+.0002),
                            (.735+dx, y+.035, -.3302), wood, .004, 1) for j, y in enumerate((sy+.005, sy+.32))]
    # the armchair in the corner, clothes on it
    parts += [K.box('arm_back', (1.130, -.930, ground+.05), (1.300, -.270, .060), brown, .035, 4),
              K.box('arm_side', (.500, -.945, ground+.05), (1.1295, -.800, -.030), brown, .030, 4),
              K.box('arm_side_2', (.500, -.400, ground+.05), (1.1295, -.270, -.040), brown, .030, 4),
              K.box('arm_seat', (.520, -.7995, ground+.05), (1.1290, -.4005, -.300), K.material('cutlery_armchair_seat', (.27, .18, .10), .9), .030, 4)]
    parts += [_lump('clothes_0', (.930, -.600, -.2998), (.170, .160, .130), K.material('cutlery_dark_cloth', (.05, .05, .07), .95), .25),
              _lump('clothes_1', (.690, -.590, -.2998), (.120, .150, .110), K.material('cutlery_violet_cloth', (.20, .18, .42), .95), .25)]
    # fridge and cupboard behind the arm
    fx0, fx1, fy = -1.000, -.250, 1.450
    parts += [K.box('fridge', (fx0, fy, ground+.03), (fx1, Y1-.05, .940), K.material('cutlery_fridge_side', (.09, .09, .09), .5), .004, 1),
              K.box('fridge_door_0', (fx0, fy-.040, .3850), (fx1, fy-.0002, .935), K.material('cutlery_fridge_steel', (.32, .32, .31), .35, .7), .008, 2),
              K.box('fridge_door_1', (fx0, fy-.040, ground+.05), (fx1, fy-.0002, .3750),
                    K.material('cutlery_fridge_steel', (.32, .32, .31), .35, .7), .008, 2), K.box('cupboard',
                    (fx0-.10, fy-.020, .990), (fx1+.050, Y1-.0004, h-.0002),
                    K.material('cabinet_maple', (.72, .56, .38), .5), .003, 1)]
    parts += [K.box(f'magnet_{i}', (x, fy-.0420, z), (x+a, fy-.0402, z+b), K.material(f'cutlery_magnet_{i}', c,
                                    .5)) for i, (x, z, a, b, c) in enumerate(((-.66, .640, .045, .070, (.85, .85, .85)),
                                    (-.560, .760, .030, .030, (.75, .70, .10)), (-.500, .690, .035, .030, (.05, .35, .30)),
                                    (-.48, .540, .060, .035, (.60, .30, .25)), (-.60, .440, .100, .035, (.35, .50, .65))))]
    # at the back of the table
    grey = K.material('frog_mug_bin', (.085, .090, .115), .45)
    walls = [K.box('bin_floor', (-.085, -.125, .0002), (.085, .125, .008), grey, .002, 1),
             K.box('bin_fill', (-.0795, -.1195, .0082), (.0795, .1195, .260), grey, .002, 1)]
    walls += [K.box(f'bin_{i}', a, b, grey, .001, 1) for i, (a, b) in enumerate((((-.085, -.125, .0082), (-.080, .125, .300)),
            ((.080, -.125, .0082), (.085, .125, .300)), ((-.0798, -.125, .0082), (.0798, -.120, .300)),
            ((-.0798, .120, .0082), (.0798, .125, .300))))]
    c, n = np.cos(np.radians(LAST[1])), np.sin(np.radians(LAST[1]))
    there = lambda x, y, z=0.: (c*(x-LAST[0][0])+n*(y-LAST[0][1]), c*(y-LAST[0][1])-n*(x-LAST[0][0]), z)     # seen in the arm's frame of the last recording, turned back into the room's
    if last:
        walls += [K.move(p, (.050, .080, .2262), (0, 0, 30)) for p in clear_green_bottle()]+[K.move(K.revolve('bin_cup',
                             [(0, 0), (.030, 0), (.034, .003), (.036, .128), (.033, .131), (0, .131)], white, 32), (-.040,
                             .085, .2604))]
        walls[1] = K.box('bin_fill', (-.0795, -.1195, .0082), (.0795, .1195, .226), grey, .002, 1)
        walls += [K.box('bin_step', (-.0790, -.1190, .2262), (-.001, .1190, .2602), white, .002, 1)]
        parts += [K.move(p, there(1.282, .467), (0, 0, 96.6-LAST[1])) for p in walls]
        parts += [K.move(p, there(1.090, .014, .0002), (0, 0, -LAST[1])) for p in _paper_bag()]
    else:
        walls += [_lump('bin_paper', (0, -.03, .2602), (.055, .060, .060), white, .3)]
        parts += [K.move(p, (1.190, .540, 0) if not later else (1.225, .468, 0), (0, 0, 12)) for p in walls]
    jar = K.revolve('jar', [(0, 0), (.041, 0), (.043, .003), (.043, .108), (.040, .112), (0, .112)], K.material('cutlery_jar', (.45, .36, .30), .3), 40)
    K.paint(jar, K.material('cutlery_jar_label', (.55, .42, .60), .5), lambda c, n: np.hypot(c.x, c.y) > .042 and .012 < c.z < .100 and c.y < .015)
    parts += [K.move(jar, (1.285, -.080, .0002)),
              K.move(K.revolve('jar_cap', [(0, .1122), (.044, .1122), (.044, .128), (0, .128)], white, 40), (1.285, -.080, .0002))]
    parts += [_lump('blue_bag', (1.255, .080, .0002) if not last else there(1.190, -.055, .0002), (.075, .115, .150),
                    K.material('cutlery_blue_bag', (.05, .24, .60), .4), .22)]
    cord = K.material('cutlery_cord', (.80, .80, .78), .5)
    if last:
        lines = []
    elif later:                                              # seen in the arm's frame of that recording, turned back into the room's
        c, n = np.cos(np.radians(LATER[1])), np.sin(np.radians(LATER[1]))
        back = lambda x, y: (c*(x-LATER[0][0])+n*(y-LATER[0][1]), c*(y-LATER[0][1])-n*(x-LATER[0][0]))
        lines = [[back(*p) for p in l] for l in ([(.948, .008), (.944, -.038), (.920, -.090), (.890, -.118)],
                [(1.060, .2875), (1.090, .3205), (1.150, .322), (1.200, .300), (1.225, .262), (1.200, .230)])]
    else:
        lines = [(1.118, .160), (1.110, .215), (1.050, .245), (.985, .243), (.920, .262), (.835, .281), (.800, .262),
                 (.812, .236), (.880, .226), (.970, .232)], [(.936, -.075), (.890, -.149), (.800, -.180)]
    parts += [K.sweep(f'cord_{i}', K.smooth([(x, y, .0034) for x, y in line], 6), K.circle(.0030, 8), cord, up=(0, 0, 1)) for i, line in enumerate(lines)]
    lamp = K.material('frog_mug_corner_lamp', (1., .97, .90), .5, emit=14.)
    return K.cut_up(parts+[K.box(f'lamp_{i}', (x, y, h-.04), (x+.45, y+.45, h-.0002),
                                 lamp) for i, (x, y) in enumerate(((.10, -.45), (.10, .70), (-.90, .10)))])


def _paper_bag(w=.147, h=.228):
    """Standing bag of brown paper, flat at the top, a white label with a blue band towards -x."""
    paper, label = K.material('cutlery_kraft', (.50, .30, .13), .8), K.material('cutlery_kraft_label', (.80, .80, .78), .6)
    blue, ink = K.material('cutlery_kraft_band', (.10, .28, .45), .6), K.material('cutlery_kraft_ink', (.05, .05, .06), .6)
    loops = [[(x, y, z) for x, y, _ in _squarish(a, b, z, 48, 3.)] for z, a, b in ((0, .028, .050), (.004, .032, .056),
            (.030, .034, .060), (.090, .028, .065), (.150, .016, .070), (.195, .005, w/2-.001), (h, .0025, w/2))]
    dense = [[tuple(np.add(np.multiply(p, 1-t), np.multiply(q, t))) for p, q in zip(a, b)] for a, b in zip(loops,
            loops[1:]) for t in np.linspace(0, 1, 7)[:-1]]+[loops[-1]]
    bag = K.loft('paper_bag', dense, paper)
    front = lambda c, n, y, a, b: n.x < -.5 and abs(c.y) < y and a < c.z < b
    K.paint(bag, label, lambda c, n: front(c, n, .046, .018, .125))
    K.paint(bag, blue, lambda c,
            n: front(c, n, .046, .098, .110))
    K.paint(bag, ink, lambda c, n: front(c, n, .030, .078, .092))
    return [bag]


@K.model
def white_cooker(r=.1333):
    """White rice cooker, shut, on z = 0: straight body, a lid with a grey seam and a grip in its middle along x, a grey panel with a small screen towards +x. One piece."""
    white, seam = K.material('cutlery_cooker_white', (.84, .85, .85), .3), K.material('cutlery_cooker_seam', (.45, .47, .48), .4)
    grey, dark = K.material('cutlery_cooker_panel', (.42, .44, .46), .35, .4), K.material('cutlery_cooker_screen', (.03, .035, .03), .3)
    body = K.revolve('cooker', [(0, 0), (r-.018, 0), (r-.012, .004), (r-.005, .022), (r-.001, .060), (r-.001, .188),
                                (r-.003, .192), (r-.003, .196), (r, .199), (r, .216), (r-.006, .226), (r-.022, .234),
                                (.075, .240), (0, .242)], white, 80)
    K.paint(body, seam, lambda c, n: .188 < c.z < .199 and np.hypot(c.x, c.y) > r-.004)
    grip = K.sweep('grip',
                   K.smooth([(-.062, 0, .2395), (-.045, 0, .256), (0, 0, .263), (.045, 0, .256), (.062, 0, .2395)], 6),
                   K.rounded_rect((-.013, -.0045), (.013, .0045), .003, 3), white, (0, 1, 0))
    K.paint(grip, grey, lambda c, n: abs(c.x) < .030 and n.z > .5)
    arc = lambda q, a: [((q)*np.cos(t), (q)*np.sin(t)) for t in np.linspace(-a, a, 13)]
    panel = K.extrude('panel', arc(r+.0035, .42)+arc(r-.0005, .42)[::-1], .040, .138, grey, .001, 1)
    screen = K.extrude('screen', arc(r+.0045, .16)+arc(r+.0036, .16)[::-1], .085, .115, dark)
    keys = [K.extrude(f'key_{i}',
                      [(q*np.cos(t+a), q*np.sin(t+a)) for q, ts in ((r+.0045, (-.05, 0, .05)), (r+.0036, (.05, 0, -.05))) for t in ts],
                      z, z+.012,
                      white) for i, (a, z) in enumerate(((-.28, .092), (.28, .092), (-.16, .058), (0, .058), (.16, .058)))]
    return [K.join(body, grip), panel, screen]+keys


@K.model
def glass_bowl(r=.0755, h=.0785, wall=.0045):
    """Round dish of clear glass with a thick bluish rim, on z = 0; rings of points every 4 mm near the rim for the jaws. A white scrap lies on its floor and belongs to it."""
    glass, rim = K.material('cutlery_glass', (.90, .955, .94), .06, clear=.95), K.material('cutlery_glass_rim', (.30, .62, .66), .08, clear=.55)
    R = lambda z: float(np.interp(z, (.004, .010, .020, .050, h-.008, h-.004, h-.0015), (r-.0125, r-.0070, r-.0040, r-.0022, r-.0015, r-.0002, r)))
    zs = [.010, .015, .020, .028, .036, .044, .050, .054, .058, .062, .066, .070, h-.004, h-.0015]
    out = [(0, .0008), (.052, .0008), (.056, 0), (r-.0160, .0012), (r-.0125, .0040)]+[(R(z), z) for z in zs]
    ins = [(R(z)-wall-(.0008 if z > h-.006 else 0), z) for z in zs[::-1]]+[(r-.0220, .0066), (.045, .0060), (0, .0060)]
    bowl = K.revolve('bowl', out+[(R(h)-.0014, h), (R(h)-wall+.0004, h)]+ins, glass, 80)
    K.paint(bowl, rim, lambda c, n: c.z > h-.0045)
    return [bowl, K.move(K.box('scrap', (-.015, -.009, .0062), (.013, .010, .0125), K.material('cutlery_scrap', (.84, .83, .78), .8), .003, 2),
                         (-.022, -.030, 0), (0, 0, 30))]


@K.model
def orange_lid(r=.0815, h=.0088):
    """Flat orange lid of soft plastic lying on z = 0, open side down: a rounded edge, a faint groove on top. Drawn and weighed as one disc."""
    orange, line = K.material('cutlery_lid_orange', (.97, .36, .008), .5), K.material('cutlery_lid_groove', (.84, .29, .006), .55)
    lid = K.revolve('lid', [(0, 0), (.030, 0), (.055, 0), (r-.0015, 0), (r, .0012), (r, h-.0030), (r-.0008, h-.0010),
                            (r-.0030, h), (.0660, h), (.0650, h-.0005), (.0635, h-.0005), (.0625, h), (.040, h), (.020, h),
                            (0, h)], orange, 80)
    K.paint(lid, line, lambda c, n: .0628 < np.hypot(c.x, c.y) < .0657 and c.z > h-.001)
    return [lid]


def _squarish(a, b, z, n=48, p=5.):
    """Closed loop round a rounded rectangle with half sides a and b (a superellipse) at height z."""
    t = np.linspace(0, 2*np.pi, n, endpoint=False)
    r = (np.abs(np.cos(t)/a)**p+np.abs(np.sin(t)/b)**p)**(-1/p)
    return [(q*np.cos(u), q*np.sin(u), z) for q, u in zip(r, t)]


@K.model
def cutlery_clear_jar(lid=False, a=.0365, wall=.0016):
    """Clear plastic jar with rounded square sides 73 mm apart, a round neck and paper labels on two sides, standing on z = 0, empty; with `lid` its green lid sits on it (one thing then).
    A ring of points every few mm up the sides, where jaws take it."""
    clear = K.material('cutlery_jar_clear', (.86, .89, .88), .12, clear=.80)
    green, white = K.material('cutlery_jar_green', (.005, .16, .095), .45), K.material('cutlery_jar_white', (.78, .80, .77), .5)
    dark, pic = K.material('cutlery_jar_dark', (.015, .10, .060), .45), K.material('cutlery_jar_picture', (.55, .33, .22), .5)
    out = [(.0290, 0, 3.), (.0330, .0012, 3.6), (a-.0008, .0060, 4.5),
           (a, .0120, 5.)]+[(a, z, 5.) for z in np.arange(.018, .100, .006)]+[(a, .1000, 5.), (a-.0010, .1080, 4.4),
           (.0338, .1155, 3.6), (.0310, .1220, 3.), (.0280, .1275, 2.4), (.0258, .1320, 2.), (.0254, .1360, 2.),
           (.0254, .1440, 2.), (.0254, .1520, 2.), (.0246, .1537, 2.)]
    ins = [(.0238, .1537, 2.), (.0236, .1360, 2.), (.0262, .1270, 2.4), (.0322, .1140, 3.6), (a-wall, .1000, 5.),
           (a-wall, .0500, 5.), (a-wall, .0100, 4.5), (.0300, .0034, 3.4), (.0150, .0030, 2.)]
    jar = K.loft('jar', [_squarish(q, q, z, p=p) for q, z, p in out+ins], clear)
    turn = lambda c: np.degrees(np.arctan2(c.y, c.x)) % 360
    side = lambda c, n: np.hypot(c.x, c.y) > .0330 and n.x*c.x+n.y*c.y > 0
    K.paint(jar, green, lambda c, n: side(c, n) and .042 < c.z < .090 and 121 < turn(c) < 181)
    K.paint(jar, white, lambda c, n: side(c, n) and (.012 < c.z < .042 and 121 < turn(c) < 181 or .012 < c.z < .100 and 211 < turn(c) < 219))
    K.paint(jar, dark, lambda c, n: side(c, n) and .012 < c.z < .100 and 219 < turn(c) < 309 and not (239 < turn(c) < 279 and .012 < c.z < .072))
    K.paint(jar, pic, lambda c, n: side(c, n) and .012 < c.z < .072 and 239 < turn(c) < 279)
    return [jar]+([K.move(p, (0, 0, .1386)) for p in cutlery_green_lid()] if lid else [])


@K.model
def cutlery_green_lid(r=.0295, h=.0175):
    """Green screw lid, lying as on the jar: open side down on z = 0, its hollow 27 mm in radius and 15.2 mm deep. A ring of points every 3 mm up its side."""
    green = K.material('cutlery_lid_green', (.06, .62, .16), .45)
    side = [(r, z) for z in np.arange(.003, h-.002, .003)]
    return [K.revolve('lid', [(0, .0152), (.0265, .0152), (.0270, .0146), (.0270, .0010), (.0278, 0), (r-.0006, 0),
                              (r, .0008)]+side+[(r, h-.0012), (r-.0012, h), (.020, h), (0, h)], green, 80)]


@K.model
def clear_green_bottle(a=.0400, b=.0440, h=.190):
    """Large bottle of clear dark green plastic with a green lid, shut; flat sides with bevelled edges, a grey table of small print on the side towards -x, on z = 0."""
    glass = K.material('cutlery_bottle_green', (.012, .22, .11), .2, clear=.35)
    lid, print_ = K.material('cutlery_lid_green', (.06, .62, .16), .45), K.material('cutlery_bottle_print', (.42, .50, .47), .5)
    light = K.material('cutlery_bottle_top', (.10, .40, .28), .2, clear=.35)
    def ring(q, z):
        x, y, e = a*q, b*q, .014*q
        return [(x, -y+e, z), (x, 0, z), (x, y-e, z), (x-e, y, z), (0, y, z), (-x+e, y, z), (-x, y-e, z), (-x, 0, z),
                (-x, -y+e, z), (-x+e, -y, z), (0, -y, z), (x-e, -y, z)]
    body = K.loft('bottle', [ring(q, z) for q, z in ((.90, 0), (.97, .004), (1., .012), (1., .020), (1., .040), (1., .060),
                                  (1., .100), (1., .125), (1., .137), (.93, .148), (.80, .157), (.62, .1635))], glass)
    K.paint(body, light, lambda c, n: c.z > .137)
    K.paint(body, print_, lambda c, n: n.x < -.9 and .012 < c.z < .137)
    K.paint(body, K.material('cutlery_jar_white', (.78, .80, .77), .5), lambda c, n: n.y < -.9 and .012 < c.z < .045)
    return [body, K.revolve('cap', [(0, .1637), (.0355, .1637), (.0362, .1645), (.0362, h-.0015), (.0348, h), (0, h)], lid, 48)]


@K.model
def steamer(r=.0950):
    """White plastic bowl with two flat handles along x and a frosted dome on it, shut, on z = 0. One piece."""
    white, frost = K.material('cutlery_steamer_white', (.80, .80, .76), .45), K.material('cutlery_steamer_dome', (.80, .82, .80), .35)
    body = K.revolve('steamer', [(0, 0), (.066, 0), (.071, .003), (.082, .030), (r-.004, .076), (r+.010, .080),
                                 (r+.010, .086), (r-.004, .088), (r-.006, .110), (.080, .138), (.062, .153), (.030, .162),
                                 (0, .164)], white, 64)
    K.paint(body, frost, lambda c, n: c.z > .087)
    ear = [(.150*np.cos(t) if abs(np.cos(t)) > .2 else .03*np.sign(np.cos(t)), .036*np.sin(t)) for t in np.linspace(0, 2*np.pi, 40, endpoint=False)]
    return [K.join(body, K.extrude('ears', ear, .0812, .0848, white, .001, 1))]


@K.model
def july_kitchen(ground=-.838):
    """`round_stove` without the lid on its back right coil (here the lid is a thing of its own)."""
    from models.stove_and_spoon import round_stove
    parts = getattr(round_stove, '__wrapped__', round_stove)(ground=ground)
    out = []
    for p in parts:
        if p.name.startswith(('july_lid', 'july_grip')):
            K.bpy.data.objects.remove(p)
        else:
            out.append(p)
    return out


@K.model
def blue_grip_lid(r=.1530, dome=.0400, grip=.0850):
    """Big domed glass lid with a steel band round its edge and a bow with a thick blue grip along x, 110 mm from bolt to bolt. z = 0 is the lower face of the band. Rings of points along the grip, for the jaws."""
    glass, steel = K.material('cutlery_lid_glass', (.86, .90, .90), .06, clear=.92), K.material('lid_band', (.70, .69, .67), .2, .95)
    blue = K.material('cutlery_lid_grip', (.035, .040, .19), .45)
    a, t = r-.0070, .0045
    h = lambda q: .0085+dome*(1-(q/a)**2)
    line = [(0, h(0)-t)]+[(q, h(q)-t) for q in np.linspace(.012, r-.012, 12)]+[(r-.0085, .0020), (r-.0065, .0003),
            (r-.0020, 0), (r-.0004, .0010), (r, .0030), (r, .0070), (r-.0015, .0088), (a-.0010, .0092)]
    line += [(q, h(q)) for q in np.linspace(a-.0030, .012, 13)]+[(0, h(0))]
    lid = K.revolve('lid', line, glass, 112)
    K.paint(lid, steel, lambda c, n: np.hypot(c.x, c.y) > r-.0088)
    foot = .055
    z = h(foot)
    # tabs and posts of flat steel, the grip a soft oval, thickest in the middle
    flat = [(.0052*(1 if c > 0 else -1)*abs(c)**.35, .0014*(1 if s > 0 else -1)*abs(s)**.7) for c, s in K.circle(1., 16)]
    u = [(foot+.0070, z-.0010), (foot, z+.0016), (foot-.0070, z+.0034), (foot-.0115, z+.0100), (foot-.0155, grip-.0070), (foot-.0200, grip-.0010)]
    bow = [K.sweep(f'post_{i}', K.smooth([(s*x, 0, v) for x, v in u], 5), flat, steel, up=(0, 1, 0)) for i, s in enumerate((1, -1))]
    bolts = [K.move(K.revolve(f'bolt_{i}', [(0, -.0040), (.0046, -.0040), (.0046, .0044), (.0036, .0056), (0, .0060)], steel, 20),
                    (s*foot, 0, z)) for i, s in enumerate((1, -1))]
    xs = np.linspace(-.0410, .0410, 24)
    wide = lambda x: .0052+.0032*np.cos(pi*x/.094)
    high = lambda x: grip+.0030*(1-(x/.041)**2)
    rings = [[(x, wide(x)*cos(v), high(x)+1.05*wide(x)*sin(v)) for v in np.linspace(0, 2*pi, 20, endpoint=False)] for x in xs]
    handle = K.loft('grip', rings, blue)
    for p in (*bow, *bolts, handle):
        lid = K.join(lid, p)
    lid.name = 'lid'
    return [lid]


@K.model
def flat_white_plate(r=.1130, high=.0148, scrap=(-.010, .016)):
    """Flat white dinner plate, 226 mm, with a scrap of garlic on it that belongs to it. z = 0 is what it stands on."""
    from models.copper_pot_kitchen import _lump
    white = K.material('cutlery_plate_white', (.86, .87, .86), .2)
    plate = K.revolve('plate', [(0, .0030), (.060, .0030), (.0625, 0), (.0670, 0), (.0700, .0022), (.0850, .0070),
                                (r-.0060, high-.0040), (r-.0012, high-.0012), (r, high-.0004), (r-.0008, high),
                                (r-.0040, high-.0002), (.0850, .0102), (.0740, .0066), (.0700, .0058),
                                (0, .0058)], white, 88)
    return [plate, K.move(_lump('scrap', (0, 0, 0), (.022, .018, .020), K.material('cutlery_scrap', (.74, .70, .56), .5), .4), (*scrap, .0060))]
