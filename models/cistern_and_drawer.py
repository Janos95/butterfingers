"""Bathroom fittings measured in the two TRI room cameras."""
from math import radians

from models import kit as K
from models.kit import model


@model
def cistern():
    """Origin at the chrome spindle. +Y out of the tank, +X towards the paddle."""
    white = K.material('porcelain114', (.94, .94, .92), .21)
    metal = K.material('nickel114', (.58, .55, .49), .29, .8)
    tile = K.material('slate114', (.105, .108, .107), .42)
    blue = K.material('ocean114', (.12, .25, .31))
    parts = [
        K.box('lamp', (-.78, .12, 1.20), (.20, .82, 1.24),
              K.material('opal114', (1., .98, .92), emit=10.)),
        K.box('window', (-.75, -.215, .23), (.47, -.197, 1.07),
              K.material('sky114', (.8, .92, 1.), emit=2.2)),
        *[K.box(f'blind{i}', (-.75, -.196, .24+i*.053), (.47, -.17, .272+i*.053), white)
          for i in range(15)],
        K.box('tank', (-.356, -.210, -.29), (.042, -.034, .065), white, .021),
        K.box('cap', (-.378, -.218, .065), (.063, -.004, .104), white, .012),
        K.box('tissues', (-.270, -.190, .104), (-.156, -.077, .234), blue, .003),
        K.box('paper', (-.245, -.155, .234), (-.192, -.138, .316), white, .007),
        K.box('floor', (-1.6, -.22, -.80), (1.1, 1.5, -.76), tile),
        K.box('wall', (-1.6, -.25, -.76), (1.1, -.22, 1.5), tile),
        K.move(K.revolve('mount', [(0, 0), (.025, 0), (.024, .006), (.012, .013),
                                   (.008, .015), (.008, .022), (0, .022)], metal, 32),
               (0, -.034, 0), (-90, 0, 0)),
    ]
    for name, rings in [('bowl', [(-.76, .122, .205), (-.70, .11, .18), (-.57, .090, .14),
                                  (-.47, .172, .292), (-.35, .183, .305)]),
                        ('seat', [(-.35, .178, .298), (-.324, .182, .302), (-.317, .175, .295)])]:
        parts.append(K.loft(name, [[(x, y, z) for x, y in K.oval(-.157, .105, a, b, b, 2.45)]
                                   for z, a, b in rings], white))
    # Turned stem with a flattened oval thumb pad, one closed surface.
    sections = [(-22, 1), (-20, 6), (-16, 6), (-10, 4), (-7, 9), (0, 12), (7, 9),
                (11, 4), (15, 4), (18, 6), (22, 8), (27, 10), (32, 11), (37, 11),
                (42, 10), (47, 9), (52, 7), (56, 4), (57, 1)]
    lever = K.loft('lever', [[(x*.001, y*.001, z*.001) for y, z in
                              K.oval(0, 0, a, min(a, 8), min(a, 8), n=20)]
                             for x, a in sections], metal)
    return parts+[lever], {'lever': dict(joint='hinge', axis=[0., 1., 0.],
                                         limits=[0., radians(27)], q0=0.)}


@model
def packet_drawer():
    """WEIRD stove kitchen. Replace the solid right cabinet with a drawer bay."""
    from models.sponge_and_sink import sponge_stove_kitchen

    kitchen, _ = sponge_stove_kitchen()
    parts = [p for p in kitchen if p.name not in ('front_3', 'pull_3', 'cab_r')]
    # This session's panel corner triangulates 13 mm left and 14 mm lower
    # relative to the pull. Keep the oven and hob together under the panel.
    for part in parts:
        if part.name.startswith(('panel_side', 'wall')):
            continue
        if part.name.startswith(('panel', 'display', 'stove_body', 'cooktop', 'oven_',
                                 'bar', 'griddle', 'grate_', 'rod_', 'knob')):
            part.data.transform(K.Matrix.Diagonal((.744/.757, 1., 1., 1.)))
            part.location.x *= .744/.757
            part.location.z -= .014
    wood = K.material('maple114', (.57, .34, .16), .47)
    steel = K.material('steel114', (.74, .73, .70), .31, .8)
    parts.extend([
        K.box('lower', (.763, .112, -.814), (1.435, .699, -.189), wood),
        K.box('right', (1.095, .112, -.188), (1.435, .699, -.039), wood),
        K.box('back', (.763, .644, -.188), (1.094, .699, -.039), wood),
    ])
    drawer = K.box('drawer', (.769, .0925, -.165), (1.09, .111, -.049), wood, .002)
    pull = K.sweep('handle', [(x, y, -.101) for x, y in
                             [(.8815, .096), (.8815, .069), (.887, .063),
                              (.972, .063), (.9775, .069), (.9775, .096)]],
                   K.circle(.0045, 12), steel, up=(0, 0, 1))
    K.join(drawer, pull)
    tray = K.box('tray', (.781, .109, -.158), (1.078, .585, -.070), wood, .002)
    K.cut(tray, K.box('inside', (.791, .115, -.148), (1.068, .575, -.058), wood))
    K.join(drawer, tray)
    # Packed contents move with the tray. Their tops stay below the counter.
    for i, rgb in enumerate(((.39, .56, .12), (.90, .82, .65), (.47, .22, .12))):
        x = .790+i*.092
        K.join(drawer, K.box(f'pack{i}', (x, .121+i*.014, -.151),
                             (x+.090, .336, -.063-i*.005),
                             K.material(f'wrapper114{i}', rgb), .008))
    return parts+[drawer], {'drawer': dict(joint='slide', axis=[0., -1., 0.],
                                            limits=[0., .40], q0=.215)}


@model
def charms():
    """Four small plush toys on the play counter, fixed as in the recording."""
    from math import cos, pi, sin

    parts = []
    cream = K.material('felt114', (.94, .83, .63), .9)
    dark = K.material('eyes114', (.04, .035, .025), .5)

    def ball(pos, size, mat):
        x, y, z = pos
        a, b, h = size
        parts.append(K.loft('felt', [[(x+a*cos(t)*u, y+b*cos(t)*v, z+h*sin(t))
                                      for u, v in K.circle(1., 16)]
                                     for t in [pi*i/20 for i in range(-9, 10)]], mat))

    for i, (x, y, color) in enumerate(((-.068, .410, (.25, .23, .24)),
                                       (-.121, .361, (.28, .25, .10)),
                                       (-.104, .270, (.99, .56, .52)),
                                       (-.170, .195, (.22, .68, .88)))):
        coat = K.material(f'plush114{i}', color, .88)
        ball((x, y, .024), (.031, .024, .024), coat)
        ball((x-.030, y, .018), (.016, .017, .016), cream if i in (1, 3) else coat)
        for side in (-1, 1):
            ball((x-.038, y+.011*side, .027), (.003, .003, .003), dark)
            ball((x+.008, y+.020*side, .011), (.016, .010, .010), cream if i in (1, 3) else coat)
    return parts


@model
def walnut():
    """Stone counter and four fronts. Origin on shut second front at pull height."""
    from models.lab_tableware import cut_up
    from models.stone_counter import _olive_granite

    oak = K.material('walnut114', (.32, .15, .082), .4)
    pale = K.material('birch114', (.84, .59, .29), .5)
    brass = K.material('bronze114', (.39, .26, .16), .3, .78)
    iron = K.material('iron114', (.33, .32, .30), .3, .7)
    stone = K.material('stone114', rough=.24, image=_olive_granite(K.TEX/'stone114.jpg'))
    wall = K.material('plaster114', (.79, .72, .58))
    parts = [
        K.box_uv(K.box('slab', (-.037, -.221, .218), (.62, 1.77, .257), stone, .006), .62),
        K.box('next', (.027, .211, -.58), (.62, 1.77, .217), oak),
        K.box('upper', (.026, -.208, .081), (.62, .209, .217), oak),
        K.box('bottom', (.026, -.208, -.58), (.62, .209, -.083), oak),
        K.box('back', (.54, -.208, -.082), (.62, .209, .08), oak),
        K.box('fridge', (-.082, -.965, -.63), (.62, -.226, 1.20), iron, .015),
        K.box('wall', (.621, -1.25, -.65), (.66, 1.8, 1.8), wall),
        K.box('floor', (-1.6, -1.25, -.70), (.66, 1.8, -.651), oak),
        K.box('window', (.611, .243, .39), (.62, 1.46, 1.18),
              K.material('day114', (.78, .9, 1.), emit=2.5)),
        K.box('lamp', (-.853, -.60, 1.48), (.31, .64, 1.51),
              K.material('milk114', (1., .94, .83), emit=13.)),
    ]
    # Knife block, spice tower and red storage lids at the back of the stone.
    black = K.material('knife114', (.041, .032, .025))
    ruby = K.material('ruby114', (.74, .032, .03), .28)
    parts.append(K.box('block', (.251, -.188, .2572), (.418, -.083, .462), pale, .007))
    for i in range(4):
        x = .269+i*.041
        parts.append(K.box('knife', (x, -.143, .462), (x+.017, -.118, .58-i*.012), black, .007))
    for z in (.2572, .353, .449):
        parts.append(K.move(K.revolve('rack', [(0, 0), (.091, 0), (.091, .008), (0, .008)], iron, 32), (.389, .057, z)))
    parts.append(K.box('support', (.38, .048, .2652), (.398, .066, .449), brass))
    for z in (.266, .362):
        for x, y in ((.33, .057), (.448, .057), (.389, -.002), (.389, .116)):
            parts.append(K.move(K.revolve('jar', [(0, 0), (.023, 0), (.023, .073), (.021, .084), (0, .084)], brass, 24), (x, y, z)))
    for x, y in ((.26, .72), (.075, .86)):
        parts.append(K.move(K.revolve('tin', [(0, 0), (.079, 0), (.092, .065), (0, .065)], iron, 40), (x, y, .2572)))
        parts.append(K.move(K.revolve('lid', [(0, 0), (.095, 0), (.095, .009), (.090, .012), (0, .012)], ruby, 40), (x, y, .3223)))
    for i, z in enumerate((.149, -.16, -.36, -.50)):
        h = .065 if i < 2 else .060
        parts.append(K.box('fixed', (0, -.204, z-h), (.025, .204, z+h), oak, .004))
        parts.append(K.sweep('pull', [(0., -.055, z), (-.028, -.05, z),
                                     (-.028, .05, z), (0., .055, z)], K.circle(.006), brass, (0, 0, 1)))
    drawer = K.box('drawer', (0, -.204, -.072), (.023, .204, .072), oak, .004)
    K.join(drawer, K.sweep('handle', [(.003, -.055, 0), (-.024, -.05, 0),
                                      (-.030, -.040, 0), (-.030, .04, 0),
                                      (-.024, .05, 0), (.003, .055, 0)], K.circle(.006), brass, (0, 0, 1)))
    tray = K.box('tray', (.021, -.181, -.06), (.501, .181, .039), pale, .002)
    K.cut(tray, K.box('cut', (.026, -.168, -.046), (.488, .168, .06), pale))
    K.join(drawer, tray)
    for i, (x, y, rgb) in enumerate(((.045, -.064, (.088, .07, .05)), (.212, -.165, (.55, .32, .19)),
                                     (.282, -.009, (.77, .68, .54)))):
        K.join(drawer, K.box('fold', (x, y, -.049), (x+.151, y+.15, .025),
                             K.material(f'mitt114{i}', rgb, .94), .012))
    return cut_up(parts)+[drawer], {'drawer': dict(joint='slide', axis=[-1., 0., 0.],
                                                  limits=[0., .405], q0=.344)}


@model
def cistern_sink():
    """IRIS sink with the flared aerator at 247 mm radius."""
    import bpy
    from models.valve_and_sink import white_sink_kitchen

    parts, joints = white_sink_kitchen(rack_box=True)
    bpy.data.objects.remove(parts.pop(-2), do_unlink=True)
    chrome = K.material('birch_chrome114', (.63, .66, .68), .19, .91)
    path = K.smooth([(0, -.020, .083), (0, -.065, .098), (0, -.135, .120),
                     (0, -.198, .140), (0, -.238, .150)], 14)
    tube = K.sweep('tap', path, K.circle(.011, 20), chrome, up=(0, 0, 1))
    nozzle = K.move(K.revolve('nozzle114', [(0, .126), (.018, .126), (.018, .130), (.017, .135),
                                           (.016, .140), (.015, .145), (.014, .150), (.012, .154),
                                           (0, .154)], chrome, 24), (0, -.247, 0))
    tap = K.join(tube, nozzle)
    tap.name = 'tap'
    parts.insert(-1, tap)
    return parts, joints
