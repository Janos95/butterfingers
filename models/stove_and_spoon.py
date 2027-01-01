"""The electric stove of copper_pot_kitchen.py on another day: steel lid with a blue grip on the back right coil, steel tool holder between the back coils, coffee machine and blender on the left counter,
the arm's table let down by 11.5 cm; its pot with a point every 4 mm down to where jaws reach, a wooden spoon. Measured in DROID IRIS+226b9f35+2023-07-11-13h-39m-05s with both room cameras."""
from math import pi, sin

import bmesh
import numpy as np

from models import kit as K
from models.copper_pot_kitchen import BURNERS, _lump, copper_pot, copper_stove


@K.model
def copper_pot_dense(height=.1239):
    """copper_pot with extra rings of points in the upper 45 mm of its wall, one every 4 mm: the engine finds contacts at points."""
    pot = copper_pot()[0]
    bm = bmesh.new()
    bm.from_mesh(pot.data)
    for z in np.arange(height-.045, height-.007, .004):
        faces = [f for f in bm.faces if min(v.co.z for v in f.verts) < z-1e-4 and max(v.co.z for v in f.verts) > z+1e-4 and all((v.co.x**2+v.co.y**2)**.5 < .121 for v in f.verts)]
        keep = {v for f in faces for v in f.verts}
        edges = {e for f in faces for e in f.edges}
        bmesh.ops.bisect_plane(bm, geom=list(keep)+list(edges)+faces, plane_co=(0, 0, z), plane_no=(0, 0, 1), dist=1e-6)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bm.to_mesh(pot.data)
    bm.free()
    return [pot]


@K.model
def olive_spoon(L=.300, wide=.0090, bowl=.0270):
    """Flat wooden cooking spoon, lying on its back; the end of the handle is the origin, the bowl is at +x."""
    wood, hole = K.material('spoon_olive', (.80, .60, .36), .5), K.material('spoon_burn', (.20, .10, .05), .7)
    loops = []
    for x in [0, .003, .010, *np.linspace(.025, L-.105, 9), *np.linspace(L-.092, L-.006, 12), L-.002, L]:
        t = np.clip((x-(L-.098))/.098, 0, 1)
        w = wide*(1-.45*max(0, 1-x/.008)**2)+(bowl-wide)*sin(pi*t**.62)**1.2 if t < 1 else .004
        w = max(w, bowl*(max(0, 1-((x-(L-.036))/.036)**2))**.5) if x > L-.036 else w
        w, h = max(w, .004), .0030-.0004*t
        loops.append([(x, y, h+z) for y, z in K.oval(0, 0, w, h, h, 3., 24)])
    ob = K.loft('spoon', loops, wood)
    K.paint(ob, hole, lambda c, n: L-.050 < c.x < L-.028 and n.z > .8 and abs(sin(560*c.x)) < .35 and abs(c.y) < .010)
    return [ob]


@K.model
def round_stove(ground=-.838, h=1.55):
    """copper_stove with what stood round it that day. Origin as there: middle of the stove's front edge; the stove's top is at -.019, the counters' at -.017. All of it is fixed and simplified."""
    gone = ('fridge', 'other_', 'toaster', 'mill', 'holder', 'spoon', 'turner', 'ladle', 'whisk', 'slice', 'bottle_',
            'towel', 'filter', 'blue_box', 'cabinet', 'blender')
    parts = [p for p in copper_stove(ground, h) if not p.name.startswith(gone)]
    top, z = -.0190, -.0168
    steel, white = K.material('steel_brushed', (.62, .61, .58), .32, .85), K.material('kitchen_white', (.84, .85, .85), .4)
    dark = K.material('kitchen_black', (.022, .022, .025), .35)
    wood, wall = K.material('cabinet_maple', (.72, .56, .38), .5), K.material('flat_wall_white', (.80, .80, .79), .8)
    blue = K.material('grip_blue', (.05, .06, .20), .4)
    stone = next(m for p in parts if p.name == 'counter_left' for m in p.data.materials)
    # Left counter goes on to a white wall with a red picture; cupboards above it; the hood over the stove.
    parts += [K.box_uv(K.box('counter_left_b', (0, 1.0204, z-.0402), (.6602, 1.2000, z-.0002), stone, .002, 1), .62),
              K.box('base_left_b', (.026, 1.0204, ground+.10), (.655, 1.1995, z-.0406), wood),
              K.box('wall_door', (-.30, 1.2004, ground), (.680, 1.26, h-.002), wall)]
    parts += [K.box('front_left', (.010, .392, ground+.11), (.0258, .790, z-.055), wood, .0015, 1),
              K.box('front_left_b', (.010, .795, ground+.11), (.0258, 1.195, z-.055), wood, .0015, 1)]
    parts += [K.sweep(f'pull_left_{i}',
                      K.smooth([(.0098, y, -.11), (-.018, y, -.11), (-.018, y, -.24), (.0098, y, -.24)], 5),
                      K.circle(.005, 10), steel, up=(0, 1, 0)) for i, y in enumerate((.745, .840))]
    red, night = K.material('picture_red', (.62, .10, .045), .5), K.material('picture_night', (.10, .02, .03), .5)
    sun = K.material('picture_sun', (.80, .35, .10), .5)
    parts += [K.box('picture', (-.200, 1.182, .640), (.130, 1.2002, 1.115), dark, .002, 1),
              K.box('picture_red', (-.185, 1.1805, .655), (.115, 1.1818, 1.100), red),
              K.box('picture_hills', (-.185, 1.1795, .655), (.115, 1.1803, .755), night),
              *[K.box(f'picture_rock_{i}', (x, 1.1785, .735), (x+w, 1.1793, .735+t), night, .0003,
                      1) for i, (x, w, t) in enumerate(((-.150, .060, .16), (-.040, .050, .11)))], K.move(K.revolve('picture_sun',
                      [(0, 0), (.022, 0), (.022, .0008), (0, .0008)], sun, 28), (.030, 1.1803, 1.015), (90, 0, 0))]
    parts += [K.box('upper_left', (.350, .420, .480), (.6600, 1.1998, 1.30), wood, .002, 1)]+[K.box(f'upper_left_door_{i}',
                    (.334, a, .482), (.3498, b, 1.298), wood, .0015,
                    1) for i, (a, b) in enumerate(((.422, .805), (.809, 1.196)))]
    parts += [K.sweep(f'upper_pull_{i}', K.smooth([(.3338, y, .54), (.306, y, .54), (.306, y, .67), (.3338, y, .67)], 5),
                      K.circle(.005, 10), steel, up=(0, 1, 0)) for i, y in enumerate((.770, .845))]
    hood = K.extrude('hood', [(.200, .665), (.6596, .665), (.6596, .800), (.340, .800), (.200, .715)], -.380, .380,
                     K.material('hood_black', (.03, .03, .032), .4), .004, 2, axes='xzy')
    parts += [hood, K.box('hood_lamp', (.26, -.09, .657), (.36, .09, .6648), K.material('hood_glass', (.30, .30, .30), .4))]
    # Lid on the back right coil, holder with tools between the back coils.
    x, y, r, c = BURNERS['back_right']
    glass, band = K.material('lid_glass_dark', (.055, .055, .058), .06), K.material('lid_band', (.70, .69, .67), .2, .95)
    lid = K.revolve('july_lid', [(0, .0190), (.060, .0160), (.120, .0070), (.146, .0010), (.150, .0004), (.1525, .0030),
                                 (.1520, .0075), (.146, .0085), (.120, .0115),
                                 *[(q, .0235-.0030*(q/.06)**2 if q < .06 else .0205-.0090*(q-.06)/.06) for q in np.arange(.108, .008, -.0036)],
                                 (0, .0235)], glass, 80)
    K.paint(lid, band, lambda q, n: np.hypot(q.x, q.y) > .143)
    K.paint(lid, K.material('lid_coil', (.16, .16, .165), .3), lambda q,
            n: n.z > 0 and .030 < np.hypot(q.x+.010, q.y) < .094 and np.hypot(q.x+.010, q.y) % .0145 < .0085)  # the coil seen through the glass
    grip = K.join(K.sweep('july_grip', K.smooth([(-.012, -.050, .0200), (-.012, -.050, .0480), (-.012, -.036, .0620),
            (-.012, .036, .0620), (-.012, .050, .0480),
            (-.012, .050, .0200)], 5), K.circle(.0030, 12), steel, up=(1, 0, 0)), K.sweep('july_grip_b', [(-.012, -.034,
            .0620), (-.012, .034, .0620)], K.oval(0, 0, .0105, .0075, .0075, 2.4, 20), blue, up=(1, 0, 0)))
    parts += [K.move(p, (x+.010, y, c+.0002)) for p in (lid, grip)]
    hx, hy, hz = .435, .048, top+.0002
    can = K.revolve('july_holder', [(0, 0), (.0580, 0), (.0600, .002), (.0600, .160), (.0585, .160), (.0585, .004), (0, .004)], steel, 60)
    K.paint(can, dark, lambda q, n: np.hypot(q.x, q.y) > .0592 and .020 < q.z < .145 and sin(20*np.arctan2(q.y, q.x)) > .55 and sin(420*q.z) > .3)
    parts.append(K.move(can, (hx, hy, hz)))
    birch, mint = K.material('spoon_birch', (.80, .60, .34), .55), K.material('whisk_mint', (.55, .80, .74), .5)
    clear = K.material('ladle_grey', (.60, .60, .61), .25, .3)
    for name, foot, tip, thick, mat, head in (('stick', (.02, .02), (.030, .036, .235), .0075, birch, None),
            ('fork_w', (-.02, .01), (.010, -.036, .215), .0060, birch, (.022, .036)),
            ('spatula', (.02, .01), (-.012, -.022, .175), .0050, white, (.022, .024)),
                                              ('beater', (.01, -.01), (-.022, .030, .165), .0045, mint, (.020, .030)),
                                              ('scoop', (-.01, .03), (.048, -.075, .235), .0035, clear, (.040, .030))):
        a, b = np.array([hx+foot[0], hy+foot[1], hz+.0045]), np.array([hx+tip[0], hy+tip[1], hz+tip[2]])
        rod = K.sweep('july_'+name, [tuple(a+(b-a)*t) for t in np.linspace(0, 1, 5)], K.circle(thick, 12), mat, up=(0, 1, 0))
        if head:
            d = (b-a)/np.linalg.norm(b-a)
            blade = K.extrude(name+'_head', K.oval(0, 0, head[0], head[1], head[1], 2.4, 32), -.003, .003, mat, .0015, 2, axes='yzx')
            rod = K.join(rod, K.move(K.move(K.move(blade, (0, 0, head[1]*.8)), rot=(0, np.degrees(np.arccos(d[2])), 0)),
                                     tuple(b), (0, 0, np.degrees(np.arctan2(d[1], d[0])))))
        parts.append(rod)
    # Left counter: coffee machine (round lid, steel band), blender, toaster oven, water jug.
    cx, cy = .310, .478
    grey, shell = K.material('oven_grey', (.36, .39, .43), .4), K.material('machine_black', (.03, .03, .033), .3)
    parts += [K.move(K.revolve('machine', [(0, 0), (.078, 0), (.081, .004), (.081, .170), (0, .170)], steel, 56), (cx, cy, z)),
              K.move(K.revolve('machine_ring', [(0, .1702), (.085, .1702), (.085, .182), (0, .182)], shell, 56), (cx, cy, z)),
              K.move(K.revolve('machine_band', [(0, .1822), (.086, .1822), (.086, .226), (0, .226)], steel, 56), (cx, cy, z)),
              K.move(K.revolve('machine_lid', [(0, .2262), (.087, .2262), (.087, .246), (.076, .262), (.040, .270), (0, .271)], shell, 56), (cx, cy, z)),
              K.box('machine_latch', (cx-.022, cy-.022, z+.2712), (cx+.022, cy+.022, z+.277), grey, .002, 1),
              K.box('machine_nose', (cx+.0862, cy-.035, z+.180), (cx+.130, cy+.025, z+.224), steel, .004, 2),
              K.box('drip_tray', (.030, .400, z), (.200, .560, z+.030), shell, .010, 3)]
    parts += [K.move(K.revolve('july_blender', [(0, 0), (.062, 0), (.066, .006), (.055, .085), (.045, .100), (.042, .110),
            (.060, .290), (.062, .292), (.062, .322), (0, .322)], K.material('blender_glass', (.30, .32, .32),
            .08), 40), (.585, .490, z))]
    K.paint(parts[-1], shell, lambda q, n: q.z < z+.100 or q.z > z+.291)
    parts += [K.box('july_oven', (.300, .800, z), (.600, 1.120, z+.200), grey, .008, 2),
              K.box('july_oven_window', (.2940, .830, z+.045), (.2998, 1.090, z+.175), shell),
              K.box('july_jug', (.080, .900, z), (.190, 1.120, z+.200), K.material('jug_clear', (.70, .72, .74), .2), .015, 3),
              K.box('july_jug_lid', (.075, .895, z+.2002), (.195, 1.125, z+.235), white, .006, 2)]
    # Right counter: oil bottle, dark bottle and jars at the wall, steel plate, glass bowls, soap.
    clear2, label = K.material('oil_clear', (.62, .66, .66), .12), K.material('oil_label', (.72, .62, .20), .5)
    cap = K.material('oil_cap', (.03, .13, .50), .4)
    oil = K.revolve('oil', [(0, 0), (.046, 0), (.050, .004), (.050, .100), (.045, .112), (.049, .125), (.049, .150),
                            (.036, .182), (.017, .196), (.017, .200), (0, .200)], clear2, 48)
    K.paint(oil, label, lambda q, n: np.hypot(q.x, q.y) > .047 and .025 < q.z < .095)
    parts += [K.move(oil, (.396, -.560, z)), K.move(K.revolve('oil_top', [(0, .2002), (.0205, .2002), (.0205, .224), (0, .225)], cap, 32), (.396, -.560, z))]
    green = K.material('bottle_green', (.05, .07, .05), .1)
    parts += [K.move(K.revolve(f'july_bottle_{i}',
                               [(0, 0), (r0, 0), (r0+.001, .003), (r0+.001, .55*t), (.012, .78*t), (.012, t), (0, t)], m,
                               32), (a, b, z)) for i, (a, b, r0, t, m) in enumerate(((.560, -.435, .032, .240, green),
                               (.610, -.520, .033, .260, dark), (.590, -.640, .030, .180, clear2)))]
    parts += [K.move(K.revolve('july_plate', [(0, 0), (.085, 0), (.120, .010), (.120, .012), (.083, .003),
            (0, .003)], steel, 56), (.150, -.560, z)), *[K.move(K.revolve(f'july_glass_{i}',
            [(0, 0), (.045, 0), (.060, .035), (.057, .035), (.042, .004), (0, .004)], clear2, 40), (a, b,
            z)) for i, (a, b) in enumerate(((.331, -.842), (.190, -.980)))]]
    parts += [K.move(K.revolve('july_soap', [(0, 0), (.036, 0), (.040, .01), (.040, .11), (.024, .155), (.016, .165), (.016, .205), (0, .205)], cap, 32),
                     (-.325, -1.139, z))]
    return parts
