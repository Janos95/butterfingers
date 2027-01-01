"""An open computer lying on its side, a DDR4 memory module and the side cover, for insert_memory_module (HoloAssist, RAM videos). Millimetres here.
Module and socket by the drawing of 288-pin DDR4 (JEDEC MO-309): 133.35 x 31.25 x 1.3 mm, notch 4.2 mm beside the middle. The computer is simplified."""

from models import kit as K

L, H = 66.675, 31.25                                     # half length, height of a module
SEAT, KEY = 3.2, 4.2                                     # height of its lower edge over the board when it sits, place of the notch



def _module(name='module', step=5.):
    """x: thickness, label at +x. y: length. z = 0 the edge with the contacts."""
    green, black = K.material('grinder_pcb', (.07, .34, .17), .4), K.material('grinder_chip', (.05, .05, .055), .5)
    gold, white = K.material('grinder_gold', (.86, .67, .25), .3, .8), K.material('grinder_label', (.90, .90, .88), .6)
    side = lambda s: [(s*L, 12.), (s*(L-2.3), 12.), (s*(L-2.3), 17.), (s*L, 17.)]
    half = [(L-.5, 0), (L, .5), *side(1), (L, H)]
    top = [(L-2*L*k/27, H) for k in range(1, 27)]
    out = [(-L+.5, 0), (KEY-1.25, 0), (KEY-1.25, 4.2), (KEY+1.25, 4.2), (KEY+1.25, 0), *half, *top, (-L, H), *side(-1)[::-1], (-L, .5)]
    ob = K.extrude(name, [(a*.001, b*.001) for a, b in out], -.00065, .00065, green, axes='yzx')
    for s in (1, -1):
        for a, b in ((-L+3.5, KEY-2.), (KEY+2., L-3.5)):
            K.join(ob, K.box('gold', K.mm((min(s*.6, s*.68), a, .5)), K.mm((max(s*.6, s*.68), b, 3.0)), gold))
        for k in range(8):
            y = -58+k*13.2+(10.6 if k > 3 else 0)
            K.join(ob, K.box('chip', K.mm((min(s*.6, s*1.75), y, 9.)), K.mm((max(s*.6, s*1.75), y+9.5, 20.5)), black))
    K.join(ob, K.box('label', K.mm((1.7, -40, 11.)), K.mm((1.82, 36, 19.)), white))
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)              # points where jaws hold it
    for n, v in [((0, 0, 1), z) for z in (22.5, 26., 29.)]+[((0, 1, 0), y) for y in range(-65, 66, 5)]:
        f = [g for g in bm.faces if abs(g.normal.x) > .99 and g.calc_center_median().z > .012 and max(abs(q.co.x) for q in g.verts) < .00066]
        bmesh.ops.bisect_plane(bm, geom=f+list({e for g in f for e in g.edges})+list({q for g in f for q in g.verts}),
                               dist=1e-6, plane_co=[a*v*.001 for a in n], plane_no=n)
    bm.to_mesh(ob.data)
    bm.free()
    ob.name = name
    return ob


@K.model
def green_memory_module():
    return [_module()]


def _latch(name, s, open_):
    """White lever at the end s (+1, -1) of a slot, drawn shut round its pin: its foot reaches under the module, its nose into the notch at the module's side."""
    white = K.material('grinder_latch', (.93, .92, .88), .45)
    out = [(-9.5, -3.), (2., -3.), (2., 14.), (6., 21.), (3.5, 22.), (-3.5, 16.), (-3.5, -1.), (-9.5, -1.)]
    p = [(s*a*.001, b*.001) for a, b in out]
    ob = K.extrude(name, p if s > 0 else p[::-1], -.0016, .0016, white, axes='yzx')
    y = sorted((s*-5.8, s*-3.))
    K.join(ob, K.box('nose', K.mm((-.7, y[0], 11.6)), K.mm((.7, y[1], 14.4)), white))
    ob.name = name
    return ob


PIN = 71., 4.2


@K.model
def four_slot_computer(filled=3, q0=.55):
    """The free slot is the y axis at x = 0, z = 0 the top of the main board. Three slots with modules beside it at x < 0, then the cooler."""
    steel, inside = K.material('grinder_steel', (.74, .75, .76), .35, .6), K.material('grinder_inside', (.42, .43, .44), .5, .3)
    blue = K.material('grinder_board', (.05, .11, .24), .45)
    dark, socket = K.material('grinder_dark', (.06, .06, .065), .5), K.material('grinder_socket', (.70, .70, .66), .5)
    silver = K.material('grinder_silver', (.83, .82, .78), .3, .5)
    copper, yellow = K.material('grinder_copper', (.72, .42, .22), .3, .7), K.material('grinder_yellow', (.85, .70, .10), .5)
    white = K.material('grinder_label', (.90, .90, .88), .6)
    parts = [K.box('floor', K.mm((-232, -180, -11.8)), K.mm((222, 237, -9.8)), steel),
             K.box('wall_w', K.mm((-232, -180, -9.79)), K.mm((-229.5, 237, 158)), steel),
             K.box('wall_e', K.mm((219.5, -180, -9.79)), K.mm((222, 237, 158)), dark),
             K.box('wall_s', K.mm((-229.49, -180, -9.79)), K.mm((219.49, -177.5, 158)), steel),
             K.box('wall_n', K.mm((-229.49, 234.5, -9.79)), K.mm((219.49, 237, 158)), inside),
             K.box('board', K.mm((-222, -168, -1.6)), K.mm((42, 76, 0)), blue),
             K.box('cage', K.mm((62, 80, -9.79)), K.mm((215, 230, 140)), steel),
             K.box('cage_low', K.mm((68, -38, -9.79)), K.mm((215, 78, 118)), dark),
             K.box('cage_gap', K.mm((75, 95, 140.01)), K.mm((200, 215, 142)), dark),
             K.box('supply', K.mm((-214, 118, -9.79)), K.mm((-72, 206, 142)), steel),
             K.box('supply_label', K.mm((-190, 135, 142.01)), K.mm((-110, 190, 142.4)), white),
             K.box('fan', K.mm((-68, -46, 6)), K.mm((-43, 46, 98)), dark), K.box('fan_top', K.mm((-66, -30, 98.01)), K.mm((-45, 30, 98.6)), silver),
             K.extrude('sink', [(a*.001, b*.001) for a, b in ((-128, -26), (-110, -42), (-69, -42), (-69, 42), (-128, 42))], .004, .104, silver),
             K.box('cpu', K.mm((-120, -25, .01)), K.mm((-76, 25, 3.99)), copper)]
    for k, (x, y) in enumerate(((-118, 30), (-80, 30), (-80, -30), (-118, -18))):
        parts.append(K.move(K.revolve(f'screw_{k}', [(0, .10401), (.004, .10401), (.004, .107), (0, .107)], copper, 16), (x*.001, y*.001, 0)))
    for k, y in enumerate((-96, -136)):
        parts += [K.box(f'card_{k}', K.mm((-222, y-.8, 8)), K.mm((-116, y+.8, 104)), dark),
                  K.box(f'card_slot_{k}', K.mm((-190, y-3.7, .01)), K.mm((-70, y+3.7, 7.99)), dark)]
    for k, (x, y) in enumerate(((22, -120), (30, -95), (24, 40), (30, 10), (-150, 70), (-165, 60), (-30, -110), (-45, -125), (10, -140))):
        parts.append(K.move(K.revolve(f'can_{k}', [(0, 0.00001), (.0035, 0.00001), (.0035, .009), (0, .009)], silver if k % 2 else dark, 16),
                            (x*.001, y*.001, 0)))
    for k in range(3):
        path = [(.030+.006*k, .110, .004), (.034+.006*k, .100, .030), (.045+.004*k, .092, .040+.004*k), (.052, .088, .020), (.056, .086, -.002)]
        parts.append(K.sweep(f'wire_{k}', path, K.circle(.0014, 8), yellow))
    for k in range(4):
        x = -9.5*k
        body = [K.box('s', K.mm((x-3.3, -75, 0)), K.mm((x+3.3, 75, SEAT)), socket)]                     # the bottom of the slit
        for s in (1, -1):
            body += [K.box('s', K.mm((x+min(s*.8, s*3.3), -67.3, SEAT-.3)), K.mm((x+max(s*.8, s*3.3), 67.3, 8)), socket),                        # its walls
                     K.extrude('s',
                               [(a*.001, b*.001) for a, b in [(s*66.95, SEAT-.3), (s*75, SEAT-.3), (s*75, 10), (s*67.35, 10), (s*66.95, 9.4)][::s]],
                               (x-3.3)*.001, (x+3.3)*.001, socket, axes='yzx')]  # its ends
            for t in (1, -1):                            # the cheeks that lead the module's ends, their upper edge broken by .5 mm
                q = [(x+t*3.3, 7.7), (x+t*3.3, 21), (x+t*1.3, 21), (x+t*.8, 20.3), (x+t*.8, 7.7)]
                q = [(a*.001, b*.001) for a, b in (q if t > 0 else q[::-1])]
                y = sorted((s*.0610, s*.0672))
                body.append(K.extrude('s', q, y[0], y[1], socket, axes='xzy'))
                y = sorted((s*67.1, s*75))
                body.append(K.box('s', K.mm((x+min(t*1.8, t*3.3), y[0], 9.7)), K.mm((x+max(t*1.8, t*3.3), y[1], 21)), socket))
        body.append(K.box('s', K.mm((x-1., KEY-1., SEAT-.3)), K.mm((x+1., KEY+1., SEAT+3.5)), socket))     # the key
        for i, b in enumerate(body):
            b.name = f'slot_{k}_{i}'
        parts += body
        if k:
            m = K.move(_module(f'other_{k}'), (x*.001, 0, SEAT*.001+.00001))
            parts.append(m)
            for s in (1, -1):
                parts.append(K.move(_latch(f'shut_{k}{"ab"[s > 0]}', s, 0), (x*.001, s*PIN[0]*.001, PIN[1]*.001)))
    joints = {}
    for s, n in ((-1, 'latch_a'), (1, 'latch_b')):
        ob = _latch(n, s, q0)
        ob.location = (0, s*PIN[0]*.001, PIN[1]*.001)
        parts.append(ob)
        joints[n] = dict(joint='hinge', axis=[-float(s), 0., 0.], limits=[0., .62], q0=q0)
    return parts, joints


@K.model
def bench_mat():
    """Black rubber mat in a wooden tray, and the side cover of the computer lying on it, 12 mm high; its edge towards the computer is y = -317.8."""
    mat, wood = K.material('grinder_mat', (.055, .055, .06), .85), K.material('grinder_beam', (.60, .52, .36), .7)
    cover, grip = K.material('grinder_cover', (.10, .10, .105), .4), K.material('grinder_grip', (.02, .02, .02), .3)
    return [K.box('mat', K.mm((-700, -900, -30)), K.mm((700, 520, 0)), mat),
            K.box('beam_n', K.mm((-700, 450, .02)), K.mm((700, 500, 45)), wood),
            K.box('beam_e', K.mm((640, -900, .02)), K.mm((690, 449, 45)), wood),
            K.box('cover', K.mm((-180, -735, .02)), K.mm((250, -317.8, 12)), cover), K.box('handle', K.mm((20, -700, 12.01)), K.mm((110, -670, 14)), grip)]
