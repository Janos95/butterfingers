"""Bathroom furniture. Floor at z = 0."""
from math import cos, radians, tan

from models import kit as K, textures as T
from models.room import ceiling, lamps


def chrome():
    return K.material('chrome', (.80, .81, .82), .10, 1.)


@K.model
def vanity(knob=.018, reach=.036, block=0.):
    """Washbasin cabinet with a bowed front, two doors on the left and two drawers on the right.
    The origin is on the floor under the middle of the drawers' face; -y points out of the cabinet. The upper drawer
    slides out; its T-knob is a crossbar of length `knob` along x, `reach` off the face, 470 mm above the floor.
    block: the crossbar is a square bar this thick on a stout stem, instead of a slim round one."""
    white = K.material('vanity_white', (.93, .93, .91), .30)
    ceramic = K.material('basin_white', (.95, .955, .95), .08)
    grey = K.material('drawer_grey', (.70, .71, .71), .45)
    black = K.material('iron_black', (.045, .045, .05), .38)
    L, R, BACK, bow, xc, hw = -.80, .20, .47, .05, -.30, .50

    def face(x):
        return bow*(((x-xc)/hw)**2-.36)

    def slab(name, x0, x1, z0, z1, a, b, mat, r=0.):
        """A sheet that follows the bowed front, from a to b behind it."""
        n = max(2, round((x1-x0)/.03))
        xs = [x0+(x1-x0)*k/n for k in range(n+1)]
        ob = K.extrude(name, [(x, face(x)+a) for x in xs]+[(x, face(x)+b) for x in xs[::-1]], z0, z1, mat)
        return K.bevel(ob, r, 3) if r else ob

    def panel(name, x0, x1, z0, z1, behind=None):
        """Framed door or drawer front, joined to what is behind it."""
        ob = slab(name, x0, x1, z0, z1, 0, .0195, white)
        if behind:
            K.join(ob, behind)
        m = .052
        K.cut(ob, slab('recess', x0+m, x1-m, z0+m, z1-m, -.02, .007, white))
        K.join(ob, slab('field', x0+m+.020, x1-m-.020, z0+m+.020, z1-m-.020, .0035, .012, white))
        return K.bevel(ob, .0022, 2)
    xs = [L+.01+(R-L-.02)*k/40 for k in range(41)]
    body = K.extrude('carcass', [(x, face(x)+.020) for x in xs]+[(R-.01, BACK), (L+.01, BACK)], .09, .800, white)
    K.cut(body, K.box('bay', (-.180, -.2, .362), (.176, BACK-.02, .612), grey))
    K.bevel(body, .0015, 2)
    parts = [body, K.box('plinth', (L+.05, .09, 0), (R-.04, BACK, .0899), white, .002, 2)]
    parts.append(slab('apron', L+.012, R-.012, .640, .7985, .0, .0195, white, .003))
    for i, (x0, x1) in enumerate(((L+.012, -.496), (-.492, -.192))):
        parts.append(panel(f'door_{i}', x0, x1, .100, .634))
        x = x1-.026 if i == 0 else x0+.026
        y = face(x)
        pull = K.smooth([(x, y+.004, .545), (x, y-.018, .543), (x, y-.029, .528), (x, y-.030, .480), (x, y-.029, .432),
                         (x, y-.018, .417), (x, y+.004, .415)], 4)
        parts.append(K.sweep(f'pull_{i}', pull, K.circle(.0055, 12), black))

    def knob_at(z):
        if block:
            b = block/2
            stem = K.loft('stem', [[(x, y, z+w) for x, w in K.rounded_rect((-r, -r), (r, r), r*.45, 3)] for y, r in ((.004, .0074),
                    (-.0020, .0074), (-.0045, .0052), (-reach+b*.5, .0046))], black)
            return K.join(stem, K.box('crossbar', (-knob/2, -reach-b, z-b), (knob/2, -reach+b, z+b), black, .0016, 2))
        stem = K.move(K.revolve('stem', [(0, -.004), (.0085, -.004), (.0085, .0015), (.0045, .004), (.0042, reach), (0, reach)], black, 24),
                      (0, 0, z), (90, 0, 0))
        h, r = knob/2, .0058
        bar = K.revolve('crossbar', [(0, -h), (r-.0012, -h), (r, -h+.0012), (.0045, 0), (r, h-.0012), (r-.0012, h), (0, h)], black, 24)
        return K.join(stem, K.move(bar, (0, -reach, z), (0, 90, 0)))
    low = panel('drawer_low', -.186, .186, .100, .352)
    parts += [low, knob_at(.226)]
    # Washbasin: one ceramic block that overhangs the cabinet.
    o = .028
    top = K.extrude('basin',
                    [(x, face(x)-o) for x in [L-.01+(R-L+.02)*k/40 for k in range(41)]]+[(R+.01, BACK+.01), (L-.01, BACK+.01)],
                    .8005, .865, ceramic, .007, 4)
    bowl = K.box('bowl', (-.62, .075, .822), (.02, .345, .90), ceramic, .035, 6)
    for v in bowl.data.vertices:                         # sloping sides
        s = (v.co.z-.822)/.078
        v.co.x = xc+(v.co.x-xc)*(.90+.10*s)
    K.cut(top, bowl)
    parts.append(top)
    parts.append(K.move(K.revolve('drain', [(0, 0), (.021, 0), (.022, .0015), (.018, .003), (.006, .0022), (0, .0022)], chrome(), 32), (xc, .20, .8221)))
    tap = [(xc, .400, .8655), (xc, .400, .955), (xc, .400, 1.035), (xc, .385, 1.080), (xc, .345, 1.098), (xc, .305, 1.085), (xc, .288, 1.045)]
    parts += [K.sweep('tap', K.smooth(tap, 6), K.circle(.0105, 16), chrome()),
              K.move(K.revolve('tap_base', [(.0106, 0), (.024, 0), (.024, .075), (.021, .080), (.0106, .080)], chrome(), 32), (xc, .400, .8651)),
              K.box('tap_lever', (xc+.0245, .394, .905), (xc+.075, .406, .915), chrome(), .003, 2)]
    # Upper drawer, closed at y = 0.
    xs = [-.166+.330*k/10 for k in range(11)]
    tray = K.extrude('tray', [(x, face(x)+.010) for x in xs]+[(.164, .420), (-.166, .420)], .378, .545, grey)
    K.cut(tray, K.box('hollow', (-.155, .046, .389), (.153, .409, .60), grey))
    d = panel('drawer', -.186, .186, .358, .618, tray)
    K.join(d, knob_at(.470))
    return parts+[d], {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .33], q0=0.)}


@K.model
def bathtub(length=1.45, width=.72, height=.58):
    """Freestanding oval tub, long side along y. Dark green outside, white inside."""
    green = K.material('tub_green', (.03, .16, .11), .12)
    white = K.material('tub_white', (.94, .95, .95), .10)
    prof = [(0, 0), (.345, 0), (.350, .018), (.372, .020), (.388, .032), (.415, .20), (.455, .42), (.492, .550),
            (.500, .572), (.496, .580), (.484, .580), (.476, .574),
            (.440, .42), (.400, .20), (.350, .115), (.20, .100), (0, .098)]
    t = K.revolve('tub', prof, green, 72)
    K.paint(t, white, lambda c, n: n.z > .02 and (c.x**2+c.y**2)**.5 < .494 and c.z > .05)
    t.data.transform(K.Matrix.Diagonal((width, length, height/.58, 1)))
    return [t]


@K.model
def bathroom(X0=-1.55, X1=2.6, Y0=-2.6, Y1=.62, H=2.75, windows=(-.42, .98)):
    """White room, stone floor, windows with roller blinds in the wall at +y, starting at the given x."""
    wall = K.material('bath_wall', (.88, .885, .88), .8)
    floor = K.box_uv(K.box('floor', (X0-.2, Y0-.2, -.1), (X1+.2, Y1+.2, 0), K.material('marble', rough=.16, image=T.marble(K.TEX/'marble.jpg'))), 1.6)
    back = K.box('wall_back', (X0, Y1, 0), (X1, Y1+.25, H), wall)
    for x in windows:
        K.cut(back, K.box('hole', (x, Y1-.1, .93), (x+1.14, Y1+.17, 2.42), wall))
    K.bevel(back, .006, 3)
    parts = [floor, back, K.box('wall_left', (X0-.2, Y0, 0), (X0, Y1+.25, H), wall), K.box('wall_right', (X1, Y0, 0), (X1+.2, Y1+.25, H), wall),
             K.box('wall_front', (X0, Y0-.2, 0), (X1, Y0, H), wall)]
    blind = K.material('roller_blind', (.76, .83, .76), .85, emit=.30)
    dark = K.material('night_glass', (.05, .08, .09), .05)
    rail = K.material('blind_rail', (.80, .81, .80), .4)
    for i, x in enumerate(windows):
        parts += [K.box(f'blind_{i}', (x+.02, Y1+.060, 1.10), (x+1.12, Y1+.064, 2.40), blind),
                  K.box(f'rail_{i}', (x+.02, Y1+.052, 1.075), (x+1.12, Y1+.072, 1.0995), rail, .004, 3),
                  K.box(f'glass_{i}', (x+.0005, Y1+.140, .931), (x+1.1395, Y1+.150, 2.419), dark)]
    return parts+[ceiling(X0, X1, Y0, Y1+.25, H)]+lamps(((-.55, -.75), (.95, -.55), (.4, -1.9)), H)


@K.model
def toilet(hinge=.436, band=.048, lean=100., lid=.003):
    """One-piece toilet, lid up, seat down. The front points to -y, the seat is `band` wide. The origin is on the floor under the seat's hinge.
    lean: degrees the lid is turned up, with the tank as far back as that needs; lid: how far its edge stands out around the seat."""
    glaze = K.material('sanitary_white', (.94, .95, .95), .07)
    plastic = K.material('seat_white', (.95, .955, .95), .16)
    rim = hinge-.022
    #          z          a     front  back  centre
    shape = [(0, .118, .215, .20, -.21), (.012, .122, .220, .20, -.21), (.15, .126, .210, .20, -.22),
             (.27, .150, .198, .20, -.245), (rim-.05, .166, .214, .21, -.262),
             (rim-.012, .172, .221, .21, -.262), (rim-.003, .171, .220, .21, -.262), (rim, .167, .216, .21, -.262),
             (rim, .144, .194, .172, -.262), (rim-.004, .140, .190, .168, -.262), (rim-.04, .132, .180, .158, -.262), (rim-.12, .100, .138, .125, -.25),
             (rim-.19, .062, .080, .08, -.22), (rim-.21, .055, .070, .07, -.215)]
    bowl = K.loft('bowl', [[(x, y, z) for x, y in K.oval(0, c, a, f, b, 2.75)] for z, a, f, b, c in shape], glaze)
    K.paint(bowl, K.material('water', (.70, .79, .82), .03), lambda c, n: n.z > .9 and c.z < rim-.15)
    b = .228*(tan(radians(lean-90))-tan(radians(10)))+.026*(1/cos(radians(lean-90))-1/cos(radians(10)))    # the tank's place
    tank = K.extrude('tank', K.rounded_rect((-.180, .086+b), (.180, .235+b), .035, 8), 0, .640, glaze, .02, 5)
    K.join(bowl, tank)
    K.join(bowl, K.box('deck', (-.163, -.075, .0), (.163, .11+b, rim-.001), glaze, .012, 4))
    parts = [bowl]
    top = K.extrude('tank_lid', K.rounded_rect((-.186, .080+b), (.186, .241+b), .038, 8), .6405, .668, glaze, .009, 4)
    parts += [top, K.move(K.revolve('flush', [(0, 0), (.024, 0), (.024, .003), (.022, .0045), (0, .0045)], chrome(), 40), (0, .160+b, .6682))]
    for s in (-1, 1):
        parts.append(K.box(f'mount_{s}', (s*.040-.012, -.012, rim-.0008), (s*.040+.012, .012, hinge+.009), plastic, .004, 3))

    def cover(name, grow, z0, z1, mat, r):
        return K.extrude(name, K.oval(0, -.262, .184+grow, .235+grow, .230+grow, 2.9, 72), z0, z1, mat, r, 3)
    # The lid leans on the tank; built closed around the hinge, then turned up.
    grow, lid = lid, cover('lid', lid, .006, .026, plastic, .007)
    K.cut(lid, cover('hollow', grow-.015, -.01, .014, plastic, 0))
    for x, y in ((-.12, -.12), (.12, -.12), (-.10, -.40), (.10, -.40)):
        K.join(lid, K.extrude('bumper', [(x+a, y+b) for a, b in K.rounded_rect((-.012, -.005), (.012, .005), .004, 4)], .008, .015, plastic))
    parts.append(K.move(lid, (0, .010, hinge+.004), (-lean, 0, 0)))
    # Seat in its own frame: hinge axis at the origin, ring just below it.
    seat = cover('seat', 0, -.017, .001, plastic, 0)
    K.cut(seat, K.extrude('hole', K.oval(0, -.262, .184-band, .235-band, .180, 2.9, 72), -.05, .05, plastic))
    K.bevel(seat, .0040, 3)
    for s in (-1, 1):
        arm = K.move(K.revolve('knuckle', [(0, -.022), (.0095, -.022), (.0105, -.021), (.0105, .021), (.0095, .022), (0, .022)], plastic, 32),
                     (s*.078, 0, 0), (0, 90, 0))
        K.join(arm, K.box('arm', (s*.078-.021, -.050, -.0100), (s*.078+.021, .001, .0002), plastic))
        K.join(seat, arm)
    seat.location = (0, 0, hinge)
    return parts+[seat], {'seat': dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., 1.70+radians(lean-100)], q0=0.)}


@K.model
def carton(size=(.50, .62, .60)):
    """Closed cardboard box with print on its sides and tape on top."""
    x, y, z = size
    side = K.material('carton_print', rough=.85, image=T.carton(K.TEX/'carton.jpg'))
    b = K.fit_uv(K.box('carton', (-x/2, -y/2, 0), (x/2, y/2, z), side, .004, 2), (-x/2, 0), (x/2, z), (0, 2))
    uv = b.data.uv_layers['UVMap'].data
    for f in b.data.polygons:
        if abs(f.normal.x) > .7:
            for li in f.loop_indices:
                p = b.data.vertices[b.data.loops[li].vertex_index].co
                uv[li].uv = (p.y/y+.5 if f.normal.x > 0 else .5-p.y/y), p.z/z
    K.paint(b, K.material('carton_plain', (.67, .50, .32), .85), lambda c, n: abs(n.z) > .7)
    return [b, K.box('tape', (-.03, -y/2+.004, z+.0001), (.03, y/2-.004, z+.0006), K.material('tape', (.78, .66, .45), .3))]
