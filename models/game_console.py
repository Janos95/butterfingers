"""Game console on its kickstand, its two controllers and their strap rails, for controllers_to_rails (HoloAssist z183-sep-08-22-switch, CDLA-Permissive-2.0). Millimetres here.

Frame of a controller and of its rail: x across, y along (top +51), z towards the player; the flat side with the runner is x = -17 on the red one (s = 1), +17 on the blue one (s = -1).
Rail section as in grip_pad (red_pad_rail): runner 2.4 x 7.4 in a channel of 3.0 x 8.0, neck 3.8 in a mouth of 4.4.
The button on the back and the tooth are one body that slides on a slant: the button in by 1.7 takes the tooth in by 1.1.
"""
import bmesh

from models import kit as K

SIDE = 103.7                                             # controller's middle from the console's middle
SLANT = (.55, 0., .835)
FOOT = (-35.6, -49.3)                                    # y, z where the kickstand touches the table when the console leans back by 20 degrees


def B(name, lo, hi, mat, r=0.):
    lo, hi = zip(*[(min(a, b), max(a, b)) for a, b in zip(lo, hi)])
    return K.box(name, [a*.001 for a in lo], [a*.001 for a in hi], mat, r*.001)


def grid(ob, axis, xs, ys, height):
    """Points every few mm on the flat faces that jaws hold (normal along `axis`)."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for i, vs in ((0, xs), (1, ys)):
        for v in vs:
            f = [g for g in bm.faces if abs(g.normal[axis]) > .99 and abs(abs(g.calc_center_median()[axis])-height*.001) < 2e-5]
            n = [0, 0, 0]
            n[i] = 1
            bmesh.ops.bisect_plane(bm, geom=f+list({e for g in f for e in g.edges})+list({q for g in f for q in g.verts}),
                                   dist=1e-6, plane_co=[a*v*.001 for a in n], plane_no=n)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def sign(name, plus, at, mat, size=6., axis='z', side=1):
    """Raised plus or minus; at: middle of its foot; axis z: on a front, axis x: on an outer edge, side: which way it stands out."""
    x, y, z = at
    h, t = size/2, size*.16
    if axis == 'z':
        parts = [B(name, (x-h, y-t, z), (x+h, y+t, z+.5), mat)]+([B(name+'v', (x-t, y-h, z), (x+t, y+h, z+.5), mat)] if plus else [])
    else:
        parts = [B(name, (x, y-t, z-h), (x+side*.5, y+t, z+h), mat)]+([B(name+'v', (x, y-h, z-t), (x+side*.5, y+h, z+t), mat)] if plus else [])
    return parts


def channel(s, x0, mat, shut):
    """C rail for a runner that comes in from +y (shut = -1, the console) or from -y (shut = 1, the strap rail). x0: the runner's own controller stands at this x."""
    X = lambda a: x0+s*a
    back = B('back', (X(-26.5), -46, -5), (X(-23), 46, 5), mat)
    K.cut(back, B('pocket', (X(-27), 32, -4), (X(-22), 37, .8), mat))
    if shut > 0:                                         # the back begins with a slope, which takes the tooth in
        c = K.extrude('slope', [(a*.001, b*.001) for a, b in ((X(-24.6), -46.1), (X(-22.9), -46.1), (X(-22.9), -40))][::s], -.006, .006, mat)
        K.cut(back, c)
    parts = [back, B('stop', (X(-23), shut*44.2, -5), (X(-18), shut*46, 5), mat)]
    lo, hi = (-44.2, 46) if shut < 0 else (-46, 44.2)
    for i, k in enumerate((-1, 1)):
        parts += [B(f'edge{i}', (X(-23), lo, k*4), (X(-18), hi, k*5), mat), B(f'lip{i}', (X(-20), lo, k*2.2), (X(-18), hi, k*4), mat)]
    return parts


@K.model
def switch_console():
    """Without controllers. Origin its middle; bottom y = -51, back z = -7. It leans on its kickstand."""
    black, glass = K.material('grinder_sw_black', (.045, .047, .05), .5), K.material('grinder_sw_glass', (.015, .016, .02), .12)
    rail = K.material('grinder_sw_rail', (.30, .31, .32), .4, .5)
    parts = [B('body', (-77.2, -51, -7), (77.2, 51, 6.6), black), B('screen', (-74, -48, 6.61), (74, 48, 7), glass)]
    for s in (1, -1):
        parts += channel(s, s*SIDE, rail, -1)
        parts += [B(f'front_{s}', (s*77.21, -51, 5.01), (s*86, 51, 7), black),
                  B(f'rear_{s}', (s*77.21, -51, -7), (s*86, 51, -5.01), black),
                  B(f'base_{s}', (s*77.21, -51, -5), (s*86, -46.01, 5), black)]
    y, z = FOOT
    parts.append(K.extrude('stand',
                           [(a*.001, b*.001) for a, b in ((-3, -7.01), (-3, -9), (y+1.5, z), (y-.4, z), (-6, -7.01))], .028,
                           .060, black, axes='yzx'))
    return parts


@K.model
def red_switch_pad(s=1):
    """s = 1 the red right one (+), s = -1 the blue left one (-). Joint tooth: the release button on the back with the catch in the runner."""
    shell = K.material('grinder_red', (.96, .06, .10), .45) if s > 0 else K.material('grinder_blue', (.02, .55, .82), .45)
    black, grey = K.material('grinder_sw_key', (.06, .06, .065), .5), K.material('grinder_sw_runner', (.26, .26, .28), .4, .5)
    c = K.rounded_rect((-.017, -.051), (.017, .051), .014)
    flat = [(-.017*s, -.051), (-.017*s, .051)]           # square corners towards the console, round ones outside
    out = [(x, y) for x, y in c if x*s > 0]
    out = sorted(out, key=lambda p: p[1])
    body = K.extrude('pad', ([flat[0]]+out+[flat[1]])[::s], -.007, .007, shell)
    grid(body, 2, range(-15, 16, 5), [*range(-48, 20, 12), *range(22, 49, 4)], 7)
    parts = [body, B('runner', (-22.7*s, -43.8, -3.7), (-20.3*s, 44, 3.7), grey), B('neck', (-20.31*s, -43.8, -1.9), (-17.01*s, 44, 1.9), grey)]
    stick, keys = (-12, 14) if s > 0 else (12, -12)
    parts.append(K.move(K.revolve('stick', [(0, .00701), (.005, .00701), (.005, .011), (.008, .0125), (.008, .0145), (0, .0145)], black, 28),
                        (0, stick*.001, 0)))
    for i, (a, b) in enumerate(((7.5, 0), (-7.5, 0), (0, 7.5), (0, -7.5))):
        parts.append(K.move(K.revolve(f'key{i}', [(0, .00701), (.0029, .00701), (.0029, .0085), (0, .0085)], black, 16), ((a+3*s)*.001, (keys+b)*.001, 0)))
    for i, ob in enumerate(sign('sign', s > 0, (-9*s, 47, 7.01), black, 5.5)):
        ob.name = f'sign{i}'
        parts.append(ob)
    bolt = K.extrude('tooth',
                     [(a*.001*s, b*.001) for a, b in ((-23, 32.5), (-21.7, 32.5), (-21.7, 36.5), (-23.9, 36.5), (-23.9, 35))][::s],
                     -.0036, -.0014, grey)
    K.join(bolt, B('link', (-22.6*s, 33, -1.9), (-7*s, 36, -.6), grey))
    K.join(bolt,
           K.move(K.revolve('knob', [(0, -.0088), (.0024, -.0088), (.003, -.0083), (.003, -.001), (0, -.001)], black, 24), (-.009*s, .0345, 0)))
    bolt.name = 'tooth'
    return parts+[bolt], dict(tooth=dict(joint='slide', axis=[SLANT[0]*s, 0., SLANT[2]], limits=[0., .0022], q0=0.))


@K.model
def strap_rail(s=1):
    """The black strip with the wrist strap, its cord left out. Same frame as its controller when it is on. Shut at the top (y = 44.2), open at the bottom."""
    black, rail = K.material('grinder_strap', (.05, .052, .056), .55), K.material('grinder_sw_rail', (.30, .31, .32), .4, .5)
    white = K.material('grinder_sign', (.92, .92, .92), .5)
    top, low = [B(n, (-30*s, -48, a), (-18*s, 56, b), black) for n, a, b in (('front', 5.01, 7), ('rear', -7, -5.01))]
    for ob in (top, low):
        grid(ob, 2, [-27*s, -23*s], range(-44, 53, 5), 7)
    parts = [top, low, B('spine', (-30*s, -48, -5), (-26.51*s, 56, 5), black), B('head', (-26.5*s, 46.01, -5), (-18*s, 56, 5), black)]+channel(s, 0, rail, 1)
    for i, ob in enumerate(sign('sign', s > 0, (-24*s, 48, 7.01), white, 8)+sign('edge_sign', s > 0, (-30.01*s, 48, 0), white, 9, 'x', -s)):
        ob.name = f'sign{i}'
        parts.append(ob)
    return parts


@K.model
def game_desk():
    """White desk, front edge black."""
    return [B('desk', (-800, -420, -30), (800, 520, 0), K.material('game_desk', (.74, .75, .77), .5)),
            B('edge', (-800, -430, -30), (800, -420.01, 0), K.material('grinder_desk_edge', (.05, .05, .055), .5))]
