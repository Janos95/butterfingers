"""Mug and microwave. Shapes measured from recorded grasps and video."""
from math import cos, pi, sin

from models import kit as K, textures as T

FLOOR = .0546                      # mug support height above the desk
# The ceiling is 47 mm higher than first estimated: the robot's wrist camera stands taller than the recorded
# glove and would otherwise catch on the way out.
CW, CD, CH = .310, .275, .262      # cavity
LIFT = .0085                       # room for the roller ring under a removable plate
SHELL, PANEL, DOOR_T = .016, .100, .028


@K.model
def mug():
    out = [(0, .0022), (.0205, .0022), (.0222, .0006), (.0240, 0), (.0262, .0010), (.0278, .0045), (.0297, .0135),
           (.0311, .026), (.0318, .040), (.03205, .052), (.0321, .064), (.0321, .078), (.0323, .088)]
    rim = [(.0326, .0925), (.0322, .0946), (.0311, .0953), (.0300, .0946), (.0294, .0925)]
    inner = [(.0290, .088), (.0288, .078), (.0288, .060), (.0285, .040), (.0276, .024), (.0255, .0125), (.0205, .0068),
             (.012, .0056), (0, .0055)]
    section = K.smooth(out, 2)[:-1] + K.smooth(out[-1:]+rim+inner[:1], 2)[:-1] + K.smooth(inner, 2)
    s, L = [0.], [tuple(p) for p in section]
    for a, b in zip(L, L[1:]):
        s.append(s[-1]+((a[0]-b[0])**2+(a[1]-b[1])**2)**.5)
    at = lambda z, side: min((abs(p[1]-z), t/s[-1]) for p, t in zip(L, s) if (p[0] > .0305) == side or z < .002)[1]
    glaze = K.material('mug_glaze', rough=.12, image=T.mug(K.TEX/'mug.png', at(.001, True), at(.088, True),
                                                           (at(.0915, True), at(.0915, False))))
    plain = K.material('mug_plain', (.965, .957, .925), .12)
    body = K.revolve('mug', L, glaze, 48)
    # Flat strap: straight out near the top, rounded corner, slanting back down.
    path = [(0, -y, z) for y, z in K.smooth([(.0306, .0765), (.040, .0775), (.0505, .0762), (.0575, .0705), (.0572, .0610),
                                             (.0515, .0480), (.0435, .0345), (.0298, .0225)], 5)]
    strap = K.sweep('strap', path, K.rounded_rect((-.0062, -.0026), (.0062, .0026), .0022, 3), plain)
    return [K.join(body, strap)]


@K.model
def turntable(bead=0., thick=.0030):
    """Glass microwave plate, 262 mm wide, `thick` in the middle, with a rim thicker by `bead`. z = 0 is 2.4 mm below its lowest point."""
    k = thick-.0030
    glass = K.material('frosted_glass', (.74, .80, .80), .07)
    section = [(0, .0025), (.011, .0025), (.013, .0030), (.112, .0030), (.117, .0024), (.1255, .0040), (.1295, .0062),
               (.1310, .0078+bead), (.1300, .0086+bead),
               (.1280, .0084+bead), (.1235, .0064+max(bead*.6, k)), (.1165, .0055+k), (.060, .0055+k), (.0585, .0062+k),
               (.0570, .0055+k), (.017, .0055+k), (.0155, .0064+k), (.013, .0064+k), (.0115, .0055+k), (0, .0055+k)]
    return [K.revolve('turntable', section, glass, 96)]


@K.model
def microwave(floor=FLOOR, turntable_in=True, ceiling=CH):
    """x right, y into the cavity, z up from the desk, origin at the middle of the opening.
    turntable_in=False leaves the glass out and shows the roller ring; the 'turntable' model then stands on it at z = floor - .0085.
    ceiling: height of the cavity above the glass; the real one has .215."""
    white = K.material('white_enamel', (.93, .94, .945), .22)
    inside = K.material('cavity_enamel', (.85, .87, .87), .28)
    black = K.material('black_gloss', (.03, .03, .035), .12)
    x0, x1 = -CW/2, CW/2
    high = floor+ceiling-CH                               # moves along with the ceiling
    bed = floor-.0085-(0 if turntable_in else LIFT)             # cavity floor
    L, R, B, top = x0-SHELL, x1+SHELL+PANEL, CD+SHELL, floor+ceiling+SHELL
    # L-shaped plan: the control panel stands proud of the door frame by the door thickness.
    plan = [(L, 0), (x1+SHELL, 0), (x1+SHELL, -DOOR_T-.004), (R, -DOOR_T-.004), (R, B), (L, B)]
    body = K.extrude('microwave_body', plan, .012, top, white, .006, 4)
    crown = K.extrude('crown', K.rounded_rect((L+.035, .030), (R-.040, B-.030), .045, 10), top-.004, top+.0022, white, .002, 3)
    K.join(body, crown)
    cavity = K.box('cavity', (x0, .010, bed), (x1, CD, floor+ceiling), inside, .018, 5)
    throat = K.box('throat', (x0+.004, -.02, bed+.004), (x1-.004, .06, floor+ceiling-.004), inside)
    K.cut(body, cavity)
    K.cut(body, throat)
    K.bevel(body, .0025, 3)
    # Pressed oval bead in the cavity ceiling.
    parts = [body]
    ring = K.revolve('ceiling_bead', [(.100+.005*cos(a), .0035*sin(a)) for a in [2*pi*k/12 for k in range(12)]], inside, 64)
    ring.data.transform(K.Matrix.Diagonal((1.15, .98, 1, 1)))
    parts.append(K.move(ring, (0, CD/2, floor+ceiling)))
    # Perforated steel windows, let into the walls.
    perf = K.material('perforated', rough=.35, image=T.holes(K.TEX/'holes.png'))

    def perforated(name, lo, hi, axes, pitch=.0052):
        p = K.box(name, lo, hi, perf, .0004, 2)
        n = 16*pitch
        return K.fit_uv(p, [0, 0], [n, n], axes)
    parts += [
        perforated('vent_right', (x1-.0008, .085, floor+.045), (x1+.004, .205, high+.205), (1, 2)),
        perforated('vent_left_a', (x0-.004, .030, high+.197), (x0+.0008, .075, high+.227), (1, 2), .0042),
        perforated('vent_left_b', (x0-.004, .200, high+.212), (x0+.0008, .240, high+.227), (1, 2), .0042),
        perforated('vent_side', (R-.004, .120, .150), (R+.0008, .240, .245), (1, 2), .0062),
        K.box('mica', (x1-.0006, .030, floor+.055), (x1+.004, .078, floor+.150), K.material('mica', (.58, .57, .53), .55), .0005, 2),
        K.box('latch_top', (x1+.0045, -.0006, high+.205), (x1+.0115, .004, high+.227), black, .0005, 2),
        K.box('latch_low', (x1+.0045, -.0006, floor+.030), (x1+.0115, .004, floor+.052), black, .0005, 2),
    ]
    # Control panel.
    fy, px = -DOOR_T-.004, x1+SHELL+PANEL/2
    knob = [(0, -.004), (.0225, -.004), (.0235, -.001), (.0235, .001), (.0215, .0025), (.0195, .014), (.0185, .0165), (.0165, .0175), (0, .0175)]
    for name, z in (('knob_power', floor+.185), ('knob_timer', floor+.090)):
        k = K.revolve(name, knob, white, 48)
        rib = K.box('rib', (-.0035, -.0185, .010), (.0035, .0185, .0232), white, .0014, 3)
        K.join(k, rib)
        parts.append(K.move(k, (px, fy, z), (90, 0, 0)))
        dial = K.material('dial_scale', rough=.3, image=T.label(K.TEX/'scale.png', 'scale'))
        plate = K.box(name+'_scale', (px-.034, fy-.0003, z-.034), (px+.034, fy+.003, z+.034), dial)
        parts.append(K.fit_uv(plate, (px-.034, z-.034), (px+.034, z+.034), (0, 2)))
    parts.append(K.box('door_button', (px-.034, fy-.0035, floor+.004), (px+.034, fy+.004, floor+.026), white, .0018, 3))
    warn = K.material('warning_label', rough=.4, image=T.label(K.TEX/'warn.png', 'warn'))
    w = K.box('warning', (x1+.0035, -.0003, floor+.085), (x1+.0135, .003, floor+.103), warn)
    parts.append(K.fit_uv(w, (x1+.0035, floor+.085), (x1+.0135, floor+.103), (0, 2)))
    for i, (x, y) in enumerate(((L+.04, .04), (R-.04, .04), (L+.04, B-.04), (R-.04, B-.04))):
        parts.append(K.move(K.revolve(f'foot_{i}', [(0, 0), (.011, 0), (.0125, .002), (.0135, .016), (0, .016)],
                                      K.material('rubber', (.07, .07, .075), .8), 28), (x, y, 0)))
    if turntable_in:                                            # the glass on its coupler
        z = floor-.0085
        parts.append(K.move(turntable()[0], (0, CD/2, z)))
        parts.append(K.move(K.revolve('coupler', [(0, -.002), (.010, -.002), (.010, .003), (0, .003)], K.material('coupler', (.62, .65, .64), .4), 24),
                            (0, CD/2, z)))
    else:
        z, dark = floor-.0085-LIFT, K.material('roller_ring', (.60, .63, .64), .45)
        hoop = K.revolve('roller_ring', [(.088+.0030*cos(a), .0062+.0022*sin(a)) for a in [2*pi*k/10 for k in range(10)]], dark, 72)
        parts += [K.move(hoop, (0, CD/2, z)),
                  K.move(K.revolve('coupler', [(0, -.002), (.012, -.002), (.012, .004), (.009, .0085), (0, .0085)], dark, 24), (0, CD/2, z))]
        for k in range(3):
            a = 2*pi*k/3+.5
            wheel = K.revolve(f'roller_{k}', [(0, .0912), (.0040, .0912), (.0057, .0920), (.0057, .0970), (.0046, .0980), (0, .0980)], dark, 24)
            parts.append(K.move(K.move(wheel, rot=(0, 90, 0)), (0, CD/2, z+.0058), (0, 0, a*180/pi)))

    # Door in its own frame: hinge axis at the origin, closed along +x, outside face at -y.
    w, zl, zh = x1-x0+2*SHELL-.002, .0165, top-.004
    door = K.box('door', (0, -DOOR_T, zl), (w, 0, zh), white, .005, 4)

    def panel(name, m, y0, y1, r, mat):
        return K.extrude(name, K.rounded_rect((m, zl+m), (w-m, zh-m), r, 8), y0, y1, mat, axes='xzy')
    K.cut(door, panel('recess', .020, -.0035, .01, .020, white))
    pad = panel('pad', .034, -.006, -.0005, .018, white)
    K.bevel(pad, .0022, 3)
    K.join(door, pad)
    K.cut(door, panel('window_in', .052, -.0050, .01, .012, white))
    K.cut(door, panel('window_out', .045, -.05, -DOOR_T+.0022, .012, white))
    K.bevel(door, .0014, 2)
    screen = K.material('door_screen', rough=.12, image=T.holes(K.TEX/'screen.png', (.80, .815, .82), 16, .22))
    K.paint(door, screen, lambda c, n: abs(n.y) > .99 and .053 < c.x < w-.053 and zl+.053 < c.z < zh-.053 and
            (abs(c.y+.0050) < .0004 or abs(c.y+DOOR_T-.0022) < .0004))
    K.fit_uv(door, [0, 0], [.036, .036], (0, 2))
    hooks = K.material('hook', (.80, .81, .81), .4)
    hook = [K.box(f'hook_{i}', (w-.012, -.002, h), (w-.006, .011, h+.012), hooks, .0015, 2) for i, h in enumerate((floor+.035, high+.210))]
    for h in hook:
        K.join(door, h)
    hinge = dict(joint='hinge', origin=[L+.001, -.004, 0.], axis=[0., 0., 1.], limits=[-2.1, 0.], q0=-1.9199)
    # glTF nodes carry the joint placement. Vertices stay in the door frame.
    door.location = hinge['origin']
    return parts+[door], {'door': hinge}
