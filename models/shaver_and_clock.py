"""Shaver and clock. Sizes from the film named; no picture of a film is in here."""
from math import radians

import numpy as np

from models import kit as K


@K.model
def shaver_desk(size=(1.6, .8), ground=-.74):
    """Plain white desk, z = 0 its top, origin the middle of the edge at the arm."""
    white, leg = K.material('shaver_white', (.84, .84, .85), .40), K.material('shaver_leg', (.60, .61, .62), .4, .5)
    w, d = size
    parts = [K.box('top', (0, -w/2, -.030), (d, w/2, 0), white, .002, 1)]
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, ground), (x+.025, y+.025, -.0302), leg, .003,
                    1) for i, (x, y) in enumerate(((.06, -w/2+.06), (d-.06, -w/2+.06), (.06, w/2-.06), (d-.06, w/2-.06)))]
    return K.cut_up(parts)


# --- the shaver's head: youtube UHlWwQfVoNU, 58 to 101 s (CC BY). The black frame is 57 mm wide when a shaving head's rim is 23.7 mm (Philips SH30); heads 24.2 mm from middle to middle. Read from pictures of 1440 lines.
SHAVER = dict(ring=.0140, out=.0165, seat=.0130, rim=.0162, hole=.01090, dome=.0107, flange=.01185, rib=.0009, notch=.0012,
              under=.0163, stem=.00125, lobe=.0033)


def _hull(r, n=16):
    """Outline round three circles of radius r on the three places of the heads (90, 210, 330 degrees)."""
    return [(SHAVER['ring']*np.cos(np.radians(m))+r*np.cos(np.radians(m+a)),
             SHAVER['ring']*np.sin(np.radians(m))+r*np.sin(np.radians(m+a))) for m in (90, 210,
             330) for a in np.linspace(-60, 60, n)]


def _lobed(core, r, half, turn=0.):
    """Three lobes of radius r and half angle `half` (degrees) at 90, 210, 330 on a round core."""
    out = []
    for m in (90, 210, 330):
        out += [(q*np.cos(np.radians(m+turn+a)), q*np.sin(np.radians(m+turn+a))) for q, a in [(core, -half-.1)]+[(r,
                b) for b in np.linspace(-half, half, 3)]+[(core, half+.1)]+[(core, b) for b in np.linspace(half+20,
                100-half, 2)]]
    return out


@K.model
def shaver_head_frame():
    """The triangular frame of a shaver, face down on a grey rubber ring that holds it: z = 0 the table, origin below the middle. Three holes with a seat, two small ribs at each, and in the middle a post with a head of three lobes, that point between the heads (a head goes down past them).
    Hole .2 mm wider than a head's body at each of three flats (so .2 to .4 of room by direction); ribs .3 narrower than its notches on either side."""
    S, black, grey = SHAVER, K.material('shaver_black', (.055, .055, .06), .45), K.material('shaver_rubber', (.42, .43, .45), .8)
    f = K.extrude('frame', _hull(S['out']), .0100, S['rim'], black)
    K.cut(f, K.extrude('in', _hull(S['out']-.0015), S['seat'], S['rim']+.001, black))
    for m in (90, 210, 330):
        x, y = S['ring']*np.cos(np.radians(m)), S['ring']*np.sin(np.radians(m))
        h, z = S['hole'], S['seat']
        o = [(r, np.radians(m+g+t)) for g in (0, 120, 240) for r, t in [(h/np.cos(np.radians(6)), -6),
              (h/np.cos(np.radians(6)), 6)]+[(.0114, q) for q in np.linspace(7, 113, 12)]]  # three flat guides for the head, between them the hole is wider
        K.cut(f, K.move(K.extrude('hole', [(r*np.cos(t), r*np.sin(t)) for r, t in o], .009, z+.0001, black), (x, y, 0)))
    parts = [f]
    for m in (90, 210, 330):
        x, y = S['ring']*np.cos(np.radians(m)), S['ring']*np.sin(np.radians(m))
        for s in (-1, 1):
            parts.append(K.move(K.box(f'rib_{m}_{s}', (.0114, -S['rib'], S['seat']-.0004), (.0128, S['rib'], S['seat']+.0016), black),
                                (x, y, 0), (0, 0, m+90*s)))
    parts.append(K.revolve('post', [(0, S['seat']-.0004), (S['stem'], S['seat']-.0004), (S['stem'], S['under']+.0002), (0, S['under']+.0002)], black, 12))
    parts.append(K.extrude('lobes', _lobed(.0014, S['lobe'], 18, 60), S['under'], S['under']+.0009, black))
    r = K.extrude('rest', _hull(S['out']+.0015), 0, .0098, grey)
    K.cut(r, K.extrude('in', _hull(S['out']-.0040), -.001, .011, grey))
    return K.cut_up(parts+[r])


@K.model
def shaving_head():
    """A round shaving head, back up as it lies on the table: the steel cap with its rim, in it the cutter with its hub (one piece here). z = 0 the shaving face, origin in its middle. Two notches in the rim, at +x and -x."""
    S, steel, dark, bright = SHAVER, K.material('shaver_steel', (.70, .68, .64), .25, .85), K.material('shaver_cutter',
            (.10, .10, .11), .45), K.material('shaver_blade', (.74, .72, .68), .3, .7)
    d, w = S['dome'], S['flange']
    b = K.revolve('head', [(0, 0), (d-.0010, 0), (d, .0010), (d, .0040), (w, .0040), (w, .0050), (.0098, .0050),
                           (.0080, .0050), (.0065, .0050), (.0065, .0062), (.0062, .0065), (.0030, .0065), (.0030, .0055),
                           (0, .0055)], steel, 48)
    for s in (-1, 1):
        K.cut(b, K.box('n', (s*.0118-.0009, -S['notch'], .0030), (s*.0118+.0009, S['notch'], .0060), steel))
    r = lambda c: (c.x*c.x+c.y*c.y)**.5
    K.paint(b, dark, lambda c, n: c.z > .0049 and r(c) < .0098)
    K.paint(b, bright, lambda c, n: abs(n.z) > .9 and .0049 < c.z < .0051 and .0066 < r(c) < .0097 and np.degrees(np.arctan2(c.y, c.x)) % 60 < 28)
    return [b]


@K.model
def shaver_holder():
    """The black holder that keeps the three heads in: three rings joined in the middle, and on it the round grip that turns and locks under the lobes of the frame's post. z = 0 the under side, origin in the middle."""
    S, black, grip = SHAVER, K.material('shaver_black', (.055, .055, .06), .45), K.material('shaver_grip', (.085, .085, .095), .40)
    p = K.extrude('plate', K.circle(.0070, 48), 0, .0010, black)
    for m in (90, 210, 330):
        x, y = S['ring']*np.cos(np.radians(m)), S['ring']*np.sin(np.radians(m))
        a = K.revolve('ring', [(.0087, 0), (.0102, 0), (.0102, .0010), (.0087, .0010)], black, 56)
        K.cut(a, K.extrude('gap', [(0, 0), (.02*np.cos(.75), -.02*np.sin(.75)), (.02*np.cos(.75), .02*np.sin(.75))], -.001, .002, black))
        K.join(p, K.move(a, (x, y, 0), (0, 0, m)))
    K.cut(p, K.extrude('hole', K.circle(.0042, 24), -.001, .002, black))
    o = [(r*np.cos(np.radians(m+t)), r*np.sin(np.radians(m+t))) for m in range(30, 390, 60) for r, t in ((.0060, -20),
          (.0066, -15), (.0066, 15), (.0060, 20))]  # six lobes with flat faces
    k = K.extrude('grip', o, .0011, .0066, grip)
    K.cut(k, K.extrude('in', K.circle(.0045, 24), .0020, .0070, grip))
    K.cut(k, K.extrude('slot', _lobed(.0017, S['lobe']+.0003, 23, 60), .0005, .0025, grip))
    return [p, k], dict(grip=dict(joint='hinge', axis=[0., 0., 1.], limits=[0., radians(65.)], q0=0.))


# --- clock hands: youtube Sl5q-Pz-1Tk, 94 to 136 s (CC BY). Read from pictures of 1080 lines, the dial taken for 300 mm (.315 mm a picture point): nut 9.6, hub of the hour hand 8.7, hour hand 88 + 21, minute hand 126 + 23, second hand 84 + 36 mm.
# Tubes of a common quartz clockwork: 5.0 (hours), 3.1 (minutes), pin just under 1 mm (seconds).
CLOCK = dict(top=.0200, nut=.0030, tubes=((.00250, .0032), (.00155, .0032), (.00048, .0028)), hub=.0030, blade=.0005, r=.150)


@K.model
def clock_dial():
    """The finished resin clock on its back: z = 0 the table, origin below its middle, XII at +y. In the middle the nut and the three shafts of the clockwork, one in the other: two tubes with a small bevel and a pin."""
    C = CLOCK
    navy, gold, brass = K.material('clock_resin', (.030, .035, .16), .12), K.material('clock_gold',
            (.83, .64, .28), .25, .9), K.material('clock_brass', (.72, .66, .50), .35, .8)
    z = C['top']
    e = z+.0010
    parts = [K.revolve('dial', [(0, 0), (C['r']-.004, 0), (C['r'], .004), (C['r'], z-.003), (C['r']-.003, z), (0, z)], navy, 96)]
    ring = lambda n, a, b: K.revolve(n, [(a, z-.0004), (b, z-.0004), (b, e), (a, e)], gold, 96)
    parts += [ring('ring_in', .0880, .0930), ring('ring_out', .1120, .1180)]
    strokes = {1: 'I', 2: 'II', 3: 'III', 4: 'IV', 5: 'V', 6: 'VI', 7: 'VII', 8: 'VIII', 9: 'IX', 10: 'X', 11: 'XI', 12: 'XII'}
    for h, text in strokes.items():
        width = [dict(I=.0045, V=.0105, X=.0105)[c] for c in text]
        x = -sum(width)/2
        for i, (c, w) in enumerate(zip(text, width)):
            m = x+w/2
            x += w
            for j, (foot, head) in enumerate(dict(I=[(0, 0)], V=[(0, -.0036), (0, .0036)], X=[(-.0036, .0036), (.0036, -.0036)])[c]):
                b = K.extrude(f'n{h}_{i}_{j}',
                              [(m+foot-.0009, .0926), (m+foot+.0009, .0926), (m+head+.0009, .1124), (m+head-.0009, .1124)],
                              z-.0004, z+.0008+.00004*j, gold)
                parts.append(K.move(b, (0, 0, 0), (0, 0, -30*h)))
    a = z+C['nut']
    (r1, h1), (r2, h2), (r3, h3) = C['tubes']
    b = .0003
    parts.append(K.revolve('nut', [(0, z-.0004), (.0048, z-.0004), (.0048, a-.0003), (.0045, a), (0, a)], brass, 32))
    parts.append(K.revolve('shafts', [(0, a-.0002), (r1, a-.0002), (r1, a+h1-b), (r1-b, a+h1), (r2, a+h1), (r2, a+h1+h2-b),
            (r2-b, a+h1+h2), (r3, a+h1+h2), (r3, a+h1+h2+h3-.0002), (r3-.0002, a+h1+h2+h3), (0, a+h1+h2+h3)], brass, 72))
    return K.cut_up(parts)


def _hand(name, r, outer, height, blade, z, slot=None, pads=(0, 120, 240), deep=None, press=.0001, wide=.0010):
    """A clock hand, its tip at +x, z = 0 the under side of its hub, origin in the hole. In the wall of the hole sit small pads on springs: they hold the shaft as the narrow hole of the real hand does. deep: the hole ends there (else it goes through)."""
    gold = K.material('clock_gold', (.83, .64, .28), .25, .9)
    play = .00006
    b = .0003
    t = 1/np.cos(np.radians(15))
    ngon = lambda q: [(q*t*np.cos(np.radians(15+30*i)), q*t*np.sin(np.radians(15+30*i))) for i in range(12)]
    h = K.extrude('hand', blade, z, z+CLOCK['blade'], gold)
    if slot: K.cut(h, K.extrude('slot', slot, z-.001, z+.002, gold))
    K.join(h, K.extrude('hub', ngon(outer), 0, height, gold))
    top = deep or height+.001
    q = r+play
    K.cut(h, K.revolve('hole', [(0, -.001), (q+b+.001, -.001), (q, b), (q, top), (0, top)], gold, 24))
    out, joints = [h], {}
    lo, hi = .0004, (deep or height)-.0004
    far = q+.0009
    for i, a in enumerate(pads):
        K.cut(h, K.move(K.box('pocket', (0, -wide-.0001, lo), (far+.0003, wide+.0001, hi), gold), (0, 0, 0), (0, 0, a)))
        p = r-press
        pad = K.extrude(f'pad_{i}',
                                     [(p+.0005, lo+.0001), (far, lo+.0001), (far, hi-.0001), (p, hi-.0001), (p, lo+.0011)],
                                     -wide, wide, gold, axes='xzy')
        out.append(K.move(pad, (0, 0, 0), (0, 0, a)))
        joints[f'pad_{i}'] = dict(joint='slide', axis=[float(np.cos(np.radians(a))), float(np.sin(np.radians(a))), 0.], limits=[0., .00025], q0=0.)
    return out, joints


def _blade(tip, tail, neck, wide, end):
    """Outline of the hour and the minute hand: broad tail with a cut end, neck at the hub, a long blade that widens, then a narrow tip."""
    w = tip*.62
    return [(-tail, -end*.42), (-tail+.004, -end/2), (-.002, -neck/2), (.002, -neck/2), (w, -wide/2), (w+.006, -.0019),
            (tip, -.0013), (tip, .0013), (w+.006, .0019), (w, wide/2), (.002, neck/2), (-.002, neck/2), (-tail+.004, end/2),
            (-tail, end*.42)]


@K.model
def clock_hour_hand():
    """The hour hand, 88 mm to its tip."""
    r = CLOCK['tubes'][0][0]
    return _hand('hour', r, .00435, CLOCK['hub'], _blade(.088, .021, .0045, .0085, .0085), CLOCK['hub']-CLOCK['blade'], [(.028, -.0010), (.0545, -.0027), (.0575, 0), (.0545, .0027), (.028, .0010)])


@K.model
def clock_minute_hand():
    """The minute hand, 126 mm to its tip."""
    r = CLOCK['tubes'][1][0]
    return _hand('minute', r, .0039, CLOCK['hub'], _blade(.126, .023, .0045, .0085, .0080), CLOCK['hub']-CLOCK['blade'], [(.036, -.0010), (.078, -.0027), (.081, 0), (.078, .0027), (.036, .0010)], wide=.0008)


@K.model
def clock_second_hand():
    """The second hand, 84 mm to its tip: a thin needle through a small round cap; the hole for the pin is under the cap, 3 mm deep."""
    r = CLOCK['tubes'][2][0]
    return _hand('second', r, .0025, .0044, [(-.036, -.0018), (-.002, -.0015), (.002, -.0012), (.084, -.0004), (.084, .0004), (.002, .0012), (-.002, .0015), (-.036, .0018)], .0024, pads=(0,), deep=.0031, wide=.0004)


# --- throttle of a dirt bike: archive.org youtube-Bm8P_ZxscXU, 266 to 346 s (CC BY 3.0). Bar 22.2 mm (standard), .24 mm a picture point: cam 7.7 thick, 51 across, elbow tube 17, its housing 26 along the bar, cable end 5 x 6 sticking out some 14 to 20 mm.
THROTTLE = dict(bar=.0111, cam=.0275, pitch=.0245, thick=.00385, slit=.0011, notch=.0029, out=.0140, back=-.0360)


@K.model
def throttle_bar():
    """TEST STAND: a piece of handlebar on two posts, along y, origin in its axis at the cam. Table 140 mm below."""
    m, w = K.material('crank_alu', (.70, .71, .72), .35, .8), K.material('crank_stand', (.35, .05, .05), .5)
    b = K.move(K.revolve('bar', [(0, -.140), (THROTTLE['bar'], -.140), (THROTTLE['bar'], .180), (0, .180)], m, 48), (0, 0, 0), (90, 0, 0))
    return [b]+[K.box(f'post_{i}', (-.010, y-.010, -.1399), (.010, y+.010, -.0112), w, .001, 1) for i, y in enumerate((-.165, .125))]


@K.model
def throttle_cam():
    """The white cam of the grip tube with its grip, turning on the bar about y. Two cheeks with a slit for the cable between them; on top a notch through both, open upwards, for the end piece of the cable."""
    T = THROTTLE; white, rubber = K.material('crank_white', (.85, .85, .80), .5), K.material('crank_rubber', (.05, .05, .055), .8)
    r, p, n = T['cam'], T['pitch'], T['notch']; i = .0114
    def ring(name, a, y0, y1, mat, q=64):
        return K.move(K.revolve(name, [(i, y0), (a, y0), (a, y1), (i, y1)], mat, q), (0, 0, 0), (-90, 0, 0))
    parts = [ring('core', p-.0009, -T['slit']+.0001, T['slit']-.0001, white)]
    for k, s in enumerate((-1, 1)):
        y0, y1 = sorted((s*T['slit'], s*T['thick']))
        parts.append(ring(f'cheek_{k}', r, y0, y1, white))
        K.cut(parts[-1], K.box('notch', (-n, -.01, p-.0027), (n, .01, r+.005), white))
    parts += [ring('neck', .0135, T['thick']+.0001, .0119, white), ring('flange', .0350, .0120, .0150, rubber), ring('grip', .0165, .0151, .1300, rubber, 48)]
    g = K.group('tube', parts)
    return [g], dict(tube=dict(joint='hinge', axis=[0., 1., 0.], limits=[-.3, 1.3], q0=0.))


@K.model
def throttle_end():
    """The end piece of the cable: a small cylinder across it, along y, 5 x 6.6 mm."""
    return [K.move(K.revolve('end', [(0, -.0033), (.0025, -.0033), (.0025, .0033), (0, .0033)], K.material('crank_zinc', (.72, .72, .70), .35, .8), 32), (0, 0, 0), (90, 0, 0))]


@K.model
def throttle_elbow():
    """The half of the housing with the elbow. Origin on the line of the cable at the mouth, which looks to +x; the cam goes into the slot from below. The cable comes out of a small ferrule on a spring inside (the pull of the carburettor)."""
    T = THROTTLE; black, steel = K.material('crank_black', (.05, .05, .055), .45), K.material('crank_steel', (.6, .6, .6), .3, .9)
    b = K.box('elbow', (-.0460, -.0130, -.0260), (0, .0130, .0080), black, .0015, 2)
    K.cut(b, K.box('slot', (-.0230, -.0050, -.0300), (.001, .0050, .0040), black))
    K.cut(b, K.box('channel', (-.0440, -.0028, -.0028), (-.0220, .0028, .0028), black))
    t = K.move(K.revolve('tube', [(0, .0128), (.0085, .0128), (.0085, .0550), (0, .0550)], black, 32), (-.0370, 0, -.0090), (90, 0, 0))
    f = K.box('ferrule', (-.0060, -.0022, -.0022), (0, .0022, .0022), steel)
    return [b, t, K.move(f, (T['back'], 0, 0))], dict(ferrule=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .013], q0=0.))


# --- the frame of a small trolley: HoloAssist z099-july-13-22-rashult_assemble (Microsoft, CDLA-Permissive-2.0), 24 to 260 s. By eye from pictures of 896 lines, with the ring taken for 38 x 28 cm: tubes 22 mm, 54 mm from middle to middle, a piece 32 cm.
TROLLEY = dict(tube=.0110, plug=.0095, bore=.0098, half=.027, long=.320, deep=.036, peg=.033, shoulder=.050, lug=.0075, side=.140, end=.190)


def _peg(z):
    """Profile of a swaged end: from the full tube at z over a sharp shoulder to a plug with a slim nose."""
    T = TROLLEY
    return [(T['tube'], z), (T['plug'], z), (T['plug'], z+T['peg']-.008), (.0068, z+T['peg']-.0005), (0, z+T['peg']-.0005)]


@K.model
def trolley_base_half():
    """One half of the trolley's base, lying: a long tube along y at x = side, round both corners to the middle of the short sides, there bent up into a swaged peg (x = half). Origin on the table, in the middle of the whole base. Its two tubes meet in the middle of the long side."""
    T = TROLLEY
    black, seam = K.material('trolley_base_black', (.045, .045, .05), .38), K.material('trolley_base_seam', (.30, .30, .31), .5)
    r, a, b, h, R, Q = T['tube'], T['side']-T['tube'], T['end'], T['half'], .045, .030
    side = [(a, 0, r)]+[(a-R+R*np.cos(t), b-R+R*np.sin(t), r) for t in np.linspace(0, np.pi/2, 8)]
    side += [(h+Q-Q*np.sin(t), b, r+Q-Q*np.cos(t)) for t in np.linspace(0, np.pi/2, 8)]+[(h, b, T['shoulder'])]
    path = [(x, -y, z) for x, y, z in side[:0:-1]]+[side[0]]+side[1:]
    tube = K.sweep('tube', path, K.circle(r, 24), black, up=(.5, .6, .62))
    parts = [tube]
    for i, s in enumerate((-1, 1)):
        z = T['shoulder']
        parts.append(K.move(K.revolve(f'peg_{i}', [(0, z-.012), (r-.0004, z-.012), (r-.0004, z-.0001)]+[(T['plug'], z-.0001)]+_peg(z)[2:], black, 24),
                            (h, s*b, 0)))
    ring = K.move(K.revolve('seam', [(r-.001, -.0006), (r+.0002, -.0006), (r+.0002, .0006), (r-.001, .0006)], seam, 32), (a, 0, r), (90, 0, 0))
    return K.cut_up(parts+[ring])


def _post(up):
    """Two tubes side by side along z (x = -half, +half), sockets below; z = 0 their lower rim. The plate with its hole sits before the tubes' middle, at y = +lug."""
    T = TROLLEY
    black, hole = K.material('trolley_base_black', (.045, .045, .05), .38), K.material('trolley_base_hole', (.55, .55, .56), .5)
    r, b, L, h = T['tube'], T['bore'], T['long'], T['half']
    parts = []
    top = _peg(L) if not up else [(r, L-.001), (r-.001, L), (0, L)]
    for i, s in enumerate((-1, 1)):
        parts.append(K.move(K.revolve(f'tube_{i}', [(0, T['deep']), (b, T['deep']), (b, .003), (r-.0006, 0), (r, 0)]+top, black, 24), (s*h, 0, 0)))
    z = L-.045 if up else .055
    p = K.box('plate', (-h+.006, T['lug']-.0011, z-.016), (h-.006, T['lug']+.0011, z+.016), black, .0004, 1)
    K.cut(p, K.move(K.revolve('hole', [(0, -.01), (.0045, -.01), (.0045, .01), (0, .01)], black, 24), (0, T['lug'], z), (90, 0, 0)))
    return K.cut_up(parts+[p])


@K.model
def lower_trolley_post():
    """Lower piece of a double post: sockets below, plate near its lower end, swaged pegs on top."""
    return _post(False)


@K.model
def upper_trolley_post():
    """Upper piece of a double post: sockets below, plate near its closed upper end."""
    return _post(True)


# --- a button phone in parts: RekaDaily-10k-raw 75580c8c (Apache-2.0), 808 to 858 s. By eye, from the hand and the drivers: 112 x 46 mm shut. Heights are guesses.
# x: across, y: along (+y the end with the display), z = 0 the under side of the frame.
BUTTONS = dict(wide=.0228, front=.0230, long=.0560, wall=.0215, top=.0070, floor=.0012, seat=(0., .0270), r=.0090,
               ring=.0093, lip=.0010, disc=.0031, ledge=.0046, hinge=.0056, display=.0018, room=.0015, catch=.035)


def _plate(name, w, l, z0, z1, mat, r=.003, y=0.):
    return K.extrude(name, [(x, q+y) for x, q in K.rounded_rect((-w, -l), (w, l), r, 5)], z0, z1, mat)


@K.model
def button_phone_frame():
    """The middle frame of a button phone, open side up on a grey rest that is narrower than it. Fixed. The board lies in its lower half already (part of it here). Upper half: round seat for the loudspeaker, ledges for the display. Parts of their own: the display on its ribbon (hinge) and four catches on springs in the long walls.
    A catch reaches .7 mm into the frame; its nose lets the front go down and holds it."""
    P = BUTTONS
    black, rest = K.material('keypad_black', (.05, .05, .055), .55), K.material('keypad_rest', (.36, .38, .40), .8)
    green, gold, white, dark, tape = (K.material('keypad_'+n, c, r, m) for n, c, r, m in (('green', (.06, .30, .13), .5, 0),
            ('gold', (.72, .58, .28), .35, .7), ('white', (.88, .88, .86), .5, 0), ('dark', (.02, .02, .025), .12, 0),
            ('tape', (.16, .20, .26), .5, 0)))
    f = _plate('frame', P['wide'], P['long']-.0002, 0, P['top'], black, .006)
    K.cut(f, _plate('in', P['wall'], P['long']-.0017, P['floor'], .02, black, .0045))
    for s in (-1, 1):
        for y in (-P['catch'], P['catch']):
            K.cut(f, K.box('slot', (s*.0214 if s > 0 else -.0240, y-.0042, .0036), (.0240 if s > 0 else -.0214, y+.0042, .0062), black))
    x, y = P['seat']
    parts = [f]
    ring = K.move(K.revolve('ring', [(P['ring'], P['floor']-.0002), (P['ring']+.0016, P['floor']-.0002),
            (P['ring']+.0016, P['floor']+P['lip']-.0003), (P['ring']+.0013, P['floor']+P['lip']),
            (P['ring']+.0003, P['floor']+P['lip']), (P['ring'], P['floor']+P['lip']-.0003)], black, 40), (x, y, 0))
    parts.append(ring)
    for s in (-1, 1): parts.append(K.box(f'ledge_{s}',
            tuple(sorted((s*.0165, s*(P['wall']+.0002)))[i] if j == 0 else (.0030, P['floor']-.0002)[j-1] for j in range(3) for i in [0]),
            tuple(sorted((s*.0165, s*(P['wall']+.0002)))[1] if j == 0 else (.0080, P['ledge'])[j-1] for j in range(3)),
            black))
    parts.append(K.box('ledge_end', (-.0120, .0490, P['floor']-.0002), (.0120, P['long']-.0016, P['ledge']), black))
    b = _plate('board', .0205, .0262, P['floor']-.0001, .0036, green, .001, -.0265)
    parts.append(b)
    parts.append(_plate('keys', .0185, .0235, .0035, .0045, gold, .001, -.0265))
    parts.append(K.box('rest', (-.0170, -.0480, -.0300), (.0170, .0480, -.0001), rest, .001, 1))
    d = K.box('display', (-.0180, .0012, P['ledge']+.0001), (.0180, .0480, P['ledge']+P['display']), white)
    K.join(d, K.box('ribbon', (-.0090, -.0006, P['hinge']-.0006), (.0090, .0013, P['hinge']+.0006), gold))
    K.paint(d, dark, lambda c, n: n[2] > .5 and abs(c[0]) < .0181 and c[1] > .003)
    K.paint(d, tape, lambda c, n: n[2] < -.5)
    K.move(d, (0, 0, -P['hinge']))
    d.location = (0, 0, P['hinge'])
    parts.append(d)
    joints = dict(display=dict(joint='hinge', axis=[1., 0., 0.], limits=[-.02, 2.9], q0=2.1))
    for i, (s, y) in enumerate(((-1, -P['catch']), (1, -P['catch']), (-1, P['catch']), (1, P['catch']))):
        c = K.extrude(f'catch_{i}', [(.0207, .0045), (.0225, .0038), (.0225, .0060), (.0215, .0060)], y-.0035, y+.0035, black, axes='xzy')
        parts.append(K.move(c, (0, 2*y if s < 0 else 0, 0), (0, 0, 180 if s < 0 else 0)))
        joints[f'catch_{i}'] = dict(joint='slide',
                axis=[float(s), 0., 0.], limits=[0., .0012], q0=0.)
    return parts, joints


@K.model
def phone_speaker():
    """Loudspeaker: a silver disc in a black collar, z = 0 its under side."""
    P = BUTTONS
    metal, black = K.material('keypad_silver', (.80, .80, .81), .3, .8), K.material('keypad_black', (.05, .05, .055), .55)
    return [K.revolve('disc', [(0, 0), (P['r']-.0004, 0), (P['r'], .0004), (P['r'], P['disc']-.0004),
                               (P['r']-.0004, P['disc']-.0004), (P['r']-.0022, P['disc']-.0004), (P['r']-.0022, P['disc']),
                               (0, P['disc'])], metal, 40)], {}


@K.model
def phone_faceplate():
    """The front: z = 0 its rim (on the frame's edge when it is shut), outside at z = 4 mm. Window with a glass over the display, one large opening for the buttons, four tongues with a barb for the catches; two small catches on springs hold the buttons' rim."""
    P = BUTTONS
    black, glass = K.material('keypad_black', (.05, .05, .055), .55), K.material('keypad_glass', (.03, .035, .045), .08)
    f = _plate('front', P['front'], P['long'], 0, .0040, black, .006)
    K.cut(f, _plate('in', .0216, P['long']-.0015, -.001, .0028, black, .0045))
    K.cut(f, _plate('opening', .0191, .0236, .0, .01, black, .0015, -.0280))
    K.cut(f, _plate('window', .0158, .0203, .0, .01, black, .001, .0262))
    parts = [f, _plate('glass', .0170, .0215, P['room']-.0006, .0029, glass, .001, .0262), _plate('pane', .0158, .0203, .0027, .0040, glass, .001, .0262)]
    for i, (s, y) in enumerate(((-1, -P['catch']), (1, -P['catch']), (-1, P['catch']), (1, P['catch']))):
        t = K.extrude(f'tongue_{i}', [(.0203, .0029), (.0203, -.0036), (.0206, -.0036), (.0212, -.0028), (.0212, -.0026),
                                      (.0206, -.0023), (.0206, .0004), (.0217, .0004),
                                      (.0217, .0029)], y-.0030, y+.0030, black, axes='xzy')
        parts.append(K.move(t, (0, 2*y if s < 0 else 0, 0), (0, 0, 180 if s < 0 else 0)))
    for i, (x, s) in enumerate(((-.0110, -1), (.0110, -1), (-.0110, 1), (.0110, 1))):     # keep the front in place lengthwise
        t = K.extrude(f'end_{i}',
                      [(.0530, .0029), (.0530, -.0012), (.0536, -.0012), (.0541, -.0006), (.0541, .0004), (.0546, .0004), (.0546, .0029)],
                      -.0025, .0025, black, axes='yzx')
        parts.append(K.move(t, (x, 0, 0), (0, 0, 180 if s < 0 else 0)))
    joints = {}
    for i, (y, s) in enumerate(((-.0280-.0247, -1), (-.0280+.0247, 1))):
        parts.append(K.extrude(f'nub_{i}',
                               [(y-s*.0009, .0014), (y+s*.0010, -.0002), (y+s*.0012, .0019), (y-s*.0009, .0019)], -.0030,
                               .0030, black, axes='yzx'))
        joints[f'nub_{i}'] = dict(joint='slide', axis=[0., float(s), 0.], limits=[0., .0010], q0=0.)
    return parts, joints


@K.model
def phone_keypad():
    """The button mat, one piece: z = 0 its back, keys up. A thin rim of .8 mm goes behind the edge of the opening."""
    P = BUTTONS
    black, white = K.material('keypad_rubber', (.035, .035, .04), .6), K.material('keypad_white', (.88, .88, .86), .5)
    b = K.join(_plate('mat', .0199, .0244, .0043, .0051, black, .001), _plate('keys', .0188, .0233, .0050, .00625, black, .0012))
    K.join(b, _plate('back', .0150, .0200, 0, .0044, black, .001))
    for x in (-.0063, .0063): K.cut(b, K.box('line', (x-.0003, -.024, .0058), (x+.0003, .012, .01), black))
    for y in (-.0135, -.0050, .0035, .0120): K.cut(b, K.box('line', (-.03, y-.0003, .0058), (.03, y+.0003, .01), black))
    for x in (-.0125, 0, .0125):                         # a mark on every key
        for y in (-.0185, -.0092, -.0008, .0078): K.join(b, K.box('mark', (x-.0011, y-.0013, .0061), (x+.0011, y+.0013, .00627), white))
    K.join(b, K.box('mark', (-.0040, .0170, .0061), (.0040, .0182, .00627), white))
    return [b]
