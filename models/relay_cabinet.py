"""Control cabinet with a plug-in relay (HoloAssist R202-7Nov-CircuitBreaker, 5 to 113 s). In mm. The cabinet is cut down: 380 wide, 440 high, 160 deep; its open front is y = 0, z = 0 its floor.
Relay after the drawings of the usual plug-in relay with eight blades (21.5 x 28 x 35.5, blades 2.8 x .5 x 6.4). What nobody sees is a guess: see sims/relay_in_cabinet/relay_in_cabinet.py."""

import numpy as np

from models import kit as K

SOCKET = (-20., 124., 200.)                              # middle of the socket's face in the cabinet
PINS = [(x, z) for x in (-6, 6) for z in (-11, -4, 3, 9)]
HINGE, AXLE = (-183., -1.), (170., 26., 330.)            # the door's hinge (x, y), the lever's axle
box = lambda name, lo, hi, mat, r=0.: K.box(name, np.array(lo)/1e3, np.array(hi)/1e3, mat, r/1e3, 2)


def paint(name, rgb, rough=.45, metal=0., **kw): return K.material('panel_'+name, rgb, rough, metal, **kw)


def disc(name, r, h, mat, at, rot=(0, 0, 0), n=24): return K.move(K.extrude(name, K.circle(r/1e3, n), 0, h/1e3, mat), tuple(v/1e3 for v in at), rot)


@K.model
def cabinet_relay(burnt=0):
    """Clear housing over a coil, black foot, eight blades to +y; y = 0 is the face that comes to lie on the socket. A white stripe on the end that is up."""
    black, steel = paint('foot', (.03, .03, .033)), paint('steel', (.62, .62, .64), .3, .9)
    clear = K.material(f'panel_clear{burnt}', (.55, .45, .36) if burnt else (.93, .955, .97), .06, clear=.70 if burnt else .90)
    foot = box('foot', (-10.75, -5, -14), (10.75, 0, 14), black, .5)
    for x, z in PINS:
        w = lambda y, a, b: [((x+i)/1e3, y/1e3, (z+j)/1e3) for i, j in ((-a, -b), (-a, b), (a, b), (a, -b))]
        foot = K.join(foot, K.loft('blade', [w(-.4, 1.4, .25), w(4.9, 1.4, .25), w(6.4, .8, .1)], steel))
    case = box('case', (-10.75, -35.5, -14), (10.75, -4.9, 14), clear, .8)
    K.cut(case, box('hollow', (-9.95, -34.7, -13.2), (9.95, -5.2, 13.2), clear))
    coil = K.move(K.revolve('coil',
                            [(0, 0), (.0065, 0), (.0065, .001), (.0055, .0012), (.0055, .0138), (.0065, .014), (.0065, .015), (0, .015)],
                            paint('burnt' if burnt else 'coil', (.10, .07, .05) if burnt else (.75, .42, .16), .5), 24), (0,
                            -.018, -.011))
    frame = box('frame', (-7.5, -26, -12.6), (7.5, -5.1, -11.1), steel)
    arm = box('arm', (-6, -25, 5.2), (6, -8, 6.4), steel)
    stripe = box('stripe', (-7, -35.8, 9.5), (7, -35.4, 12.5), paint('white', (.86, .86, .84)))
    return [foot, case, coil, frame, arm, stripe]


@K.model
def cabinet_cabinet():
    """Cabinet with door (hinge on the left), handle, lever on the right flange. The lever's axle carries a finger behind the door: with the lever up it stands before the lip on the door's inside and holds the door."""
    black, dark, plate = paint('black', (.022, .023, .026), .38), paint('dark', (.05, .052, .056), .5), paint('plate', (.42, .40, .44), .42, .5)
    steel, white, yellow = paint('steel', (.62, .62, .64), .3, .9), paint('white', (.86, .86, .84)), paint('yellow', (.92, .75, .03))
    red = paint('red', (.75, .05, .03))
    copper, grey, blue = paint('copper', (.72, .36, .14), .4, .5), paint('grey', (.34, .37, .36), .5), paint('blue', (.05, .16, .55))
    brown, iron = paint('varnish', (.42, .19, .05), .3), paint('iron', (.17, .14, .12), .7)
    wall = [box('left', (-190, 0, 0), (-187, 160, 440), black), box('floor', (-190, 0, 0), (190, 160, 3), black),
            box('roof', (-190, 0, 437), (190, 160, 440), black), box('right', (187, 0, 0), (190, 160, 440), black),
            box('back', (-190, 157, 0), (190, 160, 440), black)]
    flange = box('flange', (150, 0, 0), (190, 3, 440), black, .6)
    K.cut(flange, box('slot', (158, -5, 286), (182, 8, 374), black))
    parts = [*wall, flange, box('mount', (-170, 149, 20), (140, 157.5, 425), plate)]
    # the socket: eight slots, behind them on each side a spring that presses on the blades' edges
    x0, y0, z0 = SOCKET
    s = box('socket', (x0-14, y0, z0-31), (x0+14, 149.5, z0+31), grey, .8)
    for x, z in PINS:                                    # .3 beside a blade, .08 above and below, a small funnel
        w = lambda y, a, b: [((x0+x+i)/1e3, (y0+y)/1e3, (z0+z+j)/1e3) for i, j in ((-a, -b), (-a, b), (a, b), (a, -b))]
        K.cut(s, K.loft('hole', [w(-.5, 2.1, .8), w(0, 2.1, .8), w(.9, 1.7, .33), w(8, 1.7, .33)], dark))
    for x in (-1, 1): K.cut(s, box('room', (*sorted((x0+x*7.0, x0+x*10.4))[:1], y0+2.2, z0-13.6), (max(x0+x*7.0, x0+x*10.4), y0+8., z0+11.6), dark))
    s = K.join(s, box('mark', (x0-7, y0-.3, z0+19), (x0+7, y0+.1, z0+22), white))
    parts.append(s)
    for x in (-14, 14):                                  # rims beside the relay
        a, b = sorted((x0+np.sign(x)*11.15, x0+x))
        parts.append(box('rim', (a, y0-4, z0-14.5), (b, y0+.2, z0+14.5), grey, .4))
    springs = []
    for k, d in (('left', -1), ('right', 1)):
        a, b = 7.2, 9.2
        o = [(x0+d*a, 7.6), (x0+d*a, 4.4), (x0+d*(a+.9), 2.6), (x0+d*b, 2.6), (x0+d*b, 7.6)]
        o = [(x/1e3, (y0+y)/1e3) for x, y in o]
        springs.append(K.extrude(f'spring_{k}', o if d < 0 else o[::-1], (z0-13)/1e3, (z0+11)/1e3, copper))
    # what stands around it: transformer left, contactor right below, breaker above, strips, cables
    parts += [box('core', (-116, 86, 158), (-58, 149.5, 232), iron, 1), box('winding', (-122, 98, 172), (-52, 140, 218), brown, 6)]
    parts += [box('contactor', (45, 78, 92), (118, 149.5, 178), white, 2),
              box('contactor_foot', (52, 96, 70), (111, 149.5, 92.5), dark, 1),
              box('contactor_top', (52, 104, 177.5), (111, 149.5, 196), dark, 1)]
    for i in range(3): parts.append(disc('screw', 5, 4, copper, (62+i*20, 104.2, 187), (90, 0, 0)))
    parts += [box('breaker', (30, 92, 330), (112, 149.5, 415), blue, 2),
              box('breaker_face', (44, 84, 344), (98, 92.5, 400), white, 1),
              box('starter', (-90, 96, 335), (0, 149.5, 415), dark, 2),
              box('starter_face', (-74, 88, 352), (-16, 96.5, 398), white, 1)]
    for i in range(3): parts += [box('strip', (-120, 146, 40+i*32), (-20, 149.5, 54+i*32), white)]
    for i in range(3):
        for a, b, c, m in ((-75+i*30, 335, 40+i*24, black),):
            p = np.array([(a, 122, b), (a+2, 112-4*i, b-28), ((a+c)/2, 106-5*i, b-58-6*i), (c-2, 112-4*i, b-24), (c, 122, b-4)])/1e3
            parts.append(K.sweep('cable', K.smooth(p, 5), K.circle(.0062, 12), m, up=(0, 1, 0)))
    for i in range(4):
        p = np.array([(x0-9+i*6, 140, z0+30.5), (x0-9+i*6, 136, z0+40), (x0+8+i*9, 134+i, z0+46+i*3), (60+i*12, 138, 205+i*3), (64+i*12, 146, 194)])/1e3
        parts.append(K.sweep('wire', K.smooth(p, 4), K.circle(.0014, 8), (red, black, blue, red)[i], up=(0, 1, 0)))
        p = np.array([(x0-9+i*6, 140, z0-30.5), (x0-9+i*6, 137, z0-40), (x0-12+i*8, 140, z0-50), (x0-14+i*8, 149.6, z0-56)])/1e3
        parts.append(K.sweep('wire_low', K.smooth(p, 4), K.circle(.0014, 8), (red, blue, black, red)[i], up=(1, 0, 0)))
    parts += [disc('on_mark', 6, .6, white, (170, .1, 392), (90, 0, 0)), box('off_mark', (165, -.5, 262), (175, .1, 272), white)]
    # the door
    door = box('door', (-184, -2.5, 4), (147, -.5, 436), black, .4)
    for lo, hi in (((-184, -1, 4), (-181, 12, 436)), ((138, -1, 4), (141, 12, 300)), ((-184, -1, 4), (141, 12, 7)),
                   ((-184, -1, 433), (100, 12, 436))): door = K.join(door, box('rim', lo, hi, black))
    door = K.join(door, box('sign', (-150, -3.3, 60), (70, -2.4, 210), white))
    door = K.join(door,
                  box('sign_low', (-144, -3.7, 66), (64, -3.2, 160), yellow))
    door = K.join(door,
                  box('sign_top', (-144, -3.7, 163), (64, -3.2, 204), black))
    door = K.join(door, box('letters', (-126, -4.0, 174), (46, -3.6, 193), yellow))
    door = K.join(door, box('note', (72, -3.3, 330), (112, -2.4, 405), white))
    door = K.join(door, box('note_red', (74, -3.6, 372), (110, -3.2, 382), red))
    door = K.join(door, K.move(K.extrude('triangle', [(-.017, 0), (.017, 0), (0, .030)], 0, .0009, yellow), (.092, -.0024, .290), (90, 0, 0)))
    for z in (120, 220): door = K.join(door, box('foot', (103, -5, z-9), (127, -2.4, z+9), steel, .8))
    path = K.smooth(np.array([(115, -4, 120), (115, -30, 124), (115, -43, 138), (115, -45, 170), (115, -43, 202), (115, -30, 216), (115, -4, 220)])/1e3, 5)
    door = K.join(door, K.sweep('handle', path, K.circle(.0055, 16), steel, up=(1, 0, 0)))
    xa, ya, za = AXLE                                    # the lip inside: a shelf over the axle's finger, bent down behind it
    door = K.join(door, box('shelf', (110, -1, za+27), (126, ya+10, za+29), steel))
    door = K.join(door,
                  box('lip', (110, ya+7, za+10), (126, ya+10, za+28), steel))
    # the lever: 0 = straight out, + up
    lever = K.move(K.extrude('lever', K.circle(.006, 24), -.064, .012, dark), (xa/1e3, ya/1e3, za/1e3), (0, 90, 0))
    def turned(p, a): return K.move(p, (0, ya/1e3, za/1e3), (-a, 0, 0))
    lever = K.join(lever, turned(box('arm', (xa-8, -77, -5), (xa+8, 0, 5), dark, 1.5), 0))
    lever = K.join(lever, turned(box('grip', (xa-9, -78, -7), (xa+9, -44, 7), black, 2.5), 0))
    lever = K.join(lever, turned(box('red_label', (xa-6, -76, -7.4), (xa+6, -54, -6.8), red), 0))
    lever = K.join(lever,
                   turned(box('white_label', (xa-6, -76, 6.8), (xa+6, -54, 7.4), white), 0))
    lever = K.join(lever, turned(box('finger', (111, -22, -4.5), (125, 0, 4.5), steel, .8), 40))
    for ob, at in ((door, (*HINGE, 0)), (lever, AXLE)):  # a joint turns about its part's own zero
        at = np.array(at)/1e3
        K.move(ob, tuple(-at))
        ob.location = tuple(at)
    joints = dict(door=dict(joint='hinge', axis=[0., 0., -1.], limits=[0., 1.95], q0=0.),
                  lever=dict(joint='hinge', axis=[-1., 0., 0.], limits=[-.87, .87], q0=0.),
                  spring_left=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .0011], q0=0.),
                  spring_right=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .0011], q0=0.))
    return [*parts, *springs, door, lever], joints


@K.model
def cabinet_toolbox():
    """Small red steel box, shut, 150 x 90 x 92."""
    red, steel = paint('box', (.62, .035, .025), .35), paint('steel', (.62, .62, .64), .3, .9)
    b = box('box', (-75, -45, 0), (75, 45, 74), red, 2)
    lid = box('lid', (-76.5, -46.5, 73.5), (76.5, 46.5, 92), red, 2)
    return [b, lid, box('hasp', (-9, -49, 60), (9, -46.4, 84), steel, .8), box('hinge', (-60, 46.4, 70), (60, 48.5, 77), steel, .8)]


@K.model
def cabinet_table():
    top, wall, lamp = paint('top', (.62, .62, .60), .5), paint('wall', (.80, .79, .77), .7), paint('lamp', (1., .98, .95), .5, emit=16.)
    leg = paint('leg', (.30, .30, .31), .5, .4)
    return [box('table', (250, -330, -30), (800, 261.5, 0), top, 3),
            *[box('leg', (x, y, -745), (x+35, y+35, -29), leg) for x in (262, 755) for y in (-318, 235)],
            box('wall', (-1600, 262, -760), (1600, 282, 1700), wall),
            box('ground', (-1600, -1800, -760), (1600, 270, -740), paint('ground', (.16, .16, .17), .7)),
            box('lamp', (-250, -900, 1500), (350, -450, 1510), lamp)]
