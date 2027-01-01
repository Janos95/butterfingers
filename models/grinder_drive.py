"""Head of an angle grinder for grinder_head (KIT IMPACT v1.1, KratosWen/IMPACT, CC BY-NC-SA 4.0). Millimetres here.

Frames: housing: middle of its open top face, motor side +x. Shaft, small gear and rear ring share one frame, on the axis of the shaft, 23.5 below that face: the same place as the housing's when put together.
Teeth and spindle as in gear_carrier (grinder_bearing_plate), the shaft as in fan_armature (fan_through_pinion), both from the same films.
"""
import numpy as np

from models import kit as K

AXIS = -23.5
BACK = 40                                                # outer face of the housing towards the motor
BASE = -81                                               # underside of the rest



def B(name, lo, hi, mat, r=0.):
    return K.box(name, K.mm(lo), K.mm(hi), mat, r*.001)


def lathe(name, profile, mat, n=48):
    return K.revolve(name, K.mm(profile), mat, n)


def along(name, profile, mat, n=48):
    """(r, x) section turned round the x axis"""
    return K.move(lathe(name, profile, mat, n), rot=(0, 90, 0))


def rect(x, y, r):
    return [tuple(p) for p in K.rounded_rect(K.mm((-x, -y)), K.mm((x, y)), r*.001, 4)]


def colours():
    return dict(cast=K.material('grinder_cast', (.33, .34, .36), .5, .2),
                steel=K.material('grinder_steel', (.50, .52, .55), .3, .75),
                white=K.material('grinder_nylon', (.88, .87, .82), .5),
                copper=K.material('grinder_windings', (.38, .15, .06), .4, .5),
                dark=K.material('grinder_gear', (.42, .40, .34), .3, .6),
                ring=K.material('grinder_ring', (.13, .20, .30), .5), rest=K.material('grinder_rest', (.42, .44, .45), .8))


@K.model
def grinder_housing():
    """Open gear housing on its rest, with a ledge for the rear ring."""
    c = colours()
    walls = K.extrude('walls', rect(40, 47, 5), -.040, 0, c['cast'])
    K.cut(walls, K.extrude('room', rect(30, 37.5, 2.5), -.041, .001, c['cast']))
    K.cut(walls, K.move(along('port', [(0, 28), (10.4, 28), (10.4, 42), (0, 42)], c['cast'], 32), K.mm((0, 0, AXIS))))
    for x in (-35, 35):
        for y in (-41, 41):
            K.cut(walls, K.move(lathe('hole', [(0, -12), (2, -12), (2, 1), (0, 1)], c['cast'], 12), K.mm((x, y, 0))))
    seat = K.move(along('seat',
                        [(6.15, 30), (11, 30), (11, 40.2), (25.6, 40.2), (26.5, 41.2), (26.5, 46), (11, 46), (11, 60), (7.1, 60), (6.15, 58.6)],
                        c['cast'], 64), K.mm((0, 0, AXIS)))
    return [walls, seat, B('floor', (-40, -47, -45), (40, 47, -40.01), c['cast']), B('rest', (-46, -51, BASE),
                           (39.5, 51, -45.01), c['rest'], 1.5), K.extrude('ledge',
                           [(x*.001, z*.001) for x, z in ((39.51, BASE), (96, BASE), (96, AXIS-42), (82, AXIS-33.4), (46.01, AXIS-33.4))],
                           -.019, .019, c['rest'], axes='xzy')]


@K.model
def grinder_rotor():
    """Shaft with fan and windings; tip at x = 11, shoulder for the gear at 26, fan hub at 60."""
    c = colours()
    shaft = along('shaft', [(0, 11), (3, 11), (4, 12.2), (4, 26), (5.2, 26), (6, 27), (6, 166), (0, 166)], c['steel'])
    fan = [along('hub', [(6.01, 60), (10, 60), (10, 63), (23, 63), (23, 65), (6.01, 65)], c['white'])]
    fan += [K.move(B(f'blade_{i}', (65.01, -.7, 13), (69, .7, 23), c['white']), rot=(i*40, 0, 0)) for i in range(9)]
    return [shaft]+fan+[along('windings', [(6.01, 80), (14, 80), (16, 83), (16, 140), (14, 143), (6.01, 143)], c['copper']),
                        along('collector', [(6.01, 146), (10, 146), (10, 158), (6.01, 158)], c['steel'], 32)]


@K.model
def grinder_pinion():
    """Small bevel gear, 12 long, its narrow end towards the shaft's tip (-x); back at x = 26."""
    c = colours()
    parts = [along('hub', [(4.15, 14), (6.1, 14), (6.1, 26), (5, 26), (4.15, 25.1)], c['dark'], 40)]
    for i in range(10):
        a = [[(x, r*np.cos(t), r*np.sin(t)) for r, t in ((5.9, -.15), (o, -.07), (o, .07), (5.9, .15))] for x, o in ((14, 6.9), (19, 9), (26, 9))]
        parts.append(K.move(K.loft(f'tooth_{i}', [[tuple(K.mm(p)) for p in l] for l in a], c['dark']), rot=(36*i, 0, 0)))
    return parts


@K.model
def grinder_ring():
    """Rear ring: goes over the windings onto the round seat of the housing; hides the fan."""
    c = colours()
    L = [(BACK, 33, 26.8), (71, 33, 26.8)]
    body = K.move(K.extrude('body', rect(33, 33, 6), .040, .071, c['ring']), rot=(0, 90, 0))
    K.cut(body, along('bore', [(0, 39), (28, 39), (28, 40), (26.8, 41.2), (26.8, 72), (0, 72)], c['ring'], 64))
    wall = K.move(K.extrude('wall', rect(33, 33, 6), .07101, .075, c['ring']), rot=(0, 90, 0))
    K.cut(wall, along('eye', [(0, 70), (18.5, 70), (18.5, 76), (0, 76)], c['ring'], 48))
    return [body, wall]


@K.model
def grinder_plate():
    """Bearing plate with spindle and large bevel gear, joint face z = 0."""
    c = colours()
    plate = K.extrude('plate', rect(38.5, 47, 5), 0, .007, c['cast'])
    K.cut(plate, lathe('eye', [(0, -1), (9, -1), (9, 8), (0, 8)], c['cast'], 32))
    for x in (-35, 35):
        for y in (-41, 41):
            K.cut(plate, K.move(lathe('hole', [(0, -1), (2.6, -1), (2.6, 8), (0, 8)], c['cast'], 16), K.mm((x, y, 0))))
    rim = K.loft('rim', [[(*p, z*.001) for p in rect(x, y, 2.5)] for x, y, z in ((28.6, 36.1, -5), (29.7, 37.2, -3.6), (29.7, 37.2, 0))], c['steel'])
    K.cut(rim, lathe('inside', [(0, -6), (24.6, -6), (24.6, 1), (0, 1)], c['steel']))
    parts = [plate, rim, lathe('hub', [(8, 7), (24, 7), (24, 10), (19, 13), (13, 15), (8, 15)], c['cast'])]
    wheel = [lathe('arbor', [(0, -15), (8, -15), (8, -14), (23, -14), (23, -10), (12, -8), (7, -7), (7, 41), (6.2, 42), (0, 42)], c['steel'])]
    for i in range(24):
        a = [[(r*np.cos(t), r*np.sin(t), z) for r, t in ((14, -w), (22, -w), (22, w), (14, w))] for z, w in ((-17, .12*np.pi/12), (-14, .235*np.pi/12))]
        wheel.append(K.move(K.loft(f'tooth_{i}', [[tuple(K.mm(p)) for p in l] for l in a], c['steel']), rot=(0, 0, 15*i+7.5)))
    return parts+[K.group('spindle', wheel)], dict(spindle=dict(joint='hinge', axis=[0., 0., 1.], limits=[-100., 100.], q0=0.))


@K.model
def grinder_trays():
    """Two rests for the rotor and one for the small gear, in a grey insert. Origin: under the rotor's shoulder (frame of the shaft, 32 below its axis)."""
    c = colours()
    parts = [B('insert', (30, -30, -32), (168, 30, -28), c['rest'])]
    for n, x, r in (('front', 44, 6), ('rear', 130, 16)):
        b = B(n, (x, -22, -28.01), (x+6, 22, -.5*r), c['rest'])
        K.cut(b, K.extrude('v', [(y*.001, z*.001) for y, z in ((0, -r*1.4142), (30, 30-r*1.4142), (-30, 30-r*1.4142))],
                           (x-1)*.001, (x+7)*.001, c['rest'], axes='yzx'))
        parts.append(b)
    return parts


@K.model
def grinder_nest():
    """The small gear lies in it with its axis level. Origin: the frame of the gear."""
    c = colours()
    return [B('foot', (4, -16, -14), (36, 16, -11), c['rest'])]+[B(f'bar_{s}', (14, min(s*4, s*7), -10.99),
              (26, max(s*4, s*7), -6.6), c['rest']) for s in (-1, 1)]
