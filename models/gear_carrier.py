"""Grinder bearing carrier. Origin z = 0 on the joint face."""
from math import cos, pi, sin
from models import kit as K


def colours():
    return (K.material('cast', (.038, .042, .049), .47, .37),
            K.material('machined', (.46, .49, .52), .32, .74))


def tooth(r1, r2, z, depth, pitch, c):
    # Taper to the inner diameter, straight flanks, narrow tooth tips.
    return K.loft('tooth', [[(r*cos(a*pitch), r*sin(a*pitch), h)
                             for r, a in ((r1, -w), (r2, -w), (r2, w), (r1, w))]
                            for h, w in ((z, .235), (z+depth, .12))], c)


def drilled(n, z, h, c, r):
    plate = K.box(n, (-.033, -.033, z), (.033, .033, z+h), c, min(h*.31, .004))
    for x in (-.025, .025):
        for y in (-.025, .025):
            K.cut(plate, K.disc('hole', r, z-.001, z+h+.001, c, 20, (x, y, 0)))
    return plate


@K.model
def gear_carrier():
    black, steel = colours()
    flange = drilled('plate', 0, .007, black, .00265)
    K.cut(flange, K.disc('shaft', .008, -.001, .008, black, 32))
    parts = [flange,
             K.tube('collar', .019, .026, -.005, 0, steel, 112),
             K.revolve('hub', K.mm([(8, 7), (24, 7), (24, 10), (19, 13), (13, 15), (8, 15)]), black, 48),
             K.tube('lip', .024, .028, .007, .009, steel, 48)]
    arbor = K.revolve('arbor', K.mm([(0, -20), (10, -20), (10, -14), (23, -14), (23, -9),
                                     (15, -7), (7, -7), (7, 41), (6.5, 42), (0, 42)]), steel, 48)
    wheel = [arbor] + [K.move(tooth(.016, .023, -.014, -.003, pi/12, steel), rot=(0, 0, 15*i+7.5))
                       for i in range(24)]
    parts.append(K.group('spindle', wheel))
    return parts, dict(spindle=dict(joint='hinge', axis=[0., 0., 1.], limits=[-100., 100.], q0=0.))


@K.model
def gear_housing():
    black, steel = colours()
    ring = drilled('housing', -.040, .040, black, .00205)
    K.cut(ring, K.disc('bore', .02622/cos(pi/112), -.036, .004, black, 112))
    K.cut(ring, K.disc('cross', .009, -.045, -.022, black, 32, (0, 0, -.0235), (0, 90, 0)))
    parts = [ring,
             K.box('drive', (-.104, -.030, -.040), (-.033, .030, -.005), black, .006),
             K.box('rest', (-.101, -.034, -.050), (.035, .034, -.040), black, .003)]
    pin = [K.tube('shaft', 0, .006, -.152, -.015, steel, 48)]
    for i in range(10):
        # Rotating about local Z, later turned onto X. Local -X is up.
        tip = K.loft('gear', [[(r*cos(a), r*sin(a), z)
                               for r, a in ((.006, -.14), (.009, -.07), (.009, .07), (.006, .14))]
                              for z in (-.023, -.016)], steel)
        pin.append(K.move(tip, rot=(0, 0, 36*i)))
    drive = K.move(K.group('pinion', pin), rot=(0, 90, 0))
    drive.location = (0, 0, -.0235)
    return parts + [drive], dict(pinion=dict(joint='hinge', axis=[1., 0., 0.], limits=[-100., 100.], q0=0.))


@K.model
def bins():
    red = K.material('parts', (.51, .032, .021), .5)
    blue = K.material('bin', (.016, .10, .39), .48)
    white = K.material('table', (.74, .72, .7), .74)
    grey = K.material('mat', (.21, .21, .22))
    light = K.material('light', (1, .98, .96), .6, emit=11)
    parts = [K.box('table', (-.780, -.620, -.035), (.760, .705, 0), white),
             K.box('wall', (-.800, .690, 0), (.800, .720, .950), white),
             K.box('light', (-.440, -.430, 1.080), (.430, .220, 1.090), light),
             K.box('mat', (-.190, -.135, 0), (.130, .125, .002), grey, .001),
             K.box('base', (-.280, .245, 0), (.184, .423, .003), red)]
    for x in (-.280, -.164, -.048, .068, .184):
        parts.append(K.box('divider', (x-.0015, .245, .003), (x+.0015, .423, .055), red))
    for y, h in ((.245, .019), (.421, .055)):
        parts.append(K.box('rim', (-.280, y, .003), (.184, y+.002, h), red))
    b = K.box('blue', (.190, .201, 0), (.360, .445, .086), blue, .006)
    K.cut(b, K.box('inner', (.194, .205, .004), (.356, .441, .090), blue, .004))
    return parts + [b]
