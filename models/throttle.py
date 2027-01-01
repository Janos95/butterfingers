"""Dirt bike throttle, after Aaron Greenway (CC BY 3.0, see CREDITS.md).
Millimetres. The Z axis follows the handlebar out towards the end of the grip.
"""
from models import kit as K
from models.kit import mm


def turning(name, profile, mat, n=40):
    return K.revolve(name, mm(profile), mat, n)


def alloy():
    return K.material('brushed alloy', (.68, .69, .67), .32, .68)


def casting():
    return K.material('black enamel', (.17, .18, .19), .38, .26)


@K.model
def throttle_bar():
    black, metal = casting(), alloy()
    red = K.material('handguard', (.66, .044, .023), .41)
    return [K.disc('stem', .016, .010, .160, black, 24, at=mm((0, 0, -113)), rot=(-90, 0, 0)),
            K.disc('perch', .019, -.133, -.094, black, 24),
            K.box('pivot', mm((-46, -9, -109)), mm((0, 9, -80)), black, .004, 3),
            K.sweep('brake lever', mm([(-39, 8, -95), (-55, 25, -78), (-66, 44, -55),
                                       (-74, 56, -22), (-78, 61, 19), (-84, 64, 57)]),
                    K.circle(.006, 16), metal, up=(0, 1, 0)),
            K.sweep('guard', mm([(-12, 0, -121), (-62, 27, -113), (-101, 65, -84),
                                 (-117, 84, -35), (-123, 91, 28), (-126, 93, 94)]),
                    mm([(-24, -2), (24, -2), (24, 2), (-24, 2)]), red, up=(0, 1, 0)),
            turning('handlebar', [(8, -150), (11, -150), (11, 131), (10, 133), (8, 133)], alloy()),
            turning('stop collar', [(11, 0), (14.5, 0), (14.5, 7.6), (14.1, 8), (11, 8)], alloy())]


@K.model
def throttle_grip():
    rubber = K.material('moulded rubber', (.112, .116, .12), .73)
    nylon = K.material('nylon', (.91, .86, .69), .49)
    parts = [turning('sleeve', [(13.3, 0), (14, 0), (14, 135), (12, 135), (12, 2)], nylon),
             turning('guard', [(14, 24), (29, 24), (30, 25), (30, 27), (22, 28), (16.5, 33), (14, 33)], rubber),
             turning('handgrip', [(14, 33), (16.5, 33), (16.5, 131), (18, 132), (18, 136),
                                  (16, 138), (0, 138), (0, 135), (14, 135)], rubber)]
    # Centre the index mark over the radial mouth of the cam.
    K.paint(parts[1], K.material('index', (.82, .75, .54)), lambda p, n: p.x < -.017 and abs(p.y) < .0024)
    for z in [36, 41, 46, 116, 121, 126]:
        parts.append(turning('rib', [(16.5, z), (17.1, z+.3), (17.1, z+1.4), (16.5, z+1.7)], rubber, 32))
    # Two cheeks retain the ends of the nipple. The wire passes through
    # the space between them. The radial entrance leads into a curved slot.
    edge = (K.arc(0, 0, 25.5, 168, -168, 52) + [(-14.5, -5.3), (-14.5, 0)]
            + K.arc(0, 0, 14.5, 175, 148, 7) + K.arc(-16.54, 10.33, 5, -32, 148, 13)
            + K.arc(0, 0, 24.5, 152, 167.5, 5))
    for z in (0, 8.6):
        cheek = K.extrude('cam', mm(edge[::-1]), z*.001, (z+4.4)*.001, nylon)
        K.cut(cheek, K.disc('bore', .014, -.001, .014, nylon, 40))
        parts.append(cheek)
    return parts


@K.model
def cable_nipple():
    return [turning('barrel', [(0, -5.6), (3, -5.6), (3.5, -5.1), (3.5, 5.1),
                              (3, 5.6), (0, 5.6)], K.material('brass', (.86, .64, .26), .29, .7), 20)]


def housing(left):
    black, metal = casting(), alloy()

    def sector(name, ri, ro, lo, hi, a=90, b=-90):
        arc = K.arc(0, 0, ro, b, a, 26) + K.arc(0, 0, ri, a, b, 26)
        return K.extrude(name, mm(arc), lo*.001, hi*.001, black, .00035, 1)

    parts = [sector('base', 15.5, 32, 0, 6.8), sector('lip', 24 if left else 15.5, 32, 22.5, 26)]
    for side in [-1, 1]:
        y = side*31
        width = (38 if left else 29) if (side < 0) == left else 12
        parts += [K.box('lug', mm((0, y-5, 2)), mm((width, y+5, 24)), black, .001, 2),
                  K.disc('boss', .0046, width*.001, (width+2)*.001, metal, 12, at=mm((0, y, 13)), rot=(0, 90, 0))]
    if left:
        parts += [sector('wall', 27, 32, 6.8, 22.5, 90, 12), sector('wall', 27, 32, 6.8, 22.5, -12, -90)]
        for s in [-1, 1]:
            y = s*8
            parts.append(K.box('guide wall', mm((29, y-2, 3)), mm((39, y+2, 25)), black, .0008, 2))
        # The cable adjuster supports the wire right up to the cam cavity.
        parts += [K.tube('adjuster', .0013, .004, .0315, .036, metal, 16,
                         at=mm((0, 0, 14.5)), rot=(0, 90, 0)),
                  K.box('cable entry', mm((36, -10, 0)), mm((60, 10, 26)), black, .002, 2),
                  K.disc('ferrule', .007, .060, .066, metal, 16, at=mm((0, 0, 14.5)), rot=(0, 90, 0)),
                  K.sweep('boot', mm([(66, 0, 14.5), (71, 0, 14.5), (76, 0, 13.5), (80, 0, 10.5),
                                     (82, 0, 5.5), (82, 0, -14)]), K.circle(.005, 12), black, up=(0, 1, 0)),
                  K.sweep('sheath', mm([(82, 0, -14), (82, 0, -26), (83, 0, -44),
                                       (86, 0, -59)]), K.circle(.0034, 12), casting(), up=(0, 1, 0))]
        return [K.move(p, rot=(0, 0, 180)) for p in parts]
    return parts + [sector('wall', 27, 32, 6.8, 22.5),
                    K.box('cover spine', mm((29, -11, 0)), mm((48, 11, 26)), black, .0015, 2)]


@K.model
def throttle_elbow():
    return housing(True)


@K.model
def throttle_cover():
    return housing(False)
