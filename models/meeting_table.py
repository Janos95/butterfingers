"""2023-08-07 TRI meeting room setup (DROID 938130c4)."""
from models import kit as K
from models.motions import _items


@K.model
def white_meeting_table(things=(), ground=-.74, h=1.9):
    """White oval conference table in the TRI meeting room (2023-08-07 orientation: rounded end at +y,
    long table toward -y, medium-grey wall opposite the robot at +x, warm wood door wall at +y).
    x, y are the robot's, z = 0 is the table's top."""
    white = K.material('travel_table_white', (.86, .86, .85), .28)
    dark = K.material('travel_carpet_dark', (.025, .025, .028), .95)
    leg = K.material('travel_leg_dark', (.10, .10, .11), .5)
    half = [(.345, 2.3), (.340, 1.2), (.330, .30), (.325, -.20), (.335, -.42), (.400, -.60), (.540, -.72), (.750, -.80),
            (1.000, -.79), (1.270, -.71), (1.490, -.52), (1.640, -.22), (1.700, .20), (1.715, 1.2), (1.715, 2.3)]
    line = [half[0]]+K.smooth([(x, y, 0) for x, y in half[1:-1]], 5)+[half[-1]]
    ring = [(p[0], -p[1]) for p in line][::-1]
    parts = [K.extrude('table', ring, -.030, 0, white, .004, 2)]
    parts += [K.box(f'pillar_{i}', (.85, -b, ground+.0002), (1.20, -a, -.0302), leg, .01, 2) for i, (a, b) in enumerate(((-.05, .15), (1.5, 1.7)))]
    parts += _items(things)
    grey_wall = K.material('travel_grey_wall', (.36, .38, .40), .9)
    wood_wall = K.material('travel_wood_door', (.46, .31, .17), .55)
    X0, X1, Y0, Y1 = -1.5, 2.5, -2.8, 1.75
    parts += [
        K.box('floor', (X0-.1, Y0-.1, ground-.08), (X1+.1, Y1+.1, ground), dark),
        K.box('wall_rear', (X1, Y0-.1, ground), (X1+.1, Y1+.1, h), grey_wall),
        K.box('wall_left', (X0, Y1, ground), (X1, Y1+.1, h), grey_wall),
        K.box('door_wood', (.2, Y1-.015, ground+.001), (1.3, Y1-.001, 1.35), wood_wall, .003, 1),
        K.box('wall_right', (X0, Y0-.1, ground), (X1, Y0, h), grey_wall),
        K.box('wall_front', (X0-.1, Y0-.1, ground), (X0-.0003, Y1+.1, h), grey_wall),
        K.box('ceiling', (X0-.1, Y0-.1, h+.0003), (X1+.1, Y1+.1, h+.08), K.material('travel_ceil', (.82, .82, .81), .9)),
    ]
    chair = K.material('travel_chair_mesh', (.22, .23, .23), .85)
    for i, y in enumerate((-1.4, -.55, .25, .95)):
        parts.append(K.box(f'chair_{i}', (1.92, y-.22, -.25), (1.98, y+.22, .22), chair, .02, 3))
    # Conference speakerphone & black hub toward -y on the table.
    black = K.material('travel_phone_black', (.03, .03, .035), .35)
    parts.append(K.move(K.revolve('speakerphone', [(0, .0003), (.085, .0003), (.090, .012), (.075, .032), (0, .034)], black, 40), (.95, -.78, 0)))
    parts.append(K.box('hub', (1.10, -1.25, .0003), (1.35, -.95, .065), black, .008, 2))
    lamp = K.material('travel_lamp', (1., .99, .97), .5, emit=14.)
    return parts + [K.box(f'lamp_{i}', (a, c, h-.04), (b, d, h-.0005), lamp)
                    for i, (a, b, c, d) in enumerate(((.5, 1.1, -.4, .2), (.5, 1.1, -1.5, -.9), (-.8, -.2, -.4, .2)))]
