"""Source: https://ndownloader.figshare.com/files/58894939 | 75–177 s | Licence: CC BY 4.0

a chain. Put a small hollow-shaft motor together: sensor, plate with coils, ball bearing and magnet wheel into a black housing.

From Figshare 30401416, MotorAssembly.mp4, 75 to 177 s (CC BY 4.0), an open-source low-profile motor. Seen there: two hands press the ball bearing onto the collar of the plate (75 to 82 s), put the black wheel on it, its hollow shaft
through the bearing (84 to 94 s), lay the iron ring into the wheel (98 to 102 s), turn all of it over, put the grey sensor over the shaft that comes out below (112 to 118 s), screw it on, and put the black housing over it with the white
socket in its opening (168 to 176 s).
Sizes from the parts list and board files of the same publication: board 62 x 62 mm, hole in it 28 mm, 18 inductors 6 x 6 x 4.5 mm in a circle of 50 mm; bearing 6805, 25 x 37 x 7 mm; metal plate 3 mm; 24 magnets 5 x 2 mm; hole of the
sensor 15.9 mm. Measured in the film: body of the sensor 42 mm, its socket 19.5 mm wide, reaching 28 mm from the middle; housing with a step all round in which the plate lies flush, a wide opening for the socket, a pit in its floor.
Guessed: housing 68.6 mm wide, heights inside it, the printed fits (all round: bearing on the collar .1 mm, wheel on the bearing .1, shaft in the sensor .14, plate in the housing .2), the socket 1.8 mm higher than the sensor, masses.
STAND-INS: the magnets do not pull the wheel down or turn it. The iron ring sits on the wheel from the start. No screws, no cable, no glue: the parts only lie in one another. The housing has no lid.
What is hard: (c) the sensor lies the wrong way up and has to be turned over, its hole in the middle and its socket in the opening; (d) turned wrong or off the middle it holds the plate too high or stops the shaft, and that shows only two
or three steps later, when it is covered; a bearing that is not all the way down keeps the wheel too high.
The path is ours, 29 s, with one arm, in another order than the film: from the housing upwards.
"""
import numpy as np

from engine.materials import loose

STEP, REST, THICK, PLATE, RIM, BOARD = .0020, .0144, .0110, .0030, .0190, .0016     # as in models/pressure_cooker.py: step of the collar; step in the housing on which the plate lies; sensor; plate; the housing's rim; the green board
AT = dict(housing=(-.105, .010, 0), plate=(0., 0., PLATE), bearing=(-.012, -.085, 0), wheel=(-.110, -.078, .0140), sensor=(-.200, .040, 0))
TURN = dict(housing=0., plate=0., bearing=0., wheel=20., sensor=10.)
MASS = dict(housing=.032, plate=.055, bearing=.022, wheel=.030, sensor=.020)


def turned(a):
    a = np.radians(a)/2
    return [0., 0., float(np.sin(a)), float(np.cos(a))]


scene = dict(
    title='Put the small motor together in the black housing. The grey sensor lies on the floor of the housing, its side with the dark ring and the thin slit facing down, its white socket in the opening at the side. The green board lies with its metal plate on the step inside the '
    'housing, level and all the way down, the black coils up. The ball bearing sits on the metal collar in the middle, down to its step. The black wheel sits on the bearing, all the way down, its hollow shaft through bearing, plate and sensor', task='wc10_figshare_30401416', exposure=1.6,
    objects=[
        *[dict(name=n, model='motor_'+n, at=list(AT[n]), quat=turned(TURN[n]), **loose('metal' if n in ('plate', 'bearing') else 'plastic', MASS[n])) for n in AT],
        dict(name='desk', model='motor_desk', at=[0, 0, 0]),
        dict(name='room', model='printer_room', at=[0, .1, 0]),
    ],
    views=[dict(eye=(-.03, -.40, .34), target=(-.08, -.01, 0), fov=46), dict(eye=(.03, -.17, .15), target=(-.10, .010, .015), fov=36)],
)


def success(r):
    P, p = r.frame('plate')
    def seen(n):                                         # where a part is as the plate sees it: turned, moved
        R, t = r.frame(n)
        return P.T@R, P.T@(t-p)
    tilt = lambda R: float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    out, say = {}, {}
    B, b = seen('bearing'); lean = float(np.degrees(np.arccos(np.clip(abs(B[2, 2]), 0, 1)))); low = b[2] if B[2, 2] > 0 else b[2]-.0070
    out['bearing_down'] = bool(abs(low-STEP) < .0003 and lean < .8 and np.hypot(*b[:2]) < .0006)
    W, w = seen('wheel')
    out['wheel_down'] = bool(abs(w[2]) < .0004 and tilt(W) < .8 and np.hypot(*w[:2]) < .0006)
    H, h = seen('housing'); up = h[2]+REST+PLATE         # the housing's step below the plate's underside: 0
    out['plate_in_housing'] = bool(abs(up) < .0004 and tilt(H) < .7 and np.hypot(*h[:2]) < .0009)
    S, s = seen('sensor'); gap = -PLATE-s[2]; back = float(np.degrees(np.arccos(np.clip(-S[2, 2], -1, 1))))
    out['sensor_on_shaft'] = bool(-.0004 < gap < .0009 and back < 1.5 and np.hypot(*s[:2]) < .0008)
    turn = float(np.degrees(np.arctan2(*(S[:, 0] @ H[:, [1, 0]]))))
    out['socket_in_opening'] = abs(turn) < 12
    hands = [r.frame(n)[1] for n in ('hand', 'hand2') if n in r.e.names]
    out.update(let_go=min(np.linalg.norm(r.points(n)-y, axis=1).min() for y in hands for n in AT) > .020, still=max(r.speed(n) for n in AT) < .02)
    return dict(out, bearing_high_mm=1e3*(low-STEP), bearing_tilt=lean, wheel_high_mm=1e3*w[2], wheel_tilt=tilt(W), plate_high_mm=1e3*up, plate_tilt=tilt(H), sensor_gap_mm=1e3*gap, sensor_tilt=back, sensor_off_mm=1e3*float(np.hypot(*s[:2])), socket_turned=turn)
