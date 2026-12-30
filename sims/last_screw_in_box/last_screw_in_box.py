"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Install_The_Aluminum_Box (dataset) | 24–125 s | Licence: Apache-2.0

The last screw of a cast box, with the electric screwdriver.

Recording: unitreerobotics/G1_Dex1_Install_The_Aluminum_Box episode 0, 24 to 125 s (Apache-2.0). Two hands put a screw into each corner of the lid and drive it in; the driver runs when it is pressed. Here one arm does one
corner: the other three are done. THE PATH IS OURS: screw out of the rack, set on the hole and turned in by .8 of a turn with the fingers, then the driver.

Sizes from the wrist pictures, the lid taken as 100 mm (+-15 %): holes 82 apart, sunk 9.5 wide (.11 to .14 of the distance in the picture), rack 44 long, the screws stand 3 mm out of it. The driver is a usual one of its kind, 174 long, handle 36 thick.
Guesses that matter: M4 x .7 x 12 with a hex socket of 3.15 with the usual small countersink for a bit of 3.0, 2.4 deep (the pictures do not show the heads), .1 mm of play in the thread; the driver starts at 5 N, 180 turns a minute, stalls at .2 N m.
STAND-INS: box and lid are one and fixed (in the film the other hand holds the box), the three screws in it are fixed, the rack is fixed.
"""
import numpy as np

from engine.materials import loose

AT, HIGH, LID = .041, .044, .006
HOLE = np.array([AT, -AT])
RACK = np.array([-.030, -.120])
DRIVER = np.array([.165, -.050])                          # the bit's tip; the handle lies towards +y
SEAT = HIGH+.0022                                         # height of the shoulder in the sink
KB, KS = 2e11*8.78e-6/.010, 5e6                           # N/m: M4 over 10 mm; cast lid and shoulder (guess)

scene = dict(
    title='Put the screw from the green rack into the open corner hole of the grey box and drive it in until it is tight with the electric screwdriver; the driver runs when its bit is pressed down', task='last_screw_in_box', exposure=.7,
    metric_contacts=True,
    objects=[
        dict(name='screw', model='m4_screw', at=[RACK[0]+.015, RACK[1], .0233], quat=[1, 0, 0, 0], bearing=(.002, .0029, KB, KS, .15), thread_mu=.15, **loose('metal', .0021)),
        dict(name='driver', model=('pressure_driver', dict(flats=.003)), at=[*DRIVER.tolist(), .0182], quat=[-2**-.5, 0, 0, 2**-.5], mass=.30, friction=.45, roll=.0005,
             joints=dict(bit=dict(mass=.02, friction=.0002, damping=.00001, mu=.2, motor=dict(rpm=-180, trigger=5., stall=.2)))),
        dict(name='box', model='aluminium_box', at=[0, 0, .0002], thread_fixed=True),
        dict(name='rack', model='screw_rack', at=[*RACK.tolist(), .0002]),
        dict(name='table', model='screw_table', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.22, -.45, .38), target=(.05, -.02, .04), fov=45), dict(eye=(.42, -.38, .30), target=(.05, -.03, .05), fov=45)],
)


def success(r):
    R, p = r.frame('screw'); tip = r.points('driver/bit')
    high = p[2]-SEAT; off = float(np.linalg.norm(p[:2]-HOLE)); lean = float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))))
    away = float(np.linalg.norm(tip-p, axis=1).min())
    x = r.states[-50:, r.index('screw'), :3]; moves = float(np.ptp(x, axis=0).max())          # by place, not by speed: a tight screw may hum by some micrometres
    return dict(head_on_its_seat=bool(abs(high) < .0002), in_the_hole=bool(off < .0004), upright=bool(lean < 1.), still=bool(moves < .0001), driver_taken_off=bool(away > .008), high_mm=1e3*float(high), off_mm=1e3*off, lean_deg=lean, moves_mm=1e3*moves)
