"""Source: https://archive.org/details/gov.ntis.ava20905vnb1 | 1330–1345.5 s | Licence: Public Domain

Food and Drug Administration, Hidden Danger: Oxygen Regulator Fires (2000).
Slide the yoke down, seat its two pins, support the gauge and turn the T-screw.
Assuming a 100 mm bottle shoulder, the post is about 20 mm across, dial 48 mm
and regulator about 170 mm end to end. Estimated 320 g aluminium assembly,
45 g steel key, 2 mm pins (projection), M12 x 1.75 thread with two turns left.
The upright bottle is fixed, cropped below the shoulder on a bench. Omit the
dangling chain. The robot first picks up the regulator with its dial facing up.
The clip ends with the gauge side still in the hand.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from engine.materials import loose
from engine.success import between
from tools.run import path

Z = .240


def rot(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


ROLL = rot('y', 1.1) @ rot('x', -90)
START = np.array([.00275, -.17, .0171])
X = Rotation.from_matrix(ROLL @ rot('y', 90)).as_quat().tolist()
scene = dict(task='oxygen_regulator', hands=2, metric_contacts=True,
    title='Pick up the regulator and lower it over the green bottle post. Seat both pins in the holes on the right, hold the gauge level with the right hand and tighten the left T-screw clockwise as viewed from the left (about two turns) until it bears against the post.',
    objects=[
        dict(name='regulator', model='oxygen_yoke', at=START.tolist(), quat=X, **loose('metal', .320)),
        dict(name='screw', model='oxygen_key', at=(START + ROLL @ [-.05025, 0, 0]).tolist(), quat=X,
             mass=.045, friction=.4, roll=1e-9, thread_mu=.15),
        dict(name='bottle', model='oxygen_bottle', at=[0, 0, Z]),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0])],
    views=[dict(eye=(-.070, -.730, .525), target=(.023, -.045, .105), fov=38),
           dict(eye=(.065, -.18, .52), target=(0, 0, .247), fov=38)])


def success(r):
    A, p = r.frame('regulator')
    B, q = r.frame('screw')
    pins = p + np.array([[.006, y, .008] for y in (-.004, .004)]) @ A.T
    err = np.linalg.norm(pins[:, 1:] - [[-.004, Z-.006], [.004, Z-.006]], axis=1).max()
    tip = q + .03675*B[:, 2]
    advance = (q-p) @ A[:, 2] + .05025
    return dict(pins_seated=err < .0011 and np.all(pins[:, 0] < .0085) and abs(p[0]) < .0005,
                level=A[0, 2] > np.cos(np.radians(4)) and -A[2, 0] > np.cos(np.radians(5)),
                tightened=abs(tip[0]+.010) < .00015 and advance > .0032 and np.linalg.norm(tip[1:]-[0, Z]) < .002,
                supported=between(r, 'regulator', r.states[-1]), steady=r.speed('regulator') < .01,
                tilt_deg=np.degrees(np.arccos(np.clip(-A[2, 0], -1, 1))),
                pin_error_mm=1000*err, tip_gap_mm=-1000*(tip[0]+.010), advance_mm=1000*advance)


def demo():
    right, left = [], []
    R = rot('z', -48) @ rot('y', 90)
    L = rot('y', -90) @ np.diag([-1, -1, 1])
    pick = rot('z', 48) @ L
    # Approach from above the dial, then roll the yoke upright as it rises.
    for t, z, lift, roll, pitch, open_grip in [
            (0, .120, 0, -90, 1.1, True),
            (.85, 0, 0, -90, 1.1, True),
            (1.12, 0, 0, -90, 1.1, True),
            (1.48, 0, 0, -90, 1.1, False),
            (1.70, 0, 0, -90, 1.1, False),
            (2.67, 0, .175, -90, 1.1, False),
            (3.75, 0, .29525-START[2], 0, 0, False)]:
        turn = rot('y', pitch) @ rot('x', roll)
        p = START + [0, 0, z+lift]
        right.append((t, p+turn @ [.095, 0, 0], turn @ R, .049 if open_grip else .022))
        left.append((t, p+turn @ [-.056, 0, 0], turn @ pick, .030 if open_grip else .005))

    def move(t, x, z, deg=0, g=.005, a=0, away=0):
        right.append((t, [x+.095, 0, Z+z+.00025], R, .022))
        turn = rot('x', deg) @ rot('z', a) @ L
        left.append((t, [x-(.056 if a else .05925)+feed, 0, Z+z+.00025]+turn[:, 2]*away, turn, g))

    feed = 0
    move(4.95, .00275, .055, a=48)
    move(5.85, .00275, 0, a=48)
    move(6.15, .00275, 0, a=48)
    move(6.45, 0, 0, a=48)
    move(6.72, 0, 0, a=48)
    # Let go of the crossbar and regrip along the screw axis.
    move(7.22, 0, 0, g=.050, a=48)
    move(7.62, 0, 0, g=.050, a=48, away=.045)
    move(8.42, 0, 0, g=.050, away=.045)
    move(8.82, 0, 0, g=.050)
    move(9.32, 0, 0)
    t = 9.55
    for i in range(4):
        move(t, 0, 0)
        for j in range(1, 7):
            feed = .000875*(i+j/6)
            move(t+j*.30, 0, 0, 30*j)
        t += 2.05
        move(t, 0, 0, 180)
        if i < 3:
            move(t+.50, 0, 0, 180, .050)
            move(t+.68, 0, 0, 180, .050)
            move(t+1.48, 0, 0, 90, .050)
            move(t+2.28, 0, 0, 0, .050)
            move(t+2.48, 0, 0, 0, .050)
            move(t+2.98, 0, 0)
            t += 3.25
    move(t+.65, 0, 0, 180)
    return np.concatenate([path(right, .045), path(left, .045)], axis=1)
