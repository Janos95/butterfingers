"""Source: https://huggingface.co/datasets/lyl472324464/hook_cable_8pin/resolve/main/videos/observation.images.cam_high/chunk-000/file-000.mp4 | 0–19.9 s | Licence: Apache-2.0

A flat white network cable woven round a frame with eight pins: hook_cable_8pin (lyl472324464, Apache-2.0), episode 0, 0-19.9 s, the right arm alone.
Frame 260 x 200 mm of 20 mm profile, pins 8 mm thick and 28 mm high, all fitted to the picture from above by the profile's width (+-3 mm); the way of the cable and the sides are those of the film:
outside the corner pins, inside the middle ones, from the taped end at the lower right corner to the upper right one; the pin in the middle of the right side stays free.
STAND-IN: the flat cable (6 x 1.5 mm) is a round one of 3.2 mm; stiffness and friction are guesses. The plug weighs 15 g instead of about 4: the engine's jaws lose very light things.
It fails when one pin is passed on the wrong side or over its top, or when the cable slips off a pin after the plug is let go: nothing of that is in the wrist picture any more, and white cable on a bright rail hardly shows from outside."""
import numpy as np
from engine.materials import loose

MIDDLE = dict(bottom=((.139, .010), (0, -1)), left=((.010, .108), (-1, 0)), top=((.120, .190), (0, 1)))              # pin, and which way is out
CORNER = dict(lower_left=((.030, .011), (-1, -1)), upper_left=((.010, .188), (-1, 1)), upper_right=((.230, .190), (1, 1)))
TOP = .048                                               # of the pins, over the table
START, TURN = [.1181, -.0578, .0046], 158.2
# how the cable lies on the table before the hand comes: laid as in the first picture (its far loop lies outside of it, so the length, 70 cm, is a guess: the plug just gets beyond the last corner), then left alone until it was still
LINE = [[0.2422, -0.014, 0.0201], [0.2483, -0.0302, 0.0159], [0.2604, -0.0431, 0.0109], [0.2764, -0.0511, 0.0064], [0.2943, -0.0546, 0.0034], [0.3151, -0.0543, 0.002], [0.3367, -0.0515, 0.0016], [0.3581, -0.0476, 0.0016], [0.3794, -0.0436, 0.0016], [0.401, -0.0408, 0.0016], [0.4221, -0.0406, 0.0016], [0.4403, -0.0439, 0.0016], [0.457, -0.0519, 0.0016], [0.4705, -0.0644, 0.0016], [0.4791, -0.0807, 0.0016], [0.4814, -0.099, 0.0016], [0.4772, -0.1169, 0.0016], [0.4673, -0.1325, 0.0016], [0.4531, -0.1442, 0.0016], [0.4361, -0.1516, 0.0016], [0.4178, -0.1546, 0.0016], [0.3961, -0.1539, 0.0016], [0.3745, -0.1505, 0.0016], [0.3536, -0.1452, 0.0016], [0.333, -0.1387, 0.0016], [0.3127, -0.1318, 0.0016], [0.2937, -0.1246, 0.0016], [0.2769, -0.1176, 0.0016], [0.2596, -0.1108, 0.0016], [0.2423, -0.1042, 0.0016], [0.2249, -0.0979, 0.0016], [0.2074, -0.0917, 0.0016], [0.19, -0.0854, 0.0017], [0.1726, -0.0791, 0.0023], [0.1553, -0.0726, 0.0032]]

scene = dict(
    title='The white cable is taped to one corner of the metal frame. Take its loose plug and weave the cable clockwise (seen from above) round the frame: on the inner side of the first middle pin, the outer side of the corner pin, '
          'the inner side of the second middle pin, the outer side of the next corner pin, the inner side of the third middle pin, the outer side of the third corner pin. Lay the plug down beyond that corner and let go; the cable must stay on every pin.', task='cable_round_pins', exposure=.6,
    objects=[
        dict(name='plug', model='rj45_plug', at=START, yaw=TURN, **loose('plastic', .015)),
        dict(name='frame', model='pin_frame', at=[0, 0, 0], friction=.3),
        dict(name='bench', model='teal_worktable', at=[0, 0, 0])],
    cables=[dict(name='cable', radius=.0016, density=.028, EI=6e-5, friction=.4, step=.0062, rgb=(.90, .90, .87),
                 start=dict(to='world', at=[.243, .004, .0219], dir=[-.25, -1, 0]), end=dict(to='plug', at=[-.0215, 0, 0], dir=[-1, 0, 0]),
                 points=LINE)],
    views=[dict(eye=(.13, -.27, .44), target=(.13, .065, .0), fov=44), dict(wrist=1)])


def across(x, pin, out):
    """where the cable crosses the line through a pin: how far outwards (m, inwards is negative), and how high"""
    n = np.array(out, float); n /= np.linalg.norm(n); q = x[:, :2]-pin; side = q @ [-n[1], n[0]]; s = q @ n; hit = []
    for i in np.flatnonzero(side[:-1]*side[1:] < 0):
        w = side[i]/(side[i]-side[i+1]); a = s[i]+w*(s[i+1]-s[i])
        if abs(a) < .045: hit.append((a, x[i, 2]+w*(x[i+1, 2]-x[i, 2])))
    return hit


def success(r):
    x = r.nodes[-1, :, :3]; held = {}
    for name, sides, sign in (('inside_', MIDDLE, -1), ('outside_', CORNER, 1)):
        for k, (pin, out) in sides.items():
            h = across(x, pin, out); held[name+k] = bool(len(h) == 1 and h[0][0]*sign > 0 and h[0][1] < TOP)
    still = max(np.linalg.norm(y[:, :3]-x, axis=1).max() for y in r.nodes[-40::13]) < .002
    return dict(held, let_go=bool(np.linalg.norm(r.points('plug', 'hand'), axis=1).min() > .03), at_rest=bool(still))
