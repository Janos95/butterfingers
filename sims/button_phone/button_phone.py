"""Source: https://huggingface.co/datasets/RekaAI/RekaDaily-10k-raw (dataset) | 819–858 s | Licence: Apache-2.0

Put a button phone together with two hands: loudspeaker into its seat, display folded down over it, button mat into the front, front snapped onto the frame. built for hardness.

Film: RekaDaily-10k-raw 75580c8c, 819 to 858 s (Apache-2.0), a person at a phone bench. THE PATH IS OURS, with two Frankas.
Hidden, tried on a placed end state: with the loudspeaker 2 or 3.4 mm beside its seat the display lies only 1.6 to 1.8 degrees up and the front still snaps shut all round, so the fault is no longer seen; of two whole paths that left the loudspeaker where it lies one ended that way, in the other one end of the front stayed 2.6 mm open. This lives from two guesses: the seat is 1.0 mm deep and there is 1.5 mm of room over the display.
Guesses, by eye from the film: all sizes and heights, weights, the catches (four, 1.5 N each), the loudspeaker lying 3.4 mm beside its seat at the start.
Stand-ins: the frame is fixed on a grey rest with the board already in it (film: held in the left hand, the board is laid in first); the display turns on a plain hinge that stays where it is left (film: on its ribbon); the loudspeaker has no ribbon; the button mat is stiff, starts with its back up and is held in the front by two small sprung nubs (film: soft, held by a finger), with white marks for the digits; the screws are left out.
The Franka path passes as it is, with rests of 10 s, and sloppy (loudspeaker .5 mm, front .4 mm off; in one try also with the loudspeaker drawn to 2 mm beside its seat: it got pressed home by the display). Front 1.5 mm off lengthwise: does not shut. Button mat left out: refused. The glass over the display is dark and not see-through.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import MU, loose

HIGH = .0301                                             # the under side of the frame over the desk
FRAME, SEAT, LIP, TOP = np.array([0., 0., HIGH]), np.array([0., .0270, .0012]), .0010, .0070     # as BUTTONS in models/shaver_and_clock.py


def turn(axis, deg):
    a = np.radians(deg)/2
    return quat_mat(np.r_[np.asarray(axis, float)*np.sin(a), np.cos(a)])


Z = (0, 0, 1)
RF = turn(Z, -90)                                        # the end with the display points to the right
world = lambda p: FRAME+RF @ np.asarray(p, float)
OFF = (.0032, -.0012)                                    # the loudspeaker lies that far beside its seat
FRONT, MAT = np.array([.165, -.075, .0041]), np.array([.150, .070, .0064])      # both with their inner side up

snap = lambda n, k: dict(mass=.0002, stiffness=k, rest=-(n/k), damping=2., friction=0., mu=.15)      # n newton at rest
scene = dict(
    title='Put the button phone together. The round loudspeaker lies all the way down in its round seat in the frame; the display is folded down flat over it; the button mat sits from behind in the opening of the black front, its keys looking out; the front is snapped onto the frame all the way round without a gap, its window over the display. Then let go', task='button_phone', hands=2, head=[0, -.5, .6], exposure=.5, clearance=0.,
    objects=[
        dict(name='speaker', model='phone_speaker', at=(world([SEAT[0]+OFF[0], SEAT[1]+OFF[1], SEAT[2]+LIP+.0003])).tolist(), yaw=-90, **loose('plastic', .004)),
        dict(name='front', model='phone_faceplate', at=FRONT.tolist(), quat=mat_quat(RF @ turn((1, 0, 0), 180)).tolist(), **loose('plastic', .012), joints={f'nub_{i}': snap(.6, 2000.) for i in (0, 1)}),
        dict(name='buttons', model='phone_keypad', at=MAT.tolist(), quat=mat_quat(RF @ turn((1, 0, 0), 180)).tolist(), **loose('plastic', .009)),
        dict(name='frame', model='button_phone_frame', at=FRAME.tolist(), yaw=-90, mu=MU['plastic'],
             joints={'display': dict(mass=.007, friction=.0012, damping=.00002, mu=.3), **{f'catch_{i}': snap(1.5, 6000.) for i in range(4)}}),
        dict(name='desk', model='shaver_desk', at=[0, .30, 0], yaw=-90),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=2.2, y0=-2.2, y1=2.0, floor='planks', back='white', left='white')), at=[-.2, 0, -.74]),
    ],
    views=[dict(eye=(.10, -.42, .36), target=(.06, 0, .05), fov=45), dict(eye=(0, -1.5, .9), target=(0, 0, .1), fov=58)],
)


def success(r):
    lo = lambda n: ((lambda R, p: (RF.T @ R, RF.T @ (p-FRAME)))(*r.frame(n)))
    S, s = lo('speaker'); F, f = lo('front'); M, m = lo('buttons'); D, _ = lo('frame/display')
    corner = [f+F @ np.array([x, y, 0.]) for x in (-.023, .023) for y in (-.056, .056)]
    gap = [c[2]-TOP for c in corner]
    fold = np.degrees(np.arctan2(D[2, 1], D[1, 1]))
    return dict(speaker_in=np.linalg.norm(s[:2]-SEAT[:2]) < .0006 and abs(s[2]-SEAT[2]) < .0004 and S[2, 2] > .999, display_down=abs(fold) < 1.2,
                buttons_in=np.linalg.norm((F.T @ (m-f))[:2]-[0, -.0280]) < .0008 and abs((F.T @ (m-f))[2]+.0023) < .0006, front_shut=max(gap) < .0005 and np.linalg.norm(f[:2]) < .0008 and F[2, 2] > 0,
                let_go=min(np.linalg.norm(r.points(n, h), axis=1).min() for n in ('front', 'buttons', 'speaker', 'frame/display') for h in ('hand', 'hand2')) > .010,
                speaker_mm=1e3*(s[2]-SEAT[2]), fold_deg=fold, gap_mm=1e3*max(gap))
