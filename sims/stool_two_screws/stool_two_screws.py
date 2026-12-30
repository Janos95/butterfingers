"""Source: https://holoassist.github.io/ (dataset) | 7–43.5 s | Licence: CDLA-Permissive-2.0

Undo screws of a stool that lies upside down: the cross of each screw is at the bottom of a white sleeve.

Recording: HoloAssist (CDLA-Permissive-2.0), z041-june-24-22-marius_disassemble, 7 to 43.5 s. The person undoes all four, the driver in the hand
from the start; here it begins as at 25 s, with two of them done (they are taken out, their sleeves are empty) and the driver over the desk.

Sizes: in the film the disc is to the screws' circle and the tubes as 300 mm to 105 mm and 18 mm (+-5 %; the seat's 300 mm are assumed). Guesses: M6 x 1 with 5 mm in the post, so about four turns to come free; sleeve
16 mm deep and 12.4 mm wide; the driver's length (198 mm); weights; friction .15 in the thread. The cross has .1 mm play on each side of a blade (H3 shape). The path is ours.
STAND-IN: stool and sleeves stand fast (in the film the other hand holds a leg); the screws are not tightened, they turn from the start against friction alone.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

RING, POST, CUP, SCREW = .105, .014, .003, .008
YAW = 0.                                                 # the legs along x and y
A = np.radians(YAW+45)
DOWN = np.array([[np.cos(A), np.sin(A), 0], [np.sin(A), -np.cos(A), 0], [0, 0, -1.]])         # the seat's frame, z down; the screws have the same
SPOTS = [np.array([RING*np.cos(np.radians(YAW+a)), RING*np.sin(np.radians(YAW+a))]) for a in (0, 90, 180, 270)]
LEFT = (0, 3)                                            # the screws that are still in
HOLD = .165                                              # the driver's tip so far below the finger tips
START = (.165, -.165, .330)                              # between two legs: they are taller than the hand is high
Q = [float(v) for v in mat_quat(DOWN)]
thread = dict(d=.006, pitch=.001)

scene = dict(
    title='The stool lies upside down, two of its four screws are already out. With the screwdriver in the hand undo the other two, at the bottom of their white sleeves, until both are free of their threads', task='stool_two_screws', exposure=1.2, holding=.0278,
    metric_contacts=True, clearance=.1, physics=dict(substeps=20, iterations=16, relax=4),       # a screw of 4 g between the arm and the stool: with the usual rounds a knock of the driver at 10 cm/s drove it 1 to 3 mm through its thread, once right through
    objects=[
        dict(name='stool', model='stool', at=[0, 0, .0001], quat=Q, thread_fixed=True),
        dict(name='driver', model='stool_cross_driver', at=[START[0], START[1], START[2]-HOLD], quat=Q, **loose('rubber', .095)),
        *[dict(name=f'sleeve{i}', model='stool_sleeve', at=[*p.tolist(), POST+.00015]) for i, p in enumerate(SPOTS)],
        *[dict(name=f'screw{i}', model='flat_stool_screw', at=[*p.tolist(), POST+CUP+.0001], quat=Q, thread_mu=.15, **loose('metal', .004)) for i, p in enumerate(SPOTS) if i in LEFT],
        dict(name='desk', model='grey_desk', at=[0, -.33, 0]),
        dict(name='room', model='toothbrush_white_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.55, -.60, .60), target=(.05, -.03, .08), fov=45), dict(eye=(-.45, -.55, .60), target=(.05, -.03, .08), fov=45)],
)


def success(r):
    out = {}
    for i in LEFT:
        q = r.track(f'screw{i}')
        up = 1e3*(q[:, 2]-POST-CUP-.0001)                # how far it stands higher than at the start. Past 3.6 the last ridge lets go; then it lies on the thread's beginning, up to one pitch lower. Screwed in again it sinks further
        out[i] = up[-1], up.max() > 3.6 and up[-1] > 2.6
    return dict(both_free=all(b for _, b in out.values()), **{f'screw{i}_mm': float(a) for i, (a, _) in out.items()})
