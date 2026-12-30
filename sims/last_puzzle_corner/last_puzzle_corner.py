"""Source: https://rh20t.github.io/ (dataset) | 0.1–31 s | Licence: CC BY-SA 4.0

RH20T cfg1 ep 430 task 69 scene 4, 0.1–31 s (CC BY-SA 4.0).
0851 view: 250 px board side, 100 px block and ~52 px body of corner piece.
Assume 80 mm block. 0878 shows notch opposite straight edge and one round lug.
Opening and undercuts reconstructed, thickness and kerf guessed. Original floral
print instead of video artwork. Assembled neighbours treated as one loose tray.
A 3 mm plywood piece, 0.30 mm kerf to either side and a 65 mm block are
estimates. The 6 mm lug and recess require the piece to drop in from above.

The RH20T path uses the logged 10 Hz tool poses and widths on a free Franka
hand, rotated in plan from the pickup-to-placement direction, with the
grasp at 11 s registered to the block. TCP offset and axis are estimates.
By 10.1 s the piece shifts 3 mm. At 11.9 s the fingers close to 24.7 mm
but leave it on the block. The Franka path is ours. It grips across the two
straight edges, turns 24 degrees and presses the corner flat after release.
Without that press a ten-second pause left one edge high by about 3 mm.
"""
import numpy as np
from engine.materials import loose

scene = dict(
    task='last_puzzle_corner', clearance=.30, exposure=.35,
    title='Fit the last piece from the block into the puzzle so the picture lies flat and complete. Let go and move the hand away.',
    objects=[dict(name='piece', model='last_piece', at=[-.139, .035, .0651], yaw=-15, **loose('wood', .0025)),
             dict(name='block', model='puzzle_block', at=[-.139, .009, .00005], yaw=4, **loose('wood', .27)),
             dict(name='puzzle', model='corner_puzzle', at=[.075, 0, .00005], yaw=-39, **loose('wood', .145)),
             dict(name='bench', model='work_table', at=[0, 0, 0]),
             dict(name='room', model=('loft', dict(x0=-2., x1=2., y0=-2., y1=1.)), at=[0, 0, -.74])],
    views=[dict(eye=(-.048, -.265, .607), target=(-.004, 0, .018), fov=43),
           dict(eye=(.31, -.35, .314), target=(0, 0, .023), fov=52)])


def success(r):
    R, t = r.frame('piece')
    # Corresponding outer corners constrain in-plane rotation and translation.
    q = np.array([[x, y, 0] for x in (-.020, .020) for y in (-.016, .016)])
    err = r.local(q @ R.T+t, 'puzzle')-q-[.060, -.064, .003]
    return dict(fitted=np.linalg.norm(err[:, :2], axis=1).max() < .00065,
                flush=abs(err[:, 2]).max() < .0006, face_up=r.tilt('puzzle') < 10,
                still=r.speed('piece') < .015, released=np.linalg.norm(r.points('piece', 'hand'), axis=1).min() > .04)
