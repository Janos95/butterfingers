"""Source: https://holoassist.github.io/ (dataset) | 119–159 s, 120–132 s, 109–143 s | Licence: CDLA-Permissive-2.0

Fit the last memory module of a computer: from the mat into the free slot beside three others, notch over the key, down at both ends until both white latches are shut.

Recording: HoloAssist (CDLA-Permissive-2.0), some 60 videos of this; mainly R159-3Oct-RAM 119-159 s, R160-3Oct-RAM 120-132 s, R132-26Aug-RAM 109-143 s: an HP desktop computer on its side in a wooden tray with a rubber mat.
Sizes: DDR4 module and slot by their standard (133.35 x 31.25 x 1.3 mm, notch 4.2 mm beside the middle, slots 9.5 mm apart), play .15 mm a side: a guess. The computer from the pictures, +-10 %, with the cable routes, print and off-camera details inferred.
The path is ours. STAND-IN: the module leans on the edge of the side cover (in the film it lies flat on the mat, where these jaws cannot get under it); the contacts do not grip: only the latches need force, about 1 N each; they stay by friction.
"""
import numpy as np

from engine.materials import MU, loose

UP = .0118                                               # top of the main board over the mat
SEAT, KEY, LEAN = .0032, .0042, np.radians(13)
_s, _c = np.sin(LEAN/2), np.cos(LEAN/2)

# The module leans back by 13 degrees, label to the computer. Its long axis (own +y) points to -x of the room.
_q = np.array([_s*np.sqrt(.5), -_s*np.sqrt(.5), _c*np.sqrt(.5), _c*np.sqrt(.5)])       # turn by 90 degrees about z, then lean about the room's x

scene = dict(
    title='Fit the loose green memory module into the free slot beside the other three. At the end it sits as deep as they do along its whole length, and the white latches at both ends of its slot are shut.', task='holo_ram', exposure=.8, clearance=.15,
    objects=[
        dict(name='module', model='workstation_memory_module', at=[.02, -.3131, .0002], quat=_q.tolist(), **loose('plastic', .022)),
        dict(name='computer', model='memory_workstation', at=[0, 0, UP], joints={k: dict(mass=.004, friction=.009, damping=.0002, mu=.25) for k in ('latch_a', 'latch_b')}),
        dict(name='mat', model='memory_tray', at=[0, 0, 0], friction=MU['rubber']),
        dict(name='room', model='workstation_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.15, -.55, .90), target=(.02, -.14, .03), fov=42), dict(eye=(.30, -.10, .45), target=(0, 0, .03), fov=35)],
)


def success(r):
    p = r.points('module', 'computer')
    low = [p[abs(p[:, 1]-s*.0667) < .004][:, 2].min()-SEAT if (abs(p[:, 1]-s*.0667) < .004).any() else 1. for s in (-1, 1)]
    at = r.local(r.track('module')[-1][:3], 'computer')
    a, b = r.angle('computer/latch_a'), r.angle('computer/latch_b')
    away = np.linalg.norm(r.points('module', 'hand'), axis=1).min()
    return dict(in_slot=abs(at[0]) < .0006 and abs(at[1]) < .001, deep_at_both_ends=max(low) < .0005 and min(low) > -.0005, latches_shut=max(a, b) < 6., still=r.speed('module') < .02, let_go=away > .02,
                x_mm=1e3*at[0], y_mm=1e3*at[1], low_a_mm=1e3*low[0], low_b_mm=1e3*low[1], latch_a_deg=a, latch_b_deg=b)
