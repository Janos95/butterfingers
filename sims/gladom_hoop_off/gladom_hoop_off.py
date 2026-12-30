"""Source: https://holoassist.github.io/ (dataset) | 7.3–42.7 s | Licence: CDLA-Permissive-2.0

Undo the two socket screws that hold the ring of a tray table's frame, and take the ring off. Recording: HoloAssist z166-sep-01-22-gladom_disassemble, 7.3 to 42.7 s (CDLA-Permissive-2.0), bare hands.

In the video the right hand sets a 4 mm hex key into the near screw and turns it out, the left hand steadies the leg beside it, then the same at the far screw; one hand lifts the ring off. The key is in the hand at the start, as in the video. Here one arm does it all, the frame
stands free on the desk.
Sizes from the pictures against the key, taken for a 4 mm one, +-8 %: legs 17, screw heads 10.5, rod of the ring 7. So M6 with button heads (ISO 7380). Threads are real ones. Socket 4.08, key 3.96 across flats, inside the norms.
Guesses: screws 10 long, so that 7 turns take them out (the hands take 13 s for the first one), tightened to 100 N, weights (frame 1.5 kg, ring 200 g), friction.
World: the desk's top is z = 0; the frame's middle is the origin.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose

RAIL, POST, HOOP, FLAT = .450, .480, .199, .0030         # as in models/tray_table.py
PITCH, PLAY = .001, .00015
BEARING = (FLAT, .0043, 4e8, 2e7, .15)                   # the head presses the flat place of the ring onto the rail: where, radius, springs of screw and stack, friction
TIGHT = 100.                                             # N
YAW = 14.                                                # the rail with the screws stands nearly along x
D = np.diag([1., -1, -1])                                # z down


def spin(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


PHASE = 360*(FLAT-PLAY/3**.5-TIGHT*(1/BEARING[2]+1/BEARING[3]))/PITCH % 360      # how far the screws are turned in, about their own axis against the bore's
F = spin(YAW)@D
SCREWS = {n: np.array([s*HOOP*np.cos(np.radians(YAW)), s*HOOP*np.sin(np.radians(YAW)), RAIL+FLAT+.0001]) for n, s in (('near', 1), ('far', -1))}
CORNER = YAW+PHASE                                       # a corner of their sockets points there, seen from above (degrees, and every 60)
KEY_AT, KEY_YAW = SCREWS['near']+[.035, -.030, .060], -150.
THREAD = dict(d=.006, pitch=PITCH)

scene = dict(
    title='Use the hex key to undo both screws that hold the white ring on the white frame, and take the ring off. The frame must stay standing.', task='gladom_hoop_off', exposure=.4, holding=.0039, metric_contacts=True,
    objects=[
        dict(name='frame', model='gladom_frame', at=[0, 0, RAIL+.0001], quat=mat_quat(F).tolist(), **loose('metal', 1.5)),
        dict(name='ring', model='gladom_ring', at=[0, 0, RAIL+.0001], yaw=YAW, **loose('metal', .20)),
        *[dict(name=f'screw_{n}', model='button_screw', at=p.tolist(), quat=mat_quat(F@spin(-PHASE)).tolist(), **{**loose('metal', .0035), 'roll': 1e-9}, thread_mu=.15, bearing=BEARING) for n, p in SCREWS.items()],
        dict(name='key', model='hex_key', at=KEY_AT.tolist(), yaw=KEY_YAW, **loose('metal', .012)),
        dict(name='desk', model='pale_desk', at=[0, 0, 0]),
        dict(name='room', model=('grey_room', dict(ground=-.74)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.45, -.75, .95), target=(0, 0, .40), fov=45), dict(eye=(.42, -.18, .62), target=(.18, .04, .46), fov=40)],
)


def success(r):
    ring = r.points('ring', 'frame')                     # z down, 0 is the rails' top, -30 mm the legs' ends
    lying = ring[:, 2].max()                             # its lowest point
    away = np.hypot(ring[:, 0], ring[:, 1]).min() > .25  # nothing of it over the frame any more
    out = {}
    for n in SCREWS:
        p = r.points(f'screw_{n}', 'frame')
        out[f'{n}_screw_out'] = not np.any((np.abs(np.abs(p[:, 0])-HOOP) < .0028) & (np.abs(p[:, 1]) < .0028) & (p[:, 2] > .0008) & (p[:, 2] < .0115))
    return dict(**out, ring_off=away or lying < -.031, frame_stands=np.degrees(np.arccos(np.clip(-r.frame('frame')[0][2, 2], -1, 1))) < 5,
                ring_low_mm=-1e3*lying)
