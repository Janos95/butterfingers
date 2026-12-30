"""Source: https://holoassist.github.io/ (dataset) | 66.5–73.6 s | Licence: CDLA-Permissive-2.0

Lay the thin steel ring onto the frame of a side table (IKEA Gladom), its two screw holes above those of the bars.
Recording: HoloAssist (CDLA-Permissive-2.0), video z122-aug-09-22-gladom_assemble, 66.5 to 73.6 s: the person takes the ring beside the frame, lays it on the crossed bars inside the four leg ends and turns it until
the holes meet; then the screws go in (not part of the task).

Stand-ins: none known (the clear studs are hard here).
Sizes: outside of the legs 445 mm, height 53 cm (the maker's), tube 16 mm, ring rod 7.2 mm, flat places 12 mm wide, holes 6 mm in the ring and 5 mm in the bars, 23 mm inside the leg's axis, studs 19 mm further in,
all read from the video against the frame, to about 5 to 8 %. So the ring can lie up to 9 mm off to either side before it meets a leg or a stud, but the screws want 3 mm.
Guesses: weights (frame 1.5 kg, ring 330 g of steel, tray 1 kg), friction, where the tray lies, the room.

THE PATH IS OURS. The person holds the ring level with thumb and finger; between flat stiff jaws a round rod rolls and the ring hangs down. So it starts hanging (as it does at 67.5 s when it is picked up), its lower
edge is stood on the two far bars and it is laid down like a lid. The hand holds it halfway between two legs (in the video 35 to 45 degrees from the near hole).
Checked in the engine of 28 December (tight contacts; the first path pushed the frame 3 mm there and was replaced): path 2 of 2 and with 10 s of rest between moves, hand 1 to 3 mm off 12 of 12, 5 mm off 0 of 4,
nothing 0, 25 mm off 0 of 4; 1.16 of real time.
"""
import numpy as np

from engine.materials import loose

R, BAR, TUBE, ROD = .1915, .487, .008, .0036             # as in models/table_frame_and_fittings.py
HELD = np.radians(45.)                                   # where on the ring the hand holds it, from its flat place
START = np.load(__file__[:-3]+'.npz')['initial_hand'] if __import__('os').path.exists(__file__[:-3]+'.npz') else None


def hanging(hand):
    """The ring's pose when it hangs from a hand whose jaws close along the hand's x."""
    from engine.compile import mat_quat, quat_mat
    H = quat_mat(np.asarray(hand[3:7], float)/np.linalg.norm(hand[3:7]))
    n = H[:, 0]; up = np.array([0, 0, 1.]); n = n-up*(n @ up); n /= np.linalg.norm(n)          # the ring's plane stands across the jaws
    # ring frame: radial direction of the held place points up, its axis against the way it will be laid down
    side = np.cross(up, n)                               # tangent at the held place
    rad, tan = np.array([np.cos(HELD), np.sin(HELD), 0]), np.array([-np.sin(HELD), np.cos(HELD), 0])
    M = np.outer(up, rad)+np.outer(side, tan)+np.outer(np.cross(up, side), [0, 0, 1])
    return dict(at=(np.asarray(hand[:3], float)-R*up).tolist(), quat=mat_quat(M).tolist())


scene = dict(
    title='Lay the white ring flat onto the two crossed bars on top of the white table frame, inside the four leg ends, so that the two screw holes of the ring lie exactly above the two screw holes in the bar, and let go of it',
    task='ring_on_table_frame', exposure=1.3, floor=-.74, holding=2*ROD,
    objects=[
        dict(name='ring', model='white_ring', **(hanging(START) if START is not None else dict(at=[0, 0, .8])), **loose('metal', .33)),
        dict(name='frame', model='side_table_frame', at=[0, 0, .0001], **loose('metal', 1.5)),
        dict(name='tray', model='table_tray', at=[.28, -.32, .0001], **loose('metal', 1.0)),
        dict(name='table', model='table_round', at=[0, -.05, 0]),
        dict(name='room', model='round_table_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.75, -.75, 1.15), target=(0, 0, .5), fov=45), dict(eye=(-.6, -.6, 1.0), target=(0, 0, .5), fov=45)],
)


def success(r):
    M, o = r.frame('ring')
    q = r.local(np.array([[R, 0, 0], [-R, 0, 0]]) @ M.T+o, 'frame')
    q = q[np.argsort(q[:, 0])]                           # the ring's holes, seen from the frame
    off = np.linalg.norm(q[:, :2]-[[-R, 0], [R, 0]], axis=1)
    high = q[:, 2]-(BAR+TUBE+ROD)
    # on a stud or a leg's end it would lie 3 mm and more higher; 3 mm off the holes still cover each other by half and the screw pulls the ring the rest of the way
    return dict(holes_meet=off.max() < .003, lies_on_bars=np.abs(high).max() < .0025 and r.tilt('frame') < 2, still=r.speed('ring') < .03, released=np.linalg.norm(r.points('ring', 'hand'), axis=1).min() > .02,
                off_mm=1e3*off.max(), high_mm=1e3*high[np.abs(high).argmax()])
