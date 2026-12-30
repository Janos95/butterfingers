"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0396/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13149.560,13226.480 | 13149.560–13226.480 s | Licence: CC BY 4.0

Two white toothbrushes from the pale stone into two clear glasses in front of a mirror.
Recording: hifi4_put_the_toothbrush_into_the_cup__0396_244, right hand, 20.3 to 38 s.
One hand does both: it takes the first brush in the middle of its handle, turns it upright on the way, holds it over the left glass and lets it drop the last centimetres; then the second one into the
right glass, past the first, which leans out of its glass towards the mirror.
The first brush lies with its tufts down, the second on its back.
Measured in 13 wrist frames together (100 clicks, 1.3 px), with the camera fitted to the film itself: glasses 86 mm wide and 95 mm high (1 and 3 mm), their middles 110 mm apart, the right one touching the
splash; the two mirrors, 139 degrees between them, their glass from 143 mm to 1.16 m over the stone, 28 mm behind the front of the frame; the seam of the two stones; bottle, cup, soap, cloths and stack
(5 to 15 mm).
The brushes: 190 to 210 mm long in three views, here 195; the handle 9 to 10 mm wide where it is held (jaws 11.8 and 10.7 mm apart, turned 15 degrees against it); 65 mm apart.
The mirrors in the room are real ones: arm, brushes and stone are seen twice.
Only clear things have no mirror image yet (the needs file says more).
Guessed: wall (2.6 mm) and bottom (16 mm) of the glasses, all weights, the thickness of the handles, the wall behind the person and what stands there.
Left out: the person, the camera stand at the basin,
a third mirror beyond the basin, a black thing beside the small white box, rolls of cloth below the stone's left end.
Path: the recorded one, with the hand pushed 16 mm forward along its fingers (the soft tips of the glove reach further than our jaws), the jaws closed by 3 to 4 mm more, and moved by up to 2.5 cm at the
glasses, because a stiff grip holds the brush at another angle.
Checked with the Franka: three replays, 10 s of rest at ten moments, 30 of 32 with the hand up to 3 mm off.
Let go half a second early with the hand up to 25 mm aside: 1 of 8 falls in.
"""
import numpy as np

from engine.materials import loose

JOINT, TURN = (-.332, .285), 14.5                        # the corner of the splash under the joint of the two mirrors, and the direction of the long one
LENGTH, RIM, INSIDE = .195, .0950, .0402                 # of a brush; height of the glasses and their inner radius


def lying(tip, turn, roll, z):
    """A brush on the stone: where its head ends, the way from the butt to the head, and its roll (0: tufts down)."""
    a, b = np.radians(turn)/2, np.radians(roll)/2
    p = np.array(tip)-LENGTH/2*np.array([np.cos(2*a), np.sin(2*a)])
    return dict(at=[*p.round(4).tolist(), z], quat=[float(np.cos(a)*np.sin(b)), float(np.sin(a)*np.sin(b)), float(np.sin(a)*np.cos(b)), float(np.cos(a)*np.cos(b))])


scene = dict(
    title='Put the two white toothbrushes from the light stone top into the two glasses, one in each glass',
    task='hifi4_put_the_toothbrush_into_the_cup__0396_244', exposure=.6,
    objects=[
        dict(name='brush_a', model='white_brush', **lying((-.055, .053), 189, 0, .0043), **loose('plastic', .012)),
        # on its back, the tufts up: it lies on its head and its butt
        dict(name='brush_b', model='white_brush', at=[.0593, .0059, .0077], quat=[-.0915, .9955, -.0024, -.0237], **loose('plastic', .012)),
        dict(name='glass_l', model='clear_glass', at=[-.2480, .2380, .0002], **loose('glass', .30)),
        dict(name='glass_r', model='clear_glass', at=[-.1490, .2845, .0002], yaw=5, **loose('glass', .30)),
        dict(name='cup', model='white_paper_cup', at=[-.3990, .1060, .0002], yaw=40, **loose('plastic', .015)),
        dict(name='soap', model='small_soap', at=[-.2080, .0830, .0002], yaw=-37, **loose('plastic', .035)),
        dict(name='cloths', model='two_cloths', at=[-.4640, -.0880, .0002], yaw=TURN),
        dict(name='carton', model='small_white_box', at=[-.4080, -.1960, .0002], yaw=68),
        dict(name='stack', model='towel_stack', at=[.1000, .2880, .0002], yaw=9),
        dict(name='bathroom', model='bath_corner', at=[*JOINT, 0], yaw=TURN),
    ],
    views=[dict(eye=(.34, -.42, .55), target=(-.12, .16, .05), fov=52), dict(eye=(-.42, -.40, .42), target=(-.12, .18, .05), fov=52)],
)


REACH = .016                                             # m; the glove's soft tips reach so much further along the fingers than our jaws
# seconds of the recording; how far the hand is moved there (m), and by how much the jaws close further than the soft ones of the glove did
MOVED = np.array([(20.3, 0, 0, 0, 0), (21.8, 0, 0, 0, 0), (22.05, 0, 0, 0, -.0042), (22.8, 0, 0, 0, -.0042), (25.0, -.020, .006, .010, -.0042), (26.3, -.020, .006, .010, -.0042), (26.5, -.020, .006, .010, 0), (26.9, -.020, .006, .010, 0),
                  (28.2, 0, 0, 0, 0), (29.6, 0, 0, 0, 0), (30.6, 0, 0, -.0035, 0), (31.0, 0, 0, -.0035, 0), (31.3, 0, 0, -.0035, -.0030), (31.5, 0, 0, -.0035, -.0030), (32.0, 0, 0, 0, -.0030), (34.2, -.012, .008, .010, -.0030), (35.5, -.012, .008, .010, -.0030), (35.7, -.012, .008, .010, 0), (36.1, -.012, .008, .010, 0), (37.2, 0, 0, 0, 0), (38.0, 0, 0, 0, 0)])


def demo():
    """The recorded path from 20.3 to 38 s, the hand pushed forward along its fingers and moved a little at the glasses."""
    from engine.compile import quat_mat
    from tools.run import SIMS
    z = np.load(SIMS/'two_toothbrushes_in_glasses/two_toothbrushes_in_glasses.npz')
    keep = (z['source_t'] >= 20.3) & (z['source_t'] <= 38.)
    t, g = z['source_t'][keep], z['source_goals'][keep].astype(float)
    g[:, 0, :3] -= REACH*np.array([quat_mat(q)[:, 2] for q in g[:, 0, 3:7]])
    g[:, 0, :3] += np.stack([np.interp(t, MOVED[:, 0], m) for m in MOVED[:, 1:4].T], 1)
    g[:, 0, 7] += np.interp(t, MOVED[:, 0], MOVED[:, 4])
    return g


def success(r):
    out, home = {}, {}
    for b in ('brush_a', 'brush_b'):
        for g in ('glass_l', 'glass_r'):                 # its lowest end stands inside this glass, well under the rim, and all of it that is lower than the rim is inside
            p = r.points(b, g)
            low = p[p[:, 2] < RIM-.004]
            if len(low) and low[:, 2].min() < .040 and np.hypot(low[:, 0], low[:, 1]).max() < INSIDE+.001:
                home[b] = g
    stands = all(r.tilt(n) < 8 and abs(r.track(n)[-1][2]-r.track(n)[0][2]) < .004 for n in ('glass_l', 'glass_r', 'cup'))
    away = lambda n: np.linalg.norm(r.track(n)[-1]-r.track(n)[0])
    free = min(np.linalg.norm(r.points(b)-r.frame('hand')[1], axis=1).min() for b in ('brush_a', 'brush_b'))
    return dict(first_in='brush_a' in home, second_in='brush_b' in home, one_in_each=len(set(home.values())) == 2, all_stand=stands, others_stay=max(away('cup'), away('soap')) < .06,
                still=max(r.speed('brush_a'), r.speed('brush_b')) < .03, released=free > .03)
