"""Source: https://huggingface.co/datasets/TacVerse/xtac-umi-g1-place-washer-onto-stud (dataset) | 0.1–51.2 s | Licence: CC BY-SA 4.0

Put six washers onto two bolts that stand loose on their heads.

Recording: TacVerse xtac-umi-g1-place-washer-onto-stud, episode 107, 0.1-51.2 s (CC BY-SA 4.0). A person with a held gripper takes four small and two big washers one after the other from a white table and drops
each over the bolt it fits.
Measured by one fit of the head camera (its published lens) to the places where the recorded gripper took the washers and let them go (2 pixels, 2 mm): washers 36 to 39 and 18 to 20 mm wide, holes 23 to 25 and
about 10; heads 34 and 18 mm over the corners, bolts 71 and 57 mm tall. That is M20 x 60 and M10 x 50 with plain washers ISO 7089, so their standard sizes are taken: washers 37 x 21 x 3 and 20 x 10.5 x 2, threads
19.8 and 9.85 mm outside. Play .65 and .4 mm all round. The jaws' readings have the same ratio, .232 to .127. Places from the fit, +-3 mm.
The threads are painted on, the shanks are smooth. Guesses: friction, room. The path is ours.
"""
import numpy as np

from engine.materials import loose

BIG, SMALL = (-.046, .071), (.057, .082)
ORDER = ['ring_3', 'ring_4', 'ring_5', 'ring_6', 'ring_1', 'ring_2']      # as in the video


def bolt(name, at, d, long, wide, head, yaw):
    kg = 7.85e3*(np.pi/4*d*d*.90*long+.866*wide*wide*head)          # .90: the thread's grooves
    return dict(name=name, model=('washer_bolt', dict(d=d, long=long, wide=wide, head=head)), at=[*at, .0001], yaw=yaw, **loose('metal', round(float(kg), 4)))


def ring(name, at, hole, wide, t):
    return dict(name=name, model=('flat_washer', dict(hole=hole, wide=wide, t=t)), at=[*at, .0001], **loose('metal', round(float(7.85e3*np.pi/4*(wide**2-hole**2)*t), 5)))


scene = dict(
    title='Put the six washers onto the two standing bolts: the two big ones onto the big bolt, the four small ones onto the small bolt, and leave both bolts standing',
    task='washers_on_bolts',
    objects=[
        bolt('big_bolt', BIG, .0198, .060, .030, .0125, 12.), bolt('small_bolt', SMALL, .00985, .050, .0165, .0064, 40.),
        *[ring(f'ring_{i+1}', p, .0211, .037, .003) for i, p in enumerate(((-.055, -.083), (-.085, .012)))],
        *[ring(f'ring_{i+3}', p, .0106, .020, .002) for i, p in enumerate(((.055, -.054), (.054, -.011), (.006, -.004), (-.006, -.074)))],
    dict(name='table', model=('washer_bench', dict(size=(1.4, 1.))), at=[0.342, 0.424, 0], yaw=11.),
    dict(name='room', model=('loft', dict(x0=-2.6, x1=2., y0=-2., y1=2.4, floor='grey', back='white', left='white')), at=[0, 0, -.74])],
    views=[dict(eye=(.05, .50, .40), target=(0, 0, .02), fov=42)])
ORDER = ['ring_6', 'ring_4', 'ring_3', 'ring_5', 'ring_2', 'ring_1']


def on(r, ring, bolt, i=-1):
    """Is the ring threaded onto this bolt: the bolt's axis runs through its hole, between head and tip."""
    m = next(o for o in scene['objects'] if o['name'] == bolt)['model'][1]
    p = r.points(ring, bolt, i)                          # the ring as the bolt sees it
    c = p.mean(0)
    return bool(np.hypot(c[0], c[1]) < m['d']/2 and c[2] > m['head'] and p[:, 2].max() < m['head']+m['long'] and np.hypot(p[:, 0], p[:, 1]).min() > .8*m['d']/2)


def success(r):
    big, small = [on(r, f'ring_{i}', 'big_bolt') for i in (1, 2)], [on(r, f'ring_{i}', 'small_bolt') for i in (3, 4, 5, 6)]
    loose_ones = ('big_bolt', 'small_bolt', *(f'ring_{i}' for i in range(1, 7)))
    return dict(big_washers_on=all(big), small_washers_on=all(small), bolts_stand=r.tilt('big_bolt') < 5 and r.tilt('small_bolt') < 5, still=max(r.speed(n) for n in loose_ones) < .03,
                released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in loose_ones) > .01, on_big=float(sum(big)), on_small=float(sum(small)))
