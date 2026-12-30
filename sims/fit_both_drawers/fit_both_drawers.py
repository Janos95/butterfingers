"""Source: https://huggingface.co/datasets/IPEC-COMMUNITY/furniture_bench_dataset_lerobot (dataset) | 9.6–40 s | Licence: Apache-2.0 + MIT

Two printed drawers go into their box, each onto its pair of rails. FurnitureBench episode 4556, 9.6 to 40 s (Hugging Face IPEC-COMMUNITY/furniture_bench_dataset_lerobot, Apache-2.0),
a Franka at the same table; the parts are the makers' own meshes (MIT, models/furniture_bench/LICENSE).

The film: drawer 58-62 is gripped by one side wall, turned by 90 degrees, slid into the lower slot and pushed home by its front with open jaws; drawer 53-57 then the same way into the upper slot.
Measured: places of box, drawers and rails from the printed tags in both films and the recorded hand, adjusted together (left over: about one pixel of the 224; the front film with the outlines drawn in fits).
The table's top is 14.8 mm below the arm's foot. Sizes are the meshes': drawer 102.8 x 82.5 x 42.8 mm in an opening of 105, 1.1 mm of play a side; the groove (r 3.8) has about .2 mm of height
over the box's half-round rail (r 3.75, its ends rounded). Weights: the makers' slicer, 152 g and 59 g. Behind the groove the drawer's wall is .7 mm thick, else 3.75 to 4.5; the jaws never hold it there.
Both slots are the same, 45 mm apart, and so are both drawers: either may go into either.
The path: the recorded grips, turns and pushes, 5 mm further along the fingers (theirs reach that much beyond ours), but each drawer goes onto its rails on our own way: level, straight, 38 mm deep, let go.
With the recorded one the first drawer goes in as in the film if nothing is half a millimetre off; the second is let go only 12 mm deep and tips. The pushes go 3 mm further than recorded, and the second
is the first one again, 45 mm higher.
Guesses: the room but for the green cloth, the light, friction of printed plastic (that of all plastic here).
"""
import numpy as np

from engine.materials import loose

scene = dict(
    title='Slide both drawers all the way into the white box, one above the other, with their knobs facing out', task='fit_both_drawers', exposure=1.5, clearance=1.1,
    objects=[
        dict(name='bench', model='black_bench', at=[0, 0, 0]),
        dict(name='front_rail', model=('wide_rail', dict(length=.41)), at=[.661, -.02, 0], yaw=90),
        dict(name='right_rail', model=('wide_rail', dict(length=.15)), at=[.5752, .1555, 0]),
        dict(name='left_rail', model=('wide_rail', dict(length=.15)), at=[.5752, -.215, 0]),
        dict(name='box', model='furniture_drawer_box', at=[.5936, .0955, .0001], yaw=179.3, **loose('plastic', .152)),
        dict(name='drawer1', model=('furniture_drawer', dict(tags=(58, 59, 60, 61, 62))), at=[.5525, -.1349, .0001], yaw=78.1, **loose('plastic', .0594)),
        dict(name='drawer2', model='furniture_drawer', at=[.4247, -.1429, .0001], yaw=113., **loose('plastic', .0594)),
        dict(name='booth', model='green_booth', at=[0, 0, 0]),
    ],
    views=[dict(eye=(1.0914, -.0748, .2262), target=(.609, -.023, .106), fov=52), dict(eye=(.62, -.55, .45), target=(.55, 0, .05), fov=45)],
)


SLOTS = .0308, .0758                                     # heights of a drawer's middle over the box's foot when it hangs on the lower and on the upper rails: 5.25 and 50.25 mm + 25.5
SHUT = .008                                              # its middle lies so far towards the open side when the front meets the box's walls


def inside(r, name):
    """How far a drawer is from its place in the box, seen from the box: (slot or None, mm still open, mm aside, tilt in degrees). Either drawer fits either slot."""
    (R, t), (Rb, tb) = r.frame(name), r.frame('box')
    x, y, z = (t+R[:, 2]*.0255-tb) @ Rb
    tilt = np.degrees(np.arccos(np.clip((np.trace(Rb.T @ R)-1)/2, -1, 1)))
    near = [k for k, h in enumerate(SLOTS) if abs(z-h) < .003]
    return (near[0] if near and abs(x) < .003 and tilt < 5 else None), 1e3*(y-SHUT), 1e3*x, tilt


def success(r):
    a, b = inside(r, 'drawer1'), inside(r, 'drawer2')
    return dict(
        in_box=a[0] is not None and b[0] is not None,
        one_above_the_other={a[0], b[0]} == {0, 1},
        all_the_way=max(a[1], b[1]) < 4,                 # in the film both fronts lie on the box's walls within about 1 mm; 4: one wall's thickness
        still=max(r.speed(n) for n in ('box', 'drawer1', 'drawer2')) < .02,
        open1_mm=a[1], open2_mm=b[1], tilt1=a[3], tilt2=b[3],
    )
