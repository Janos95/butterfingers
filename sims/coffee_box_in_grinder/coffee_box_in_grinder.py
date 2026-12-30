"""Source: https://hd-epic.github.io/ (dataset) | 2385–2390 s | Licence: CC BY-NC 4.0

Push the box for the ground coffee back into the foot of the grinder, flush. HD-EPIC P07-20240531-101357, 2385 to 2390 s, CC BY-NC 4.0 (NOT for commercial use).

Measured: lid 89 x 62 mm, by the filter basket beside it; grinder 130 x 160 x 260 mm (its maker's data).
Assumed (stand-ins): 1.5 mm of play on each side of the box (seen: it goes in only after it was taken out again), 4 mm above it, the lip at its back, all weights, rubber feet that slide at the usual friction.
Different from the video: there the person holds the box from above by its 96 mm; the jaws open 80 mm. So it stands in front of the opening, turned by 9 degrees and beside the middle, as it stood in the video
ten seconds before, and has to be pushed. Hidden: whether its back corners meet the opening; the box itself covers that from both cameras. A push that is not straight wedges it in the mouth and shoves the grinder back."""
import numpy as np

from engine.materials import loose

GX, GY, GYAW = .0, .0, 0.
OUT, SKEW = .060, -9.

scene = dict(
    title='Fit the brown grounds box all the way into the bottom of the black coffee grinder so the fronts are flush. Leave the grinder and the things beside it in place.',
    task='coffee_box_in_grinder', exposure=.6, clearance=1.5, start_over='path first',
    objects=[
        dict(name='box', model='coffee_box', at=[.004, -(.084+OUT), .0002], yaw=SKEW, **loose('plastic', .19)),
        dict(name='grinder', model='coffee_grinder', at=[GX, GY, .0002], yaw=GYAW, **loose('rubber', 1.5)),
        dict(name='machine', model='espresso', at=[-.172, -.145, .0002], yaw=0),
        dict(name='bags', model='bag_basket', at=[.133, .060, .0002], yaw=-6., **loose('wood', .55)),
        dict(name='pods', model='pod_basket', at=[.172, -.120, .0002], yaw=8., **loose('wood', .45)),
        dict(name='room', model='oak_kitchen_corner', at=[.245, .190, 0]),
    ],
    views=[dict(eye=(-.10, -.75, .60), target=(.0, -.03, .08), fov=45), dict(eye=(.45, -.55, .35), target=(.0, -.05, .06), fov=45)],
)


def success(r):
    x, y, z = r.local(r.track('box')[-1][:3], 'grinder')          # middle of the box's front foot edge, seen from the grinder
    f = r.points('box', 'grinder')[:, 1].min()                    # its foremost point; the grinder's front is y = 0
    g = r.track('grinder')
    return dict(all_the_way_in=f > -.003 and abs(x) < .004, on_the_worktop=abs(z) < .004, grinder_stands=r.tilt('grinder') < 3, grinder_stays=np.linalg.norm(g[-1]-g[0]) < .045,
                others_stay=all(np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) < .03 and r.tilt(n) < 5 for n in ('bags', 'pods')), still=r.speed('box') < .03,
                released=np.linalg.norm(r.points('box', 'hand'), axis=1).min() > .02, out_mm=-1e3*f)
