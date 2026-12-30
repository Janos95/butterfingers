"""Source: https://holoassist.github.io/ (dataset) | 141–157 s | Licence: CDLA-Permissive-2.0

Take the memory module next to the cooler's fan out of its slot, the three others stay. Video: HoloAssist R129-25Aug-RAM, 141 to 157 s, CDLA-Permissive 2.0.

As in the film the case lies open, four modules stand 9.5 mm apart, less than a finger is thick, all equally high. So the module cannot be gripped before a latch at its end is pressed down outwards: the latches lift it 3 mm above its neighbours. The next latch is 4.7 mm beside
each latch and frees the neighbour. Then the module is pinched by these 3 mm, near its end because the fan leaves no room for the hand, and pulled out. With only the near latch open it can still be levered out from that end.
Size: standard module 133.35 x 31.25 x 1.27. Guesses: the latch's outline, height of cooler (98) and drive cage (112). To press a latch down takes .08 N m, 7 N on its outer edge: .03 for the detent, .05 for the half of 17 N with which the
contacts of a whole slot hold a module, over the latch's toe of 6.5 mm. A shut latch does not open when the module is pulled straight up (its pin sits under the hook: a guess).
STAND-IN: the slot's 240 contacts themselves are not computed (as springs they make the scene some 20 times slower): their hold on the module sits in the stiffness of the latches, and lifted off by these a real module is out of its contacts too. Cables stand still.
Hidden: the toes under the module; the far latch behind the modules; how far the module has come up.
"""
import numpy as np

from engine.materials import MU, loose

B, PITCH, LOW = np.array([0, 0, .020]), .0095, .0061     # the board's upper face; slots; lower edge of a module above it
latch = dict(mass=.0015, friction=.050, damping=.0002, mu=MU['plastic'], hold=.030, at=0., near=.03)
scene = dict(
    title='Take the memory module that stands next to the black fan out of its slot; the other three stay in their slots', task='remove_memory_module', exposure=1.7,
    objects=[
        dict(name='module', model='dimm', at=(B+[0, 0, LOW]).tolist(), **loose('plastic', .018)),
        *[dict(name=f'other{i}', model='dimm', at=(B+[0, -PITCH*i, LOW]).tolist(), **loose('plastic', .018)) for i in (1, 2, 3)],
        dict(name='pc', model='dimm_board', at=B.tolist(), joints={f'{s}{i}': latch for s in 'ab' for i in range(4)}),
        dict(name='table', model='steel_bench', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.6, y0=-2.6, y1=1.4)), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(-.33, -.06, .47), target=(0, .0, .03), fov=40), dict(eye=(-.17, -.30, .27), target=(-.035, 0, .045), fov=36)],
)


def success(r):
    p = r.points('module', 'pc')
    inside = (np.abs(p[:, 0]) < .077) & (np.abs(p[:, 1]) < .0045) & (p[:, 2] < .0135)      # between the slot's walls, 13 high
    moved = max(np.abs(r.frame(f'other{i}')[1]-B-[0, -PITCH*i, LOW]).max() for i in (1, 2, 3))
    return dict(out=not inside.any(), others_seated=moved < .0012, up_mm=1e3*(p[:, 2].min()-LOW), others_mm=1e3*moved)
