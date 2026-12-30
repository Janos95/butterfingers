"""Source: https://epic-kitchens.github.io/2024 (dataset) | 4:15–5:13 | Licence: CC BY-NC 4.0

The rubber seal of a small clip-top jar goes back onto the collar of the open lid, two arms.

From EPIC-KITCHENS-100 video P03_123, 4:15 to 5:13 (CC BY-NC 4.0): the cook hangs the seal over the lid's collar, it jumps off
on one side or the other for about a minute, one hand has to hold the edge that is already on while the other stretches the rest.
Sizes are judged from the picture against the hands, at 66 mm for the jar's body: lid 52 mm wide, collar 42.4 mm wide over a groove of
40 mm, seal 39 mm inside, 54 mm outside and 2 mm thick (not measured; the groove's depth, 1.2 mm, and the rubber, 2 MPa, are guesses).
STAND-IN: the lid opens only 100 degrees back over the jar. Shutting it on the seal would squeeze the rubber between two hard edges, which
the engine does not bear; the wire clip in front does not move.
"""
import numpy as np
from engine.strands import gasket

RIM, LIP = .0200, .0212          # the groove's and the collar's radius
START = np.load(__file__.replace('.py', '.npz'))
seal = gasket('seal', [0, 0, 0], .0205, .0260, .0020, 2e6, 1150, .6, stations=48, lanes=3, colour=(.86, .88, .89))
seal['start'] = np.asarray(START['start'], float).reshape(-1, 3)
scene = dict(
    title='Put the white rubber ring onto the collar of the open jar lid, so that it lies in the groove under the collar\'s edge all the way round. Leave the jar standing and let go with both hands.',
    task='seal_on_clip_jar', exposure=1.6, hands=2, head=[0, -.5, .6], holding=float(START['held']),
    objects=[dict(name='jar', model='clip_jar', at=[0, 0, 0], mass=.30, friction=.5, joints=dict(lid=dict(mass=.040, friction=.002, damping=.0002))),
             dict(name='counter', model='player_counter', at=[0, 0, 0]), dict(name='room', model='room', at=[0, 0, 0])],
    sheets=[seal],
    views=[dict(eye=(.06, -.36, .26), target=(0, -.045, .045), fov=40), dict(eye=(.20, -.20, .20), target=(0, -.05, .05), fov=40)])


def success(r):
    s = r.sheet('seal')
    p = (r.local(s.p, 'jar/lid')-[0, -.0345, -.0020]).reshape(48, 4, 3)          # from the middle of the lid's flange, collar up
    inner = p[:, 0]; far = np.hypot(inner[:, 0], inner[:, 1])
    turn = np.unwrap(np.arctan2(inner[:, 1], inner[:, 0]))
    return dict(around=abs(abs(turn[-1]-turn[0])-2*np.pi*47/48) < .2 and far.min() > RIM-.0004,
                under=inner[:, 2].max() < .0032 and inner[:, 2].min() > 0,
                standing=r.tilt('jar') < 3, still=s.still() < .003,
                released=min(np.linalg.norm(s.p-r.frame(h)[1], axis=1).min() for h in ('hand', 'hand2')) > .03,
                highest_mm=1e3*inner[:, 2].max(), lid_deg=r.angle('jar/lid'))
