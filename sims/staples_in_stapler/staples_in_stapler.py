"""Source: https://huggingface.co/datasets/villekuosmanen/agilex_pick_staples_into_stapler (dataset) | 1.8–12.6 s | Licence: Apache-2.0

Put the strip of staples into the open stapler. built for hardness; not measured finely.

Film: villekuosmanen/agilex_pick_staples_into_stapler, episode 8 (Hugging Face, Apache-2.0), 1.8 to 12.6 s: an Agilex arm takes the strip by its long sides, legs down, and lays it into the channel of an open beige stapler.
The strip is of the usual 24/6 kind (26.5 x 12.9 x 6.6 mm; in the wrist picture it is 2.05 times as long as wide). The channel is .6 mm wider than the strip, as in staplers for this size, and the strip has to
straddle the rail in it, also with .3 mm on either side. THE PATH IS OURS, with the Franka.
Stand-ins: legs and crown of the strip 1 mm thick instead of .5 and walls of the channel 1 mm instead of .8 (the play is the real one; the extra is on the sides that touch nothing). Guesses: weights, the spring
under the magazine (3 N at its mouth to start it), how far the cover leans back.
"""
import numpy as np

from engine.materials import MU, loose

YAW, MOUTH = 194., np.array([.465, .047])                # where the stapler's mouth points, and its place on the desk
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
STAPLER = MOUTH-.072*np.array([c, s])

scene = dict(
    title='Put the strip of staples into the open channel of the stapler, legs down, so that it lies flat on the bottom of the channel between its walls. Then move the hand away',
    task='staples_in_stapler', exposure=.3, clearance=.3,
    objects=[
        dict(name='staples', model='staples', at=[.500, -.050, .0001], yaw=15., **loose('metal', .0065)),
        dict(name='stapler', model='stapler', at=[*STAPLER.tolist(), .0001], yaw=YAW, **loose('rubber', .10),
             joints={'magazine': dict(mass=.09, friction=.003, damping=.004, stiffness=1.0, rest=.47, mu=MU['metal']), 'cover': dict(mass=.040, friction=.010, damping=.001, mu=MU['plastic'])}),
        dict(name='desk', model='stapler_white_desk', at=[.12, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=2.2, y0=-2.2, y1=2.0, floor='grey', back='white', left='white')), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(1.05, -.25, .45), target=(.50, .02, .02), fov=30), dict(eye=(.50, -.30, .22), target=(.50, .04, .03), fov=40)],
)

SEAT, FRONT, BACK = .0013, .058+.046, -.004+.046         # in the magazine's frame along its length: foot of seated staples above the floor's under side, the front plate, the pusher


def success(r):
    p = r.points('staples', 'stapler/magazine')          # origin: the hinge, 4.5 mm above the magazine's under side
    foot = p[:, 2]+.0045
    # The crown's under side rides on the rail, so all of the strip lies between 1.3 and 7.9 mm; standing on a wall or across the rail one end is over 1.5 mm higher.
    a = r.frame('stapler/magazine')[0].T @ r.frame('staples')[0]
    slid = np.linalg.norm(r.frame('stapler')[1][:2]-r.frame('stapler', 0)[1][:2])
    return dict(in_channel=bool(np.abs(p[:, 1]).max() < .0074 and p[:, 0].min() > BACK-.001 and p[:, 0].max() < FRONT), all_the_way_down=bool(foot.max() < SEAT+.0066+.0008 and foot.min() > 0), legs_down=bool(a[2, 2] > .99),
                stapler_stands=r.tilt('stapler') < 5, still=r.speed('staples') < .03, released=np.linalg.norm(r.points('staples', 'hand'), axis=1).min() > .03,
                high_mm=1e3*(foot.max()-SEAT-.0066), slid_mm=1e3*slid)
