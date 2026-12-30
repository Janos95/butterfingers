"""Source: https://holoassist.github.io/ (dataset) | 19.5–24 s | Licence: CDLA-Permissive-2.0

HoloAssist z149-aug-22-22-switch 19.5–24 s CDLA-Permissive-2.0.
Frame 1 ~34 by 12 px controller, ~45 px grip across, inferred 102 mm length.
Slide towards -Y. C rail section, latch ramp, spring and masses estimates.
Other hand stabilizes grip in film. Blue unit already clipped in. Nearby wrist
strap is separate, cord loose. The estimated 2.4 x 7.4 mm runner slides in a
3 x 8 mm channel. The 3.8 mm neck passes through a 4.4 mm mouth. A sliding
tooth with a ramp presses back against a 1.2 N/mm spring until the pocket
opens. No sound. The rule requires the tooth inside the pocket and both
ends of the runner seated, with the controller at rest and the hand away.

Our Franka starts holding the red pad as in the film. It enters the channel,
lets go, nudges the end and then braces the loose grip with one jaw while
the other finishes the stroke. A straight shove moves the grip with the
controller about 11 mm short. With a 1 degree tilt the runner stalls at the
entrance. Pushing back on the seated controller moved the grip 23 mm while
the controller stayed within 0.5 mm along the channel.
"""
import numpy as np
from engine.materials import loose, slide

START = [.04515, .113, .055, 0, 0, 0, 1, .03979]
scene = dict(
    task='red_pad_rail', exposure=.65, holding=START[-1], clearance=.30,
    title='Slide the red controller all the way down the right rail of the black grip until it clicks in. Let go and move the hand away.',
    objects=[dict(name='red', model='red_pad', at=[.048, .103, .055], **loose('plastic', .051),
                  joints=dict(tooth=slide(.00025, kind="bearing", stiffness=1200., rest=-.00025))),
             dict(name='grip', model='grip_pad', at=[0, 0, .00005], **loose('plastic', .145)),
             dict(name='strap', model='wrist_strap', at=[-.113, .114, .00005], **loose('plastic', .014)),
             dict(name='bench', model='work_table', at=[0, 0, 0]),
             dict(name='room', model=('loft', dict(x0=-2., x1=2., y0=-2., y1=1.)), at=[0, 0, -.75])],
    cables=[dict(name='loop', radius=.0015, density=.008, EI=2e-6, friction=.5, step=.008, rgb=(.03, .03, .03),
                 start=dict(to='strap', at=[.049, .003, .005], dir=[1, 0, 0]),
                 end=dict(to='strap', at=[.049, -.003, .005], dir=[1, 0, 0]),
                 points=[[-.045, .119, .002], [.016, .149, .0016], [.069, .15, .0016], [.086, .134, .0016],
                         [.076, .107, .0016], [.04, .096, .0016], [-.024, .098, .0016], [-.046, .108, .002]])],
    views=[dict(eye=(.031, -.223, .423), target=(-.012, .038, .025), fov=46),
           dict(eye=(.314, .163, .205), target=(0, .039, .029), fov=51)])


def success(r):
    R, t = r.frame('red')
    runner = np.array([[-.0215, y, z] for y in (-.0438, .044) for z in (-.0037, .0037)])
    err = r.local(runner @ R.T+t, 'grip')-runner-[.048, 0, .027]
    tip = r.points('red/tooth', 'grip')
    return dict(on_rail=np.max(abs(err)) < .00065,
                clicked=tip[:, 0].min() < .0247 and tip[:, 1].min() > .0319 and tip[:, 1].max() < .0371,
                still=r.speed('red') < .02, released=np.linalg.norm(r.points('red', 'hand'), axis=1).min() > .04)
