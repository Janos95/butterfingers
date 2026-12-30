"""Source: https://www.youtube.com/watch?v=NxULWys9QrU | 12–54 s | Licence: CC BY

Press the long lamp into the clip of its open housing and push its four pins into the socket.

From: https://www.youtube.com/watch?v=NxULWys9QrU, 12 to 54 s (CC BY). One hand; the lamp lies over the clip and over the socket at first, its base some 8 mm nearer to the lid; it is pressed into the clip, drawn back and pushed into the socket.
The film itself could not be fetched (YouTube asked for a sign-in): measured in seven small storyboard pictures, scale from the tubes (17.5 mm), +-1.5 mm: base 44 wide, socket 49 wide and 17 behind the base's face with a ledge 13 mm under it, four slits 11 mm
apart, red button, clip about 143 mm from the lamp's round end, lid's edge 15 mm from the base.
From the lamp's data sheet (PL-L 55 W): 535 long, 541.6 with its pins, so these stand out 6.6; tubes at most 18, pair at most 39 wide; base 26 long.
Guessed: pins 2.36 across with .6 mm of room on each side in their holes; height of the lamp over the reflector, height of the rims (10); force of the clip (about 6 N each arm to let the lamp in); weight 130 g; friction.
Hard: the pins are out of sight under hand and base; the lamp lies on the clip 13 mm too high at first and has to go down into it, 39 cm from the pins; pins on the wall beside their holes look nearly the same, the base then stands 6.6 mm off.
Stand-ins: the clip's two arms are stiff strips on sprung hinges; no contact springs in the holes (a real socket needs some push); the latch behind the red button and the key in the middle of the base are left out; glass does not break; the lid lies flat.
THE PATH IS OURS, found with the Franka: grip the base, up and back, level with the holes, push in, let go; then press the tubes into the clip with closed fingers. Checked: 1 mm off passes 32 of 32, 25 mm off 1 of 4 (along the lamp, where the push is only shorter), 10 s of rest at nine places passes.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

AXIS, CLIP = .0345, -.392                                # as in models/gripper_screw_and_meter.py
LEAN = np.arctan2(.0142, .012-CLIP)                     # it lies on the open arms of the clip and on the red button of the socket
TURN = np.radians(.9)                                    # in the film its base lies some 6 to 8 mm nearer to the lid than the socket
c, s, u, v = np.cos(LEAN), np.sin(LEAN), np.cos(TURN), np.sin(TURN)
R = np.array([[u, -v, 0], [v, u, 0], [0, 0, 1.]]) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
AT = np.array([.021, (.021-CLIP)*v, AXIS+.0276+.009*s])

scene = dict(
    title='Press the long lamp into the metal clip of its housing and push the four pins of its base all the way into the white socket, then let go of it',
    task='lamp_in_clip_and_socket', exposure=1.4,
    objects=[
        dict(name='lamp', model='tube_lamp', at=AT.tolist(), quat=mat_quat(R).tolist(), **loose('plastic', .130)),
        dict(name='housing', model='lamp_housing', at=[0, 0, .0001]),
        dict(name='room', model='black_room', at=[-.25, 0, 0]),
    ],
    views=[dict(eye=(.25, -.45, .45), target=(-.12, 0, .03), fov=50), dict(eye=(.02, -.12, .16), target=(-.01, 0, .03), fov=40), dict(eye=(-.392, -.2, .12), target=(-.392, 0, .03), fov=30)],
)


def success(r):
    Q, p = r.frame('lamp')
    clip = p+Q @ [CLIP, 0, 0]                            # the lamp's axis at the clip
    return dict(pins_in=abs(p[0]) < .0012, in_line=max(abs(p[1]), abs(p[2]-AXIS)) < .0015, in_the_clip=abs(clip[2]-AXIS) < .002 and abs(clip[1]) < .003, still=r.speed('lamp') < .03,
                released=np.linalg.norm(r.points('lamp', 'hand'), axis=1).min() > .015, gap_mm=-1e3*p[0], y_mm=1e3*p[1], z_mm=1e3*(p[2]-AXIS), clip_mm=1e3*(clip[2]-AXIS))
