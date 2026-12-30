"""Source: https://www.youtube.com/watch?v=V4CDE-s6tSI | 104–126 s | Licence: CC BY

Put the lens onto the camera that lies on its back and turn it until it locks.
Recording: "Nikon D200, Changing the lens", University of Lincoln, YouTube V4CDE-s6tSI, 104 to 126 s (Creative Commons Attribution).

In the video: 111 s the lens is set down on the mount, 120 to 125 s it is turned by about 60 degrees, against the clock seen from above, until it clicks; the other hand holds the camera.

Known: F mount: throat 44 mm; D200 147 x 113 mm (maker's data). From the film (size of the camera for scale): lens 70 mm across, 77 mm high with its cap, turn 60 degrees.
Guessed: widths and places of the three lugs (52, 48, 56 degrees wide, uneven so that only one turn fits), .1 mm of play at the radius, 1.5 degrees at the ends of the cut-outs, .15 mm in height; lock pin 2.4 mm, sticks out 1.3 mm, 1 to 2 N;
mount 60 mm over the table; lens .44 kg.
Hidden: lugs, cut-outs and pin are under the lens in both pictures. The white dots on lens and camera tell the turn.
STAND-INS: the camera is fixed to the table (in the film the other hand holds it); the leaf springs that pull the lens onto the camera are left out, so it turns more easily than a real one and only the pin tells the end. THE PATH IS OURS.
"""
import numpy as np

from engine.materials import MU, loose

CAMERA, YAW, HIGH = (.500, .060), -115., .060
LENS, START, FOOT = (.445, -.150), 0., .0053             # where it stands, how it is turned, how high its face is when it stands on its bayonet
scene = dict(
    title='Put the lens onto the camera that lies on its back, white dot to white dot, and turn it until it locks', task='lens_on_camera', start_over='path first', exposure=.9,
    objects=[
        dict(name='lens', model='lens', at=[*LENS, FOOT], yaw=START, **{**loose('plastic', .44), 'friction': .5}),
        dict(name='camera', model='black_camera', at=[*CAMERA, .0001], yaw=YAW, friction=.15, joints=dict(pin=dict(mass=.002, stiffness=600., rest=-.0018, damping=.4, friction=.05, mu=.15))),
        dict(name='table', model=('block', dict(size=(1.5, 1.4, .04), rgb=(.80, .80, .80))), at=[.35, 0, -.04]),
        dict(name='room', model='pipette_room', at=[0, 0, 0]),
    ],
    views=[],
)


def seat(r, i=-1):
    """Height over the camera's ring (mm), lean (degrees), turn since it went in (degrees), distance of the axes (mm)."""
    (a, p), (b, q) = r.frame('camera', i), r.frame('lens', i)
    x, m = (q-p) @ a, a.T @ b
    return 1e3*(x[2]-HIGH), np.degrees(np.arccos(np.clip(m[2, 2], -1, 1))), np.degrees(np.arctan2(m[1, 0], m[0, 0])), 1e3*np.hypot(*x[:2])


def success(r):
    up, lean, turn, off = seat(r)
    pin = 1e3*(r.frame('camera/pin')[1][2]-r.frame('camera/pin', 0)[1][2])
    return dict(on_its_face=abs(up) < .5 and lean < .8 and off < .5, turned_home=abs(turn-60) < 3., locked=pin > -.4, still=r.speed('lens') < .02, released=np.linalg.norm(r.points('lens')-r.frame('hand')[1], axis=1).min() > .02,
                up_mm=up, lean_deg=lean, turn_deg=turn, off_mm=off, pin_mm=pin)
