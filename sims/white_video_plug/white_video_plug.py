"""Source: https://holoassist.github.io/ (dataset) | 317–325 s | Licence: CDLA-Permissive-2.0

Plug the white video cable into the small socket of the right graphics card at the back of a computer. It goes in only one way round.

Recording: HoloAssist (CDLA-Permissive-2.0), recording R161-3Oct-RAM, 317 to 325 s. World: the back of the computer lies on top (z = 0), x along the graphics cards, y across them.

The plug is in the hand from the start, the wrong way round as in the film: the person tries it like this first, then turns it over. Two of its corners are cut, and so are the socket's. Seen from above the shorter turn to line it up
with the socket is the wrong one: 25 degrees one way, 155 the other. The wrong way round it stands on the rim, 11 mm too high. The hand hides the socket, a lead pulls at the plug, a black mains lead hangs across.

Not measured but taken from the standard of this kind of plug (type A): 13.9 x 4.45 mm outside, socket 14.0 x 4.55 inside, so .05 mm of play all round, 11 mm deep. From the film only: the gold end is half as wide as the big port
next to it, both cards have a small and a big socket, white paper labels, blue sockets beside them.
Assumed: rounded nose of the shell (.25 mm), its wall 1 mm thick (sheet with the plastic inside it), flared rim of the socket (.35 mm), four bent contacts that press on the shell (bronze .16 x 2 x 4 mm, bent .17; softer than real ones, else the plug slips in the jaws), stiffness and weight of both leads, where the white one ends.
Left out: the two square windows in the shell and the contacts inside. THE PATH IS OURS.
"""
import numpy as np

from engine.spring_contacts import contact_bank
from engine.materials import MU, loose

TURN, TIP = -155., (.045, .030, .105)                     # how far the plug is turned at the start, and where its mouth is
c, s = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))
DEEP = .011
bronze = dict(young=110e9, density=8800, nu=.34, mu=MU['metal'], radius=.0002)

scene = dict(
    title='Plug the white video cable all the way into the small socket next to the gold-rimmed port on the back of the computer', task='white_video_plug', holding=.011, exposure=1.1,
    objects=[
        dict(name='plug', model='video_plug', at=[*TIP], yaw=TURN, **loose('plastic', .016)),
        dict(name='tower', model='video_tower', at=[0, 0, 0]),
        dict(name='room', model='video_room', at=[0, 0, 0]),
        dict(name='light', model='bobbin_lamps', at=[0, 0, 0]),
    ],
    sheets=contact_bank('contact', [[x, 0, -.0042] for x in (-.0035, .0035)], [0, 0, -1], [0, 1, 0], gap=.0041, length=.004, width=.002, thickness=.00016, material=bronze),
    cables=[dict(name='white', radius=.003, density=.05, EI=3e-4, friction=.5, step=.015, rgb=(.93, .93, .90), rough=.5, start=dict(to='plug', at=[0, 0, .051], dir=[0, 0, 1]), end=dict(to='world', at=[-.14, .40, -.394], dir=[-1, 0, 0]),
                 points=[[TIP[0], TIP[1]+.004, TIP[2]+.085], [TIP[0], TIP[1]+.045, TIP[2]+.125], [TIP[0], .145, .205], [TIP[0], .21, .10], [.05, .235, -.10], [.07, .25, -.30], [.13, .32, -.392], [.08, .40, -.394], [-.03, .41, -.394]]),
            dict(name='black', radius=.0035, density=.06, EI=4e-4, friction=.5, step=.015, rgb=(.03, .03, .03), start=dict(to='world', at=[-.281, -.0785, .030], dir=[0, 0, 1]),
                 points=[[-.250, -.070, .085], [-.160, -.048, .092], [-.060, -.034, .050], [.030, -.030, .022], [.085, -.032, .006], [.118, -.045, -.10], [.13, -.07, -.27], [.17, -.10, -.392], [.30, -.16, -.396]])],
    views=[dict(eye=(.26, -.36, .34), target=(0, .02, .04), fov=42), dict(eye=(-.16, -.20, .16), target=(0, 0, .02), fov=40)],
)


def success(r):
    rot, tip = r.frame('plug')
    return dict(in_this_socket=bool(np.hypot(tip[0], tip[1]) < .0006), all_the_way_in=bool(tip[2] < -.0100), right_way_round=bool(rot[0, 0] > .995 and rot[2, 2] > .995),
                still=r.speed('plug') < .02, released=bool(r.distance('hand', 'plug') > .06), missing_mm=1e3*float(tip[2]+DEEP))
