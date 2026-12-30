"""Source: https://hd-epic.github.io/ (dataset) | 417.9–423.2 s, 1953–1958.5 s | Licence: CC BY-NC 4.0

Shut the pressure cooker whose oval lid closes from the inside. HD-EPIC P06-20240510-135423, 417.9 to 423.2 s, and P06-20240510-104642, 1953 to 1958.5 s (CC BY-NC 4.0, NON-COMMERCIAL).

The lid is larger than the mouth. The person turns its handle about a hundred degrees away from the pot's, lets the side next to the handle dip under the lip, lays the lid flat inside, swings the handle round over the pot's handle and presses both together.
From the film (pot taken as 20 cm wide; everything +-15 %): mouth about 150 mm, handles 33 mm wide, their ends 29 cm from the middle, places on the worktop (the lid 7 cm further to the right, for the gripper is wider than a hand), the angle of the two handles while the lid goes in, the order of the moves.
NOT seen, so assumed: how much longer than wide mouth and lid are (152 x 142 and 158 x 147 mm: the lid lies 2.5 to 3 mm under the lip all round, and has 2.5 mm to spare on each side when it goes in crosswise), the lip (3.5 mm), height of the strap over the lid (19 mm),
weights (lid .37 kg, pot with food 2.4 kg). STAND-IN: the wire loop the person's left thumb swings over is a catch on a spring that clicks by itself; the weight on the steam pipe sits fast. The path is ours.
"""
import numpy as np

from engine.materials import loose

UNDER, LID, TONGUE, NOSE, ENDS = .1145, (.0790, .0735), (.0240, .0270), .0252, .2970      # as in models/clips_and_printer.py
LIES = ([.130, .300, .0061], -60.)                       # the lid on the worktop: its middle, direction of its handle
POT = -90.                                               # direction of the pot's handle

scene = dict(
    title="Close the pressure cooker: its lid lies inside the pot, pressed up against the underside of the rim all round, and the lid's handle lies over the pot's handle, held down by the catch at its end. Let go of the lid",
    task='close_oval_pressure_cooker', exposure=2.2, holding=.016, start_over='path first',
    objects=[
        dict(name='lid', model='oval_cooker_lid', at=LIES[0], yaw=LIES[1], **loose('metal', .37)),
        dict(name='pot', model='dark_cooker', at=[0, 0, .0001], yaw=POT, **loose('metal', 2.4), joints={'loop': dict(mass=.015, friction=0., damping=.002, mu=.2, stiffness=.6, rest=-.04)}),
        dict(name='kitchen', model='oval_cooker_kitchen', at=[0, 0, 0]),
        dict(name='lights', model='vacuum_lamps', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.42, -.52, .55), target=(.05, .02, .06), fov=52), dict(eye=(.45, -.45, .40), target=(.05, -.02, .08), fov=48)],
)


def success(r):
    t = np.linspace(0, 2*np.pi, 24, endpoint=False)
    R, p = r.frame('lid')
    rim = r.local(p+np.c_[LID[0]*np.cos(t), LID[1]*np.sin(t), 0*t]@R.T, 'pot')
    end = r.local(np.array([p+R@[ENDS, 0, TONGUE[1]]]), 'pot')[0]
    return dict(inside_under_the_lip=rim[:, 2].max() < UNDER+.0008 and rim[:, 2].min() > UNDER-.006, handle_over_handle=abs(end[1]) < .010, caught=UNDER+.015 < end[2] < UNDER+NOSE+.0006 and abs(end[0]-ENDS) < .006,
                pot_stands=r.tilt('pot') < 2, still=max(r.speed('lid'), r.speed('pot')) < .015, released=np.linalg.norm(r.points('lid', 'hand'), axis=1).min() > .03,
                low_mm=1e3*(rim[:, 2].min()-UNDER), high_mm=1e3*(rim[:, 2].max()-UNDER), aside_mm=1e3*end[1], end_mm=1e3*(end[2]-UNDER-NOSE))
