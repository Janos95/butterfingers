"""Source: https://huggingface.co/datasets/toloka/homer-v2/viewer/default/train?row=298 | 250–288 s | Licence: CC BY 4.0

Toloka HomER, recording 299. Slide the slotted compressor down over both file
prongs, then fold each outwards. The open file and stack stay in place.
Estimated from A4 paper: 80 mm pitch, 73 mm free length and 158 mm strip.
The strip's rolled edges, slot clearances, masses and initial lean are estimates.
Each thin metal tongue bends at the paper stack. Approximate yielding with a
dry friction hinge (about .2 N at the tip), neglecting elastic springback.
"""
import numpy as np

from engine.materials import loose
from tools.run import path


def tongue(lean):
    return dict(mass=.0014, mu=.4, friction=.014, damping=.0006, angle=lean)


scene = dict(
    title='Fit the loose gold bar over both upright prongs on the white pages. Seat it flat on the paper, fold the prongs flat along the bar toward opposite outer ends and let go.',
    task='folder_fastener',
    objects=[
        dict(name='bar', model='compressor_strip', at=[-.175, 0, .0016], **loose('metal', .021)),
        dict(name='folder', model='red_prong_file', at=[0, 0, 0], joints=dict(near=tongue(10), far=tongue(0))),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.115, -.34, .46), target=(-.067, 0, .02), fov=37),
           dict(eye=(-.27, -.13, .22), target=(-.01, 0, .035), fov=42)],
)


def success(r):
    # Both stem centres must pass through the slots, allowing for the stem cross section.
    stems = r.local([[0, y, .0061] for y in (-.04, .04)], 'bar')
    errors = np.abs(stems[:, :2]) - [0, .04]
    angles = [r.angle('folder/'+n) for n in ('near', 'far')]
    z = r.points('bar')[:, 2]
    return dict(threaded=np.all(np.abs(errors) <= [.0025, .00305]) and stems[0, 1]*stems[1, 1] < 0,
                seated=z.min() > .0045 and z.max() < .0125 and r.tilt('bar') < 3,
                folded=all(83 <= a <= 95 for a in angles),
                released=r.released('bar', 'folder'), steady=r.speed('bar') < .02,
                near_deg=angles[0], far_deg=angles[1], top_mm=z.max()*1000)


def demo():
    keys = []

    def go(dt, x, y, z, gap=0):
        t = keys[-1][0]+dt if keys else 0
        keys.append((t, np.array([x, y, z])*.001, np.eye(3), gap*.001))

    # Straighten the splayed tongue with the side of the closed jaws.
    go(0, 6, -80, 135)
    go(.65, 6, -72, 65)
    go(.55, 6, -49.6, 65)
    go(.26, 6, -49.6, 65)
    go(.32, 6, -65, 65)
    go(.45, 6, -74, 111)
    go(1., -175, 0, 105, 42)
    go(.85, -175, 0, 11, 42)
    go(.25, -175, 0, 11, 42)
    go(.4, -175, 0, 11, 17.6)
    go(.25, -175, 0, 11, 17.6)
    go(.9, -175, 0, 116, 17.6)
    go(1.4, 0, 0, 116, 17.6)
    go(.28, 0, 0, 116, 17.6)
    go(1.25, 0, 0, 15.5, 17.6)
    go(.25, 0, 0, 15.5, 17.6)
    go(.32, 0, 0, 15.5, 40)
    go(.4, 0, 0, 57, 40)
    for side in (-1, 1):
        go(.6, 6, side*15, 58)
        go(.48, 6, side*46, 55)
        go(.5, 6, side*68, 40)
        go(.48, 6, side*98, 16.4)
        go(.25, 6, side*98, 16.4)
        go(.55, 6, side*98, 105)
    go(.8, -85, 0, 133, 40)
    return path(keys)
