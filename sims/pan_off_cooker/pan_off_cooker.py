"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0043/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9604.720,9616.720 | 9604.720–9616.720 s | Licence: CC BY 4.0

Pick up the square mint skillet from the white cooker. Recording: hifi4_pick_up_the_pot_from_the_induction_cooker__0043_666 (cleaner 18 mm sibling of 0043_479), right hand.

At the white table holding a white single-burner cassette cooker with a square pale-mint skillet on top, the right hand lowers onto
the straight wooden handle at 7.4-8.0 s (17.7-18.0 mm constant jaw width; listed 0043_479 closed to 7 mm underneath the handle while
sibling 0043_666 holds the 18 mm wooden handle squarely between the pads), lifts the skillet +19 cm cleanly off the cooker through
10.0-11.9 s, and holds it aloft.

Measured: locate.py on w165/w200 (1.4-5.7 mm miss) gives pan width 110-125 mm, length 155 mm, cooker top 52 mm above tabletop
(TABLE_Z = 0.695 m), handle aligned along +x (yaw -7.5 deg) passing through right-hand grasp (0.360, 0.230, 0.057) with 18.0 mm width.
Physics: loose('wood', 0.42) from engine/materials.py.
Guesses: skillet weight (0.42 kg empty nonstick pan) and background props.
"""
import numpy as np

from engine.materials import loose

PAN_AT = (0.205, 0.250)
YAW = -7.5

scene = dict(
    title='Pick up the mint pan from the cooker',
    task='hifi4_pick_up_the_pot_from_the_induction_cooker__0043_666',
    exposure=0.5,
    objects=[
        dict(name='hob', model='induction_hob', at=[PAN_AT[0] + 0.01, PAN_AT[1] - 0.02, 0.], yaw=YAW),
        dict(name='pan', model='mint_skillet', at=[PAN_AT[0], PAN_AT[1], 0.0522], yaw=YAW, **loose('wood', 0.42)),
        dict(name='table', model=('bowed_table', dict(half=(.45, .38), bow=.04, height=.695)), at=[0.24, 0.28, 0.], yaw=YAW),
        dict(name='chair', model='office_chair', at=[0.30, 1.05, -.695], yaw=170.),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.4, y0=-2.2, y1=2.4, floor='grey', back='windows', left='white', right='white')),
             at=[0., 0., -.695], yaw=YAW),
    ],
    views=[
        dict(eye=(0.78, -0.35, 0.46), target=(0.24, 0.25, 0.14), fov=54),
        dict(eye=(-0.35, -0.35, 0.46), target=(0.24, 0.25, 0.14), fov=54),
    ],
)


def success(r):
    pp = r.track('pan')
    dz = float(pp[-1, 2] - pp[0, 2])
    firm = float(np.ptp([r.local(r.frame('pan', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max())
    return dict(
        lifted=float(r.points('pan')[:, 2].min()-r.points('pan', i=0)[:, 2].min()) > .03,
        upright=r.tilt('pan') < 55,
        firm=firm < 0.015,
        held=r.distance('hand', 'pan') < 0.25,
        lift_mm=1e3 * dz,
        firm_mm=1e3 * firm,
    )
