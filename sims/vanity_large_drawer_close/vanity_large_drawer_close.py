"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0112/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=4022.280,4035.760 | 4022.280–4035.760 s | Licence: CC BY 4.0

Push shut the wide open drawer under the cream rococo dresser, right hand. Recording: hifi4_close_the_large_drawer_under_the_dresser__0112_275.

The wide wooden right drawer under the cream rococo dresser starts pulled open 180 mm. The right hand lowers with closed jaws
at 6.5-6.8 s, pushes against the front face from 6.8 to 9.2 s along a straight 179 mm path (z steady at 655-665 mm) until the
drawer is flush shut, then lifts cleanly away.

Measured: straight-line push from (-0.0633, 0.1710, 0.6571) to (-0.2349, 0.2177, 0.6652) gives travel 179.0 mm and dresser
yaw +74.7 deg; reuses existing rococo_dresser_wide model (floor z=0, tabletop 0.760 m, wide drawer center z=0.662 m).
Physics: slide(mass=2.2, kind='wood', q0=0.180) from engine/materials.py.
Guesses: background hall wall offset and tabletop props.
"""
import numpy as np

from engine.materials import slide

YAW, SPOT, H, OUT = 74.7, (-0.4561, 0.3654), 0.760, 0.179


def at(x, y, z=0.):
    """A place given in the dresser's own frame."""
    a = np.radians(YAW)
    return [float(SPOT[0] + x * np.cos(a) - y * np.sin(a)), float(SPOT[1] + x * np.sin(a) + y * np.cos(a)), float(z)]


scene = dict(
    title='Close the wide drawer of the cream vanity',
    task='hifi4_close_the_large_drawer_under_the_dresser__0112_275',
    exposure=1.1,
    objects=[
        dict(name='dresser', model=('rococo_dresser_wide', dict(out=.194)), at=at(0, 0), yaw=YAW,
             joints={'wide_drawer': slide(mass=2.2, kind='wood', q0=OUT)}),
        dict(name='vase', model=('rose_vase', dict(height=.150, r=.036, petals=(.90, .62, .66), accent=(.88, .74, .40))), at=at(.150, .110, H + .0003)),
        dict(name='railing', model=('railing', dict(length=4.4)), at=at(-3.3, 1.8, 2.6205), yaw=YAW),
        dict(name='hall', model=('hall', dict(wall=.224, x0=-1.75, x1=.62)), at=at(0, 0), yaw=YAW),
    ],
    views=[
        dict(eye=(0.35, -0.35, 1.18), target=(-0.15, 0.22, 0.68), fov=56),
        dict(eye=(0.28, 0.45, 1.08), target=(-0.15, 0.22, 0.68), fov=52),
    ],
)


def success(r):
    travel = [r.angle('dresser/wide_drawer', i) for i in range(-50, 0)]
    return dict(
        closed=travel[-1] < .020,
        still=float(np.ptp(travel)) < .002,
        released=r.distance('hand', 'dresser/wide_drawer') > .10,
        gap_mm=1e3 * travel[-1],
    )
