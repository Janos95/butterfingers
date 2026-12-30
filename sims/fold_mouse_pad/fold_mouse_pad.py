"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0069/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13636.400,13648.200 | 13636.400–13648.200 s | Licence: CC BY 4.0

Fold the mouse pad once in the middle. Recording: HiFi-UMI-2K, fold_the_mouse_pad__0069_1103, 0 to 11.8 s (CC BY 4.0); the gripper's path is recorded (left hand).

Left edge spans about 33 pixels, front about 45 on the 280 px head view before correction for perspective. Franka path ours.
In the film the pad lies flat on a white table, 5 cm from its front edge and 7 cm from its left one, dark purple picture up. The jaws come from the front, one finger outside the pad's left edge, one on it, and pinch it
near the front left corner (4.8 s); the edge is lifted, carried over (6 to 8 s) and laid onto the right one; let go at 8.6 s it stays folded, black underside up, with a round bend some 3 cm high.
Sizes: 300 x 250 mm (usual size; 1.2 times as long as wide in the head picture), 3 mm thick (the white seam seen at 6.7 s against the pads). All material values are book values or guesses. The Franka grips halfway along the left edge.
"""
import numpy as np

from engine.materials import MU, SHEETS

SIZE, NET = (.300, .250), .0125
# Foamed rubber with a woven polyester top, 3 mm. Weight: 1.5 kg/m2 (110 to 130 g for this size in shops' data). Young's modulus of soft rubber foam at 500 kg/m3 about .5 MPa (fit to 30 mm fold height, approximate): bending E t^3/12 = 1.15 mN m, with some spring-back.
# Woven top carries in-plane loads at 20 kN/m. Normal stiffness corresponds to about 1 MPa.
# Both faces share the rubber friction coefficient. The folded interface may grip too strongly.
SHEETS.setdefault('mousepad', dict(SHEETS['paper'], weight=1.5, along=2e4, across=2e4, both=4e3, shear=6e3, bend=(1.15e-3, 1.15e-3), poisson=.3, half=.0015, core=.0003, firm=2.7e5, side=1e8, mu=MU['rubber'], crease=0.))

scene = dict(
    title='Fold the mouse pad once in the middle, its left edge onto its right edge, and leave it lying folded on the table', task='hifi4_fold_the_mouse_pad__0069_1103', exposure=.4,
    objects=[
        dict(name='table', model=('table', dict(x0=-.22, x1=.80, y0=-.175, y1=.45, white=True)), at=[0, 0, 0]),
        dict(name='room', model=('grey_room', dict(ground=-.74)), at=[.1, .1, 0]),
    ],
    sheets=[dict(name='pad', stuff='mousepad', size=SIZE, grid=NET, at=(0, 0, .00152), colour=(.055, .045, .10), rough=.8)],
    views=[dict(eye=(.10, -.62, .62), target=(.02, .0, .0), fov=50), dict(wrist=1)],
)


def success(r):
    c = r.sheet('pad')
    left, right = c.edge('left'), c.edge('right')
    return dict(edges_meet=c.apart('left', 'right') < .025,
                left_on_top=np.all(left[:,2] > right[:,2]+.001),
                folded=.44 < c.spread() < .60 and c.layers(2) > .70,
                flat=c.p[:,2].max()<.055, on_table=c.touches('table'),
                still=c.still()<.005, released=c.let_go())
