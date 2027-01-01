"""Models for parcel_brick_chair (km13_5, EgoForce building_blocks YZB_2113_E_02, CC BY-NC 4.0).

Standard large interlocking bricks (Duplo scale, 16 mm stud pitch):
- 16 x 16 green baseplate (256 x 256 mm, 4 mm thick slab + 4.2 mm high studs)
- Modular bricks (nx x ny studs, height h) with beveled 8-sided studs (r=4.6 mm, h=4.2 mm)
  and square underside pockets (10.0 x 10.0 mm, 4.6 mm deep -> 0.40 mm radial play per side)
  so any brick drops cleanly onto any aligned stud(s) without binding or interference.
"""

from models import kit as K


@K.model
def parcel_desk(size=(1.12, .56), ground=-.745):
    """Brown wood logistics desk + raised clamped yellow backing stand for label_on_parcel.
    Desk top at z = 0; yellow backing top at z = 0.0454 m, sharp right edge at x = 0.200 m so the
    bottom address label's 28 mm pull-end overhangs cleanly into open air for a single Franka arm.
    """
    wood = K.material('parcel_wood_desk', (.30, .14, .06), .45)
    leg = K.material('parcel_desk_leg', (.14, .15, .17), .50)
    clamp = K.material('parcel_clamp_block', (.20, .21, .23), .48)
    yellow = K.material('parcel_release_yellow', (.90, .80, .36), .42)
    white = K.material('parcel_unused_label', (.93, .92, .89), .60)
    black = K.material('parcel_barcode_ink', (.08, .08, .09), .50)
    w, d = size[0] / 2, size[1] / 2
    top = K.cut_up([K.box('desk', (-w, -d, -.032), (w, d, 0.), wood, .002, 1)])
    legs = [K.box(f'leg_{i}', (x - .024, y - .024, ground), (x + .024, y + .024, -.0322), leg)
            for i, (x, y) in enumerate(((-w + .05, -d + .05), (w - .05, -d + .05), (-w + .05, d - .05), (w - .05, d - .05)))]
    # Raised clamping stand on right side of desk (top of backing at z = 0.1000 m so horizontal Franka wrist clears desk!)
    stand = [
        K.box('clamp_block', (.055, -.115, 0.), (.200, .115, .0994), clamp),
        K.box('yellow_backing', (.055, -.115, .0994), (.200, .115, .1000), yellow),
    ]
    # Two decorative unused shipping labels on the upper rows of the yellow backing sheet (matching film)
    unused = []
    for k, yc in enumerate((.018, .080)):
        unused.append(K.box(f'unused_{k}', (.085, yc - .025, .1000), (.185, yc + .025, .10025), white))
        for j, bx in enumerate((.095, .100, .104, .110, .115, .120, .126)):
            unused.append(K.box(f'bar_{k}_{j}', (bx, yc - .014, .10025), (bx + .0016, yc + .012, .10035), black))
        unused.append(K.box(f'addr_{k}', (.136, yc - .012, .10025), (.174, yc + .008, .10035), black))
    return top + legs + stand + unused


@K.model
def orange_shipping_parcel():
    """Loose orange bubble-mailer parcel (220 x 196 x 47 mm, flat top plateau at z = 0.047 m) from AgiBotWorld2026 task 6687."""
    orange = K.material('parcel_parcel_orange', (.92, .26, .02), .36)
    # Beveled pillow mailer body (flat top z = 0.047 m spans ~196 x 172 mm) + thin heat-seal equator seam
    body = K.box('packet', (-.110, -.098, 0.), (.110, .098, .047), orange, .012, 3)
    seam = K.box('seal', (-.113, -.101, .019), (.113, .101, .021), orange, .0006, 1)
    return K.cut_up([body]) + [seam]
