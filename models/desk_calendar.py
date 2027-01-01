"""Tent calendar. June can turn on the white comb, July is the front of the stack."""
from models import kit as K
from sims.turn_desk_calendar.turn_desk_calendar import month


@K.model
def desk_calendar():
    red = K.material('wine', (.72, .04, .11))
    white = K.material('stock', (.96, .96, .93))
    wire = K.material('coil', (.83, .82, .79), .32)
    image = K.TEX/'july.png'
    month(7).crop((0, 140, 840, 700)).save(image)
    print_mat = K.material('July', image=image, rough=.8)
    parts = [K.box('foot', (-.102, -.052, -.163), (.102, .052, -.161), red, .0004)]
    for side in (1, -1):
        panel = K.box('easel', (-.102, -.170, -.005), (.102, -.013, -.003), red, .0004)
        stack = K.box('months', (-.105, -.14, -.003), (.105, -.006, -.0004), white)
        if side == 1:
            K.paint(stack, print_mat, lambda p, n: n.z > .9)
            K.fit_uv(stack, (-.105, -.14), (.105, 0))
        for ob in (panel, stack):
            parts.append(K.move(ob, rot=(72, 0, 0)) if side == 1 else K.move(K.move(ob, rot=(72, 0, 0)), rot=(0, 0, 180)))
    for i in range(21):
        x = (i-10)*.01
        tooth = [(-.0023, -.009), (.0023, -.009), (.0023, -.008),
                 (.00015, -.0012), (-.00015, -.0012), (-.0023, -.008)]
        parts.append(K.extrude('tooth', tooth, x-.001, x+.001, wire, axes='yzx'))
    return parts
