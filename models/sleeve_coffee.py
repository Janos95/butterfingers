"""Small takeaway coffee, level surface as long as it stays upright."""
from models import kit as K


@K.model
def mint_coffee():
    paper = K.material('paper', (.92, .91, .85), .65)
    mint = K.material('mint', (.37, .74, .67), .65)
    coffee = K.material('coffee', (.045, .016, .006), .18)
    cup = K.revolve('cup', [(0, .002), (.017, .002), (.017, 0), (.0185, 0),
                            (.0295, .080), (.0306, .0804), (.031, .0815), (.0306, .0826),
                            (.0295, .083), (.0285, .0826), (.0282, .081), (.027, .071), (0, .071)], paper, 48)
    K.paint(cup, mint, lambda c, n: .003 < c.z < .079 and n.z < 0)
    K.paint(cup, coffee, lambda c, n: abs(c.z-.071) < .0001 and n.z > .9)
    return [cup]
