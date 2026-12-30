"""Clamp at the fixed end of the STUBA cord."""
from models.wire_rail import K, model, box


@model
def cord_clamp():
    iron = K.material('iron',(.035,.034,.032))
    return [box('jaw',(-46,-13,0),(-12,13,24),iron,2),
            box('shoe',(-15,-9,4),(0,9,12),iron,1)]
