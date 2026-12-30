"""Wooden ladders and their drilled stand, dimensions in metres."""
import math

from models import kit as K
from models.kit import model


@model
def wooden_ladder():
    wood = K.material('walnut', (.42, .23, .135))
    parts = [K.box(f'stile{i}', (x-.0015, -.0015, -.050), (x+.0015, .0015, .050), wood)
             for i, x in enumerate((-.0115, .0115))]
    for i in range(9):
        h = -.035 + i*.010
        parts.append(K.box(f'rung{i}', (-.010, -.0015, h-.0015), (.010, .0015, h+.0015), wood))
    return parts


@model
def cloud_block():
    white = K.material('white', (.94, .94, .93))
    edge = []
    for i in range(96):
        a = i*math.pi/48
        radius = .071+.006*math.cos(8*a)
        edge.append((radius*math.cos(a), radius*math.sin(a)))
    base = K.extrude('cloud', edge, 0, .015, white)
    for y in (-.008, .008):
        for x in (-.0115, .0115):
            K.cut(base, K.box('hole', (x-.0017, y-.0017, .003), (x+.0017, y+.0017, .016), white))
    return [base]


@model
def ladder_table():
    return [K.box('top', (-.6, -.39, -.036), (.6, .39, 0), K.material('red', (.65, .094, .082)), .003)]
