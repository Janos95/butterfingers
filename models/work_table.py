"""Models for Dimensions in metres."""

from models import kit as K
from models.kit import model


@model
def work_table():
    return [K.box('top', (-.60, -.39, -.036), (.6, .39, 0), K.material('grey', (.52, .52, .51)), .003)]
