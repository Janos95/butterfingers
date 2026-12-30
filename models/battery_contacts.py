"""Moving terminal turn of a BC-AAA spring. The slide axis points into the holder."""
from math import cos, sin, pi

from models import kit as K
from models.kit import model


@model
def battery_spring_contact():
    tin = K.material('nickel', (.62, .60, .56), .3, .85)
    # 4.57 mm inner opening at the working end. Wire diameter
    # estimated from the drawing. Origin at the unloaded contact plane.
    profile = [(.002635+.00035*cos(a*pi/6), -.00035+.00035*sin(a*pi/6)) for a in range(12)]
    ring = K.revolve('end', profile, tin, n=32)
    return [ring], dict(end=dict(joint='slide', axis=[0., 0., -1.], limits=[0., .005]))
