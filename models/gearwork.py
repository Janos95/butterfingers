"""Parts for checking linked joints."""
from math import radians
from models import kit as K
from models.kit import model


@model
def blind_drive():
    """Input spindle along +Y and transverse output shaft along +X."""
    steel = K.material('brushed', (.57,.53,.46), .32, .7)
    brass = K.material('gear', (.52,.28,.11), .45, .6)
    parts = [K.box('rail',(-.025,0,-.026),(.025,.035,.026),steel,.002,2)]
    # Local x is the axis of the output. The rest angle of the slats is in the model.
    parts.append(K.box('shaft',(.026,-.0125,-.00022),(.043,.0125,.00022),brass))
    knob = K.revolve('knob',[(0,-.027),(.013,-.027),(.014,-.026),(.014,-.004),(.013,-.003),(0,-.003)],steel,48)
    knob.rotation_euler.x = radians(-90)
    parts.append(knob)
    return parts, dict(knob=dict(joint='hinge',axis=[0.,0.,1.],limits=[0.,7.4]),
                       shaft=dict(joint='hinge',axis=[1.,0.,0.],limits=[0.,1.2]))


@model
def blind_slats(count=60, width=.60, pitch=.024, start=15.):
    """One part per slat, centred on successive horizontal axes from the top."""
    mat = K.material('vanes',(.82,.77,.65),.38)
    parts = []
    for i in range(count):
        blade = K.box(f'blade_{i}',(-width/2,-.0125,-.00022),(width/2,.0125,.00022),mat)
        blade.location.z = -pitch*i
        blade.rotation_euler.x = radians(start)
        parts.append(blade)
    return parts


@model
def blind_slats_hinged(count=60, width=.60, pitch=.024, start=15.):
    """Same 60 slats as real hinged rigid bodies so drawn slats and contact slats are identical."""
    parts = blind_slats.__wrapped__(count=count, width=width, pitch=pitch, start=start) if hasattr(blind_slats, '__wrapped__') else None
    if parts is None:
        mat = K.material('vanes', (.82, .77, .65), .38)
        parts = []
        for i in range(count):
            blade = K.box(f'blade_{i}', (-width/2, -.0125, -.00022), (width/2, .0125, .00022), mat)
            blade.location.z = -pitch*i
            blade.rotation_euler.x = radians(start)
            parts.append(blade)
    return parts, {f'blade_{i}': dict(joint='hinge', axis=[1., 0., 0.], limits=[0., 1.2]) for i in range(count)}
