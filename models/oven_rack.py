"""HiFi-UMI-2K take_out_the_turntable__0260_790, CC BY 4.0.
Three-spoke roller carriage, in the compact microwave of models.cold.
"""
from math import cos, radians, sin
from models import kit as K


@K.model
def oven():
    from models import cold
    old = cold.W
    try:
        cold.W = .130
        parts,joints = cold.compact_microwave('white',-94.,False)
    finally:
        cold.W = old
    shell = []
    for p in parts:
        if p.name.startswith(('glass','hub','hoop','wheel')):
            K.bpy.data.objects.remove(p)
        else:
            shell.append(p)
    spindle = K.revolve('pin',[(0,0),(.005,0),(.005,.008),(0,.008)],K.material('shaft',(.39,.28,.2)),24)
    return shell+[K.move(spindle,(0,.14,.03))],joints


@K.model
def turntable_carriage():
    brown = K.material('spider',(.41,.30,.20))
    pale = K.material('roller',(.88,.85,.82))
    hub = K.revolve('centre',[(.0054,.002),(.010,.002),(.010,.0135),(.0054,.0135)],brown,32)
    parts,joints = [hub],{}
    for k in range(3):
        angle = k*120
        near = K.box(f'drive{k}',(.008,-.005,.002),(.019,.005,.0135),brown,.001,2)
        K.join(hub,K.move(near,rot=(0,0,angle)))
        arm = K.box(f'arm{k}',(.016,-.003,.004),(.088,.003,.010),brown,.0006,1)
        K.join(hub,K.move(arm,rot=(0,0,angle)))
        axle = K.revolve(f'axle{k}',[(0,.087),(.0016,.087),(.0016,.097),(0,.097)],brown,16)
        K.join(hub,K.move(K.move(axle,rot=(0,90,0)),(0,0,.007),(0,0,angle)))
        wheel = K.revolve(f'wheel_{k}',[(.0021,.0885),(.0066,.0885),(.007,.089),(.007,.095),(.0066,.0955),(.0021,.0955)],pale,32)
        K.move(K.move(wheel,rot=(0,90,0)),rot=(0,0,angle))
        wheel.location = (0,0,.007)
        joints[wheel.name] = dict(joint='hinge',origin=[0,0,.007],axis=[cos(radians(angle)),sin(radians(angle)),0],limits=[-1e4,1e4],q0=0.)
        parts.append(wheel)
    return parts,joints
