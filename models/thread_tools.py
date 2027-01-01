"""Tools and fasteners for torque-transfer checks. SI, positive z into the work."""
from models import kit as K


def cruciform(name, mat, sections):
    # A pyramidal blade on each side. The moving blade narrows along z.
    return K.loft(name,[[(x*.001,y*.001,z*.001) for x,y in
            [(b,b),(b,r),(-b,r),(-b,b),(-r,b),(-r,-b),(-b,-b),(-b,-r),
             (b,-r),(b,-b),(r,-b),(r,b)]] for z,r,b in sections],mat)


@K.model
def pressure_driver(flats=.005):
    """Loose handle and bit, local +Z from tip to handle. Set motor on the bit hinge."""
    steel = K.material('bit', (.57,.56,.56), .35,.72)
    shell = K.material('case', (.035,.21,.63), .46)
    body = K.revolve('case',[(0,.033),(.01,.033),(.018,.051),(.018,.162),(.014,.174),(0,.174)],shell,36)
    bit = K.group('bit',[K.extrude('tip',K.hexagon(flats),0,.013,steel),
                         K.revolve('shaft', [(0,.012),(.003,.012),(.003,.026),(.007,.027),
                                             (.007,.033),(0,.033)],steel,24)])
    return [body,bit],dict(bit=dict(joint='hinge',axis=[0.,0.,1.],limits=[-100.,100.],q0=0.,
                                     mass=.012,friction=.0002,damping=.00001,mu=.2))
