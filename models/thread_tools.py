"""Tools and fasteners for torque-transfer checks. SI, positive z into the work."""
from math import cos, sin, pi
from models import kit as K
from models.metric_thread import hexagon, metric_stud


@K.model
def ring_spanner(flats=.010, clearance=.00025, thick=.0035, reach=.085):
    steel = K.material('ring_steel', (.66,.68,.73), .26,.82)
    head = K.revolve('ring', [(0,-thick/2),(.009,-thick/2),(.009,thick/2),(0,thick/2)], steel,36)
    hole = K.extrude('hole',hexagon(flats+clearance),-thick,thick,steel)
    handle = K.extrude('handle',K.subdivide([(.007,-.0045),(reach,-.0045),(reach+.003,0),
                   (reach,.0045),(.007,.0045)],.003),-thick/2,thick/2,steel)
    return [K.cut(head,hole),handle]


@K.model
def allen_key(flats=.005):
    steel = K.material('key', (.42,.43,.47), .35,.75)
    # Two straight hex bars joined by a 6 mm centreline-radius bend.
    loops = []
    for x,z,a in [(0,0,0),(0,-.014,0)]+[
            (.006*(1-cos(t)), -.014-.006*sin(t),t) for t in [i*pi/16 for i in range(1,9)]]+[
            (.006+.003*i,-.020,pi/2) for i in range(1,29)]:
        loops.append([(x+u*cos(a),y,z+u*sin(a)) for u,y in hexagon(flats)])
    return [K.loft('key',loops,steel)]


def cruciform(name, mat, sections):
    # A pyramidal blade on each side. The moving blade narrows along z.
    return K.loft(name,[[(x*.001,y*.001,z*.001) for x,y in
            [(b,b),(b,r),(-b,r),(-b,b),(-r,b),(-r,-b),(-b,-b),(-b,-r),
             (b,-r),(b,-b),(r,-b),(r,b)]] for z,r,b in sections],mat)


@K.model
def cross_screw():
    # M6 x 1, 11 mm head, 6.1 mm cross diameter (DIN 965, H3 envelope).
    mat = K.material('screw_head', (.52,.53,.55), .3,.81)
    head = K.revolve('head', [(0,-.003),(.0055,-.003),(.0055,-.00255),(.00295,0),(0,0)],mat,36)
    recess = cruciform('cross',mat,[(-3.4,3.41,.915),(-.55,.845,.425)])
    return [*metric_stud(), K.cut(head,recess)]


@K.model
def cross_driver():
    steel = K.material('chrome', (.59,.61,.63), .3,.81)
    blue = K.material('grip', (.07,.25,.59), .52)
    return [cruciform('tip',steel,[(-2.55,3.12,.81),(0,.825,.37)]),
            K.revolve('shaft',[(0,-.068),(.0032,-.068),(.0032,-.00255),(0,-.00255)],steel,24),
            K.revolve('handle',[(0,-.15),(.012,-.15),(.014,-.147),(.014,-.074),(.009,-.068),(0,-.068)],blue,16)]


@K.model
def hex_bolt():
    mat = K.material('chrome',(.55,.56,.59),.35,.82)
    return [*metric_stud(),K.extrude('head',hexagon(.010),-.004,0,mat,.00015,1)]


@K.model
def pressure_driver(flats=.005):
    """Loose handle and bit, local +Z from tip to handle. Set motor on the bit hinge."""
    steel = K.material('bit', (.57,.56,.56), .35,.72)
    shell = K.material('case', (.035,.21,.63), .46)
    body = K.revolve('case',[(0,.033),(.01,.033),(.018,.051),(.018,.162),(.014,.174),(0,.174)],shell,36)
    bit = K.group('bit',[K.extrude('tip',hexagon(flats),0,.013,steel),
                         K.revolve('shaft', [(0,.012),(.003,.012),(.003,.026),(.007,.027),
                                             (.007,.033),(0,.033)],steel,24)])
    return [body,bit],dict(bit=dict(joint='hinge',axis=[0.,0.,1.],limits=[-100.,100.],q0=0.,
                                     mass=.012,friction=.0002,damping=.00001,mu=.2))
