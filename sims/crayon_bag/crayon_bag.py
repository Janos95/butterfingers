"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-23/Mon_Oct_23_13%3A40%3A57_2023/recordings/MP4/14549178.mp4 | 0–8.48 s (60 fps MP4, full episode) | Licence: CC BY 4.0

Put both green crayons in the transparent bag. DROID, Khazatsky et al., TRI.
The gripper spreads the lips, separates two adjacent crayons and carries them one by one.
Dimensions estimated against the open jaws. The bag's folded bottom and seams are
represented by one continuous preformed film with a thicker zip strip. Its creases,
material properties, the loose contents, weights and friction are estimates.
"""
import numpy as np
from scipy.spatial import Delaunay

from engine.materials import SHEETS, loose
from tools.run import path

X, Y = .074, .407
A, B = -.087, -.074
CY = .448


def bag():
    # Two bowed lips meet at the end seams. The floor spreads where the crayons lie.
    n = 14
    u = np.linspace(-1, 1, n+1)
    y = np.r_[u[:-1], -u[:-1]]
    x = np.r_[1-u[:-1]**2, u[:-1]**2-1]
    rings = []
    for z in [*np.arange(0, 111, 11), 115]:
        f = z/115
        rings.append(np.c_[x*(32-11*f), y*(68+6*f), np.full_like(y,z)])
    p = np.concatenate(rings)
    faces = []
    for k in range(len(rings)-1):
        for i in range(2*n):
            a, b = 2*n*k+i, 2*n*k+(i+1)%(2*n)
            faces.extend([(a,b,b+2*n),(a,b+2*n,a+2*n)])
    lip = np.arange(len(p)-2*n,len(p))
    inner = [[i,j,0] for j in range(-50,51,10) for i in range(-20,21,10) if abs(i)<32*(1-(j/68)**2)-7]
    bottom = np.r_[np.arange(2*n), len(p)+np.arange(len(inner))]
    p = np.vstack([p,inner])*.001
    faces.extend(bottom[Delaunay(p[bottom,:2]).simplices[:,::-1]])
    tri = np.array(faces)
    mid = p[tri].mean(1)
    zipline = mid[:,2]>.110
    rgb = np.tile([.82,.91,.97],(len(tri),1))
    rgb[zipline & (mid[:,0]<0)] = [.95,.08,.21]
    rgb[zipline & (mid[:,0]>0)] = [.05,.27,.85]
    # Approximate LDPE, 200 MPa, 80 microns. Effective section across the zip beads.
    for name,t in [('bag_PE',.00008),('bag_zip',.00035)]:
        k = 2e8*t/(1-.4**2)
        d = k*t*t/12
        SHEETS[name] = dict(SHEETS['film'], weight=920*t, along=k, across=k,
                            both=.4*k, shear=.3*k, bend=(d,d), poisson=.4,
                            half=t/2+.00016, core=t/3, crease=0., pieces=False)
    return dict(name='bag', net=(p,tri), at=[X,Y,.00022], stuff='bag_PE',
                patches={'bag_zip': np.flatnonzero(zipline)}, parts={'lip':lip},
                colour=rgb, clear=.82, rough=.28)


def wax(name, x, y, yaw, rgb, length=.085, z=.00015):
    model = ('window_crayon', dict(rgb=rgb, name=name.rstrip('12'), length=length, r=.0055))
    return dict(name=name, model=model, at=[x,y,z], yaw=yaw, **loose('paper', .007*length/.085))


scene = dict(
    title='Put both light green crayons inside the clear bag with the coloured rim and let go of them.',
    task='crayon_bag', exposure=1.3,
    objects=[
        wax('green1', A, CY, 90, (.44,.74,.045)),
        wax('green2', B, CY, 90, (.44,.74,.045)),
        wax('blue', -.033, .347, 30, (.05,.21,.57), .079),
        wax('aqua', -.024, .332, 30, (.16,.56,.78), .079),
        wax('yellow1', X, Y, 90, (.89,.69,.06), .079,.0006),
        wax('yellow2', X+.012, Y, 90, (.89,.69,.06), .079,.0006),
        wax('pink', X-.012, Y, 90, (.86,.12,.17), .079,.0006),
        dict(name='arch', model='wood_man', at=[-.134,.509,.0002], yaw=50, **loose('wood', .040)),
        dict(name='zigzag', model='window_wood_block', at=[-.21,.37,.0002], yaw=-32, **loose('wood', .027)),
        dict(name='table', model=('table', dict(x0=-.60, x1=.62, y0=-.08, y1=.62, white=True)), at=[0,0,0]),
        dict(name='room', model='room', at=[0,0,0])],
    sheets=[bag()],
    views=[dict(eye=(-.18,.09,.39), target=(-.018,.416,.05), fov=54),
           dict(eye=(.09,.53,.52), target=(0,.41,.025), fov=48)])


def demo():
    k = []
    def move(t,x,y,z,w):
        k.append((t,(x,y,z),np.eye(3),w))
    move(0,-.013,.26,.22,.001)
    move(.54,X,Y,.155,.001)
    move(.87,X,Y,.102,.001)
    move(1.03,X,Y,.102,.001)
    move(1.35,X,Y,.102,.030)
    move(1.50,X,Y,.102,.030)
    move(1.81,X,Y,.102,.001)
    move(2.15,X,Y,.17,.001)
    move(2.42,.017,.39,.146,.026)
    # Slide the right crayon forward by its blunt end to make room for a finger.
    move(2.78,B-.0195,.379,.054,.026)
    move(3.1,B-.0195,.379,.011,.026)
    move(3.28,B-.0195,.394,.011,.026)
    move(3.96,B-.0195,.462,.011,.026)
    move(4.14,B-.0195,.462,.011,.026)
    move(4.4,B-.0195,.45,.052,.026)
    for t,x,y in [(4.4,B,.515),(8.4,A,CY)]:
        move(t+.4,x,y,.05,.026)
        move(t+.72,x,y,.0097,.026)
        move(t+.94,x,y,.0097,.026)
        move(t+1.2,x,y,.0097,.01025)
        move(t+1.43,x,y,.0097,.01025)
        move(t+2.12,x,y,.172,.01025)
        move(t+2.84,X,Y,.153,.01025)
        move(t+3.1,X,Y,.131,.01025)
        move(t+3.28,X,Y,.131,.01025)
        move(t+3.5,X,Y,.131,.026)
        move(t+3.82,X,Y,.20,.026)
    move(13,.02,.255,.215,.050)
    return path(k)


def success(r):
    # Close the mouth with a triangle fan only for the winding-number test.
    bag = r.sheet('bag')
    edge = bag.part('lip')
    cap = np.stack([edge, np.roll(edge,-1,axis=0), np.tile(edge.mean(0),(len(edge),1))],1)
    boundary = np.concatenate([bag.p[bag.tri],cap])

    def inside(name):
        rot, origin = r.frame(name)
        rod = origin + rot[:,2]*.0055 + np.linspace(-.042,.042,23)[:,None]*rot[:,0]
        v = boundary[None] - rod[:,None,None]
        a,b,c = (v / np.linalg.norm(v,axis=-1,keepdims=True)).transpose(2,0,1,3)
        dot = lambda x,y: (x*y).sum(-1)
        angle = 2*np.arctan2(dot(a,np.cross(b,c)),1+dot(a,b)+dot(b,c)+dot(c,a))
        return bool((np.abs(angle.sum(1))>2*np.pi).all())

    return dict(first_inside=inside('green1'),second_inside=inside('green2'),
                free=r.released('green1','green2'),
                settled=max(r.speed('green1'),r.speed('green2'))<.05)
