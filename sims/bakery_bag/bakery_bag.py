"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_train/resolve/main/videos/observation.images.top/chunk-005/file-881.mp4#t=383.533,440.833 | 383.533–440.833 s | Licence: Apache 2.0

XDOF ABC-130k train episode 72076, 0.1–57.4 s. The right arm picks up
serving tongs and bags six imitation breads. The left arm stays idle.
Scale from an assumed 27 cm plate. Estimated loaf dimensions, masses,
spring stiffness and bag thickness. Our path, simplified pile and moulded
crusts. The U bend is a spring hinge. Bag handles omitted.
"""
import numpy as np
from engine.materials import loose
from tools.run import path

PLATE = np.array([-.115, .035])
BAG = [.100,.231,.00018]
BREAD = [
    ('gold', [-0.1536081, -0.0039912, 0.0511174, -0.0286706, 0.0818105, 0.0415769, 0.9953675]),
    ('cocoa', [-0.0789849, 0.0430057, 0.0101124, -1e-07, -2.34e-05, -0.0025794, 0.9999967]),
    ('pale', [-0.1302582, -0.0075134, 0.0101202, -0.0005203, 7.3e-06, -0.0170037, 0.9998553]),
    ('pink', [-0.0238281, 0.0272765, 0.0108949, 0.0004989, -0.0263852, -0.0516069, 0.9983188]),
    ('large', [-0.191562, 0.0101236, 0.0105682, -0.0112822, -0.0007638, 0.0674951, 0.9976556]),
    ('twist', [-0.155333, 0.082686, 0.0405698, -0.1849681, 0.2262611, 0.6480036, 0.7033378]),
    ('flat', [-0.1137393, 0.1208887, 0.0115831, 0.0324979, -0.0329475, 0.7013097, 0.711353]),
]


def sack():
    # Outward-facing panels sharing their edges and the folded bottom.
    points, faces = {}, []
    def node(i,j,k):
        return points.setdefault((i,j,k),len(points))
    def panel(u,v,at):
        for i in range(u):
            for j in range(v):
                a,b,c,d = [node(*at(i+x,j+y)) for x,y in ((0,0),(1,0),(1,1),(0,1))]
                faces.extend([(a,b,c),(a,c,d)])
    panel(6,4,lambda j,i:(i,j,0))
    panel(4,7,lambda i,k:(i,0,k))
    panel(4,7,lambda i,k:(4-i,6,k))
    panel(6,7,lambda j,k:(4,j,k))
    panel(6,7,lambda j,k:(0,6-j,k))
    return np.array([((i-2)*.034,(j-3)*.034,k*.032) for i,j,k in points]), np.array(faces)


scene = dict(task='bakery_bag', exposure=1.55,
    title='Use the metal tongs to put all six thick breads into the upright paper bag. Leave the flat oval roll on the red plate and put the tongs down.',
    objects=[
        dict(name='tongs', model='bakery_tongs', at=[.158,-.129,.0002],yaw=np.degrees(.26),
             **loose('metal',.042),joints=dict(right=dict(mass=.038,friction=.002,damping=.018,
                                                          stiffness=2.2,rest=.56,mu=.4))),
        dict(name='plate', model='red_bakery_plate',at=[*PLATE,.0001],**loose('lacquer',.29)),
        *[dict(name=n, model=('bakery_roll',dict(kind=k)),at=pose[:3],
               quat=pose[3:], **loose('foam', [.020,.017,.016,.016,.026,.021,.014][k]))
          for k,(n,pose) in enumerate(BREAD)],
        dict(name='table',model=('table',dict(white=True)),at=[0,0,0]),
        dict(name='room',model='room',at=[0,0,0])],
    sheets=[dict(name='bag',stuff='paper',net=sack(),at=BAG,yaw=np.radians(-24),colour=(.92,.85,.71))],
    views=[dict(eye=(.01,-.58,.86),target=(-.016,.08,.075),fov=44),
           dict(eye=(-.48,-.32,.54),target=(0,.08,.08),fov=57)])


def demo():
    keys = []
    def move(dt, p, gap, pitch=0, yaw=0):
        a,b = np.radians([pitch,yaw])
        R = np.array([[np.cos(b),-np.sin(b),0],[np.sin(b),np.cos(b),0],[0,0,1]]) @ np.array(
            [[1,0,0],[0,np.cos(a),np.sin(a)],[0,-np.sin(a),np.cos(a)]])
        keys.append(((keys[-1][0] if keys else 0)+dt, np.array(p)*.001, R, gap*.001))
    for dt,z,g in [(0,160,80),(.5,13,80),(.31,13,52),(.12,13,52),(.60,220,52)]:
        move(dt,(158,-52,z),g)
    move(.48, (0,-75,240),54,30)
    move(.56, (-150,-7,224),54,76.6)
    move(.30, (-150,-16,173),54,76.6)
    move(.25, (-150,-16,173),45.2,76.6)
    move(.16, (-150,-16,173),45.2,76.6)
    move(.68, (-150,-7,380),45.2,76.6)
    move(.96, (100,227,380),45.2,76.6,-24)
    move(.26, (100,227,345),45.2,76.6,-24)
    move(.25, (100,227,345),52,76.6,-24)
    move(.25, (100,227,345),52,76.6,-24)
    move(.27, (100,227,385),52,76.6,-24)
    move(.7, (-18,9,336),48,76.6,-5)
    move(.6, (-18,9,132),48,76.6,-5)
    move(.27, (-18,9,132),42.1,76.6,-5)
    move(.14, (-18,9,132),42.1,76.6,-5)
    move(.68, (-18,9,380),42.1,76.6,-5)
    move(.76, (105,230,370),42.1,76.6,-24)
    move(.25, (105,230,370),52,76.6,-24)
    move(.25, (105,230,370),52,76.6,-24)
    # x, y, grip height, turn, opening, squeeze, landing along the bag
    for x,y,h,yaw,wide,close,offset in [
            (-73,26,128,-7,47,43.1,-24),
            (-126,-32,124,0,47,40.7,22),
            (-115,70,141,66,52,42,-15),
            (-188,-21,123,7,54,45.5,0)]:
        move(.27, (100,227,385),52,76.6,-24)
        move(1., (x,y,336),wide,76.6,yaw)
        move(.62, (x,y,h),wide,76.6,yaw)
        move(.27, (x,y,h),close,76.6,yaw)
        move(.14, (x,y,h),close,76.6,yaw)
        move(.72, (x,y,380),close,76.6,yaw)
        target = (100+.4*offset,227+.91*offset,370)
        move(1.12, target,close,76.6,-24)
        move(.25, target,52,76.6,-24)
        move(.25, target,52,76.6,-24)
    move(.74, (28,-55,305),52,51)
    move(.7, (95,-80,172),52,0)
    move(.55, (158,-52,14),52)
    move(.4, (158,-52,14),80)
    move(.58, (158,-52,200),80)
    move(.55, (158,-52,200),80)
    return path(keys)


def success(r):
    from engine.franka import matrix

    # Close the deformed mouth with a triangle fan just for a winding-number
    # test. The bag may drift, fold or turn as breads hit it.
    bag = r.sheet('bag')
    rest, faces = sack()
    top = np.flatnonzero(rest[:,2] == rest[:,2].max())
    rim = bag.p[top[np.argsort(np.arctan2(rest[top,1], rest[top,0]))]]
    lid = np.stack([rim, np.roll(rim,-1,axis=0), np.broadcast_to(rim.mean(0),rim.shape)],1)
    shell = np.concatenate([bag.p[faces],lid])
    def inside(point):
        d = shell-point
        a,b,c = (d/np.maximum(1e-9,np.linalg.norm(d,axis=2,keepdims=True))).transpose(1,0,2)
        angles = np.arctan2((np.cross(a,b)*c).sum(1),1+(a*b+b*c+c*a).sum(1))
        return abs(angles.sum()) > np.pi

    def track(name, xyz):
        m = matrix(r.states[::3,r.index(name)])
        return m[:,:3,3]+m[:,:3,:3] @ xyz

    # Both tong ends alongside the bread, clear of the plate and gripper.
    left = track('tongs',[-.005,.184,.013])
    right = track('tongs/right',[.005,.184,.013])
    middle = (left+right)/2
    hand = r.track('hand')[::3]
    norm = lambda p: np.linalg.norm(p,axis=1)
    tests = dict(upright=rim[:,2].mean()-bag.p[rest[:,2]==0,2].mean()>.17)
    for name,*_ in BREAD[:-1]:
        centre = np.ptp(r.mesh(name)[:,2])*.5
        p = track(name,[0,0,centre])
        held = ((p[:,2]>.15) & (norm(p-middle)<.033) & (norm(p-left)<.055)
                & (norm(p-right)<.055) & (norm(p-hand)>.06))
        tests[name+'_carried'] = held.sum()>=3
        tests[name+'_inside'] = inside(r.points(name).mean(0)) and r.speed(name)<.05
    flat = r.points('flat','plate')
    return dict(**tests, flat_on_plate=np.linalg.norm(flat.mean(0)[:2])<.13 and
                .005<flat[:,2].min()<.025 and r.tilt('plate')<12 and r.speed('flat')<.05,
                tongs_down=r.released('tongs') and r.speed('tongs')<.05 and
                min(r.points('tongs')[:,2].min(),r.points('tongs/right')[:,2].min())<.005)
