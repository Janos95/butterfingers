"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0091/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13230.96,13237.52 | 13230.96–13237.52 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K ep. 845. Finish sliding the black dryer into
its bag. The plug remains by the drain, with the cord coming out of the mouth.
Start part way through insertion with the left wrist at the rim.
Scale the bag against the copper-ringed 193 mm dryer from dryer_unplug.
Estimate the panels, plain weave, masses, friction, cord stiffness and slack.
A flat counter replaces the vanity.
"""
import numpy as np

from engine.compile import mat_quat
from tools.run import path


def pouch():
    # Two equal pieces of cloth joined at both sides and the toe.
    from engine.sheet_mesh import double
    dx, dy = .034, .32/14
    nx, ny = 10, 14
    numbers = np.arange((nx+1)*(ny+1)).reshape(nx+1,ny+1)
    flat = np.array([[dx*(i-5),dy*j] for i in range(nx+1) for j in range(ny+1)])
    faces = []
    for i in range(nx):
        for j in range(ny):
            a,d,b,c = numbers[i:i+2,j:j+2].ravel()
            faces.extend([(a,b,d),(d,b,c)] if i==0 else [(a,b,c),(a,c,d)])
    seam = np.r_[numbers[0], numbers[-1], numbers[:,-1]]
    net, back = double(flat,np.array(faces),seam,.00064)
    start = np.zeros_like(net[0])
    for i in range(nx+1):
        for j in range(ny+1):
            # The mouth is open around the appliance. Rows near the toe lie flat.
            rise = np.interp(j*8/ny,[0,1,4,6,8],[1,1,.74,.44,0])
            height = rise*np.interp(i,[0,4,8,10],[.12,.12,.078,.078])
            side = max(0,abs(i-5)-3)
            x = np.clip(i-5,-3,3)*dx + np.sign(i-5)*side*np.sqrt(dx**2-(height/4)**2)
            k = numbers[i,j]
            start[k] = x,.09+dy*j,.00045+height*(1-side/4)
            start[back[k]] = x,.09+dy*j,.00045+height*side/4
    mouth = numbers[:,0]
    return net,np.r_[back[mouth[:-1]],mouth[:0:-1]],start


NET, RIM, START = pouch()
# Nozzle forward, handle on the right.
DRY = np.array([[0,-1,0], [-1,0,0], [0,0,-1]])
scene = dict(
    title='Finish sliding the hair dryer into the black bag. Leave the cord trailing out, release the rim so the mouth falls shut and let go with both hands.',
    task='dryer_in_bag', exposure=.9, hands=2,
    objects=[
        dict(name='dryer', model='hair_dryer', at=[-.045,.22,.078], quat=mat_quat(DRY).tolist(), mass=.34, friction=.28),
        dict(name='plug', model='round_plug', at=[.318,.218,.0146], quat=mat_quat(np.array([[1,0,0],[0,0,-1],[0,1,0]])).tolist(), mass=.03, friction=.6),
        dict(name='table', model='table', at=[0,0,0]),
        dict(name='room', model='room', at=[0,0,0])],
    sheets=[dict(name='bag', stuff='shirt', net=NET, start=START, colour=(.021,.022,.029))],
    cables=[dict(name='cord', radius=.0032, density=.044, EI=.00038, friction=.5, step=.018, rgb=(.035,.035,.035),
                 start=dict(to='dryer', at=[.108,-.14,.028], dir=[-.2,-1,0]),
                 end=dict(to='plug', at=[0,0,.052], dir=[0,0,1]),
                 points=[[.105,.11,.049],[.112,.079,.038],[.144,.054,.031],[.159,.022,.018],[.166,-.04,.006],
                         [.183,-.092,.0034],[.224,-.112,.0034],[.274,-.105,.0034],[.31,-.063,.0034],
                         [.33,.008,.0034],[.32,.093,.006]])],
    views=[dict(eye=(.02,-.32,.75), target=(.025,.142,.035), fov=50),
           dict(eye=(-.31,-.47,.35), target=(0,.13,.045), fov=49)])


def demo():
    # Hold the top lip with the left hand while the right gives the rear a push.
    a = np.radians(52)
    L = np.array([[0,-np.cos(a),-np.sin(a)], [0,np.sin(a),-np.cos(a)], [1,0,0]])
    a, b = np.radians([25, 9])
    x = np.array([np.cos(a),np.sin(a),0])
    z = np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
    R = np.column_stack([x, np.cross(z,x), z])
    lip = np.array([-.068,.093,.12045])
    hold = np.array([-.114,.039,.128])
    b = np.radians(54)
    down = L @ np.array([[np.cos(b),0,np.sin(b)], [0,1,0], [-np.sin(b),0,np.cos(b)]])
    left = path([(0,lip,L,.00073), (.18,lip,L,0), (.71,hold,L,0), (1.22,hold,L,0),
                 (1.79,[-.092,.055,.049],down,0), (1.97,[-.070,.097,.021],down,0),
                 (2.18,[-.070,.097,.021],down,.018),
                 (2.45,[-.109,-.020,.055],down,.018),
                 (2.95,[-.181,-.045,.15],down,.032), (4.47,[-.181,-.045,.15],down,.032)])
    p = np.array([-.039,.004,.042])
    q = p+[.002,.155,0]
    # After the left hand lets go, press the top panel flat with the
    # spread fingers of the right hand, then smooth it towards the edge.
    a = np.radians(60)
    press = np.array([[1,0,0], [0,np.cos(a),-np.sin(a)], [0,np.sin(a),np.cos(a)]])
    right = path([(0,p,R,.002), (.15,p,R,.002), (.92,q,R,.002), (1.05,q,R,.002),
                  (1.54,p,R,.002), (1.95,p+[.06,-.09,.095],R,.04),
                  (2.66,[.102,-.042,.15],press,.064),
                  (3.00,[.002,.122,.088],press,.064),
                  (3.30,[.002,.122,.012],press,.064),
                  (3.46,[.002,.122,.012],press,.064),
                  (3.68,[.002,.104,.012],press,.064),
                  (3.94,[.002,.104,.105],press,.064),
                  (4.23,[.072,-.040,.145],press,.064), (4.47,[.072,-.040,.145],press,.064)])
    return np.concatenate([right,left], axis=1)


def success(r):
    cloth = r.sheet('bag')
    p = cloth.p
    rim = p[RIM]
    # Close the opening with a fan for a winding-number containment test.
    cap = np.stack([rim, np.roll(rim,-1,axis=0), np.broadcast_to(rim.mean(0),rim.shape)],1)
    tri = np.concatenate([p[NET[1]], cap])
    def inside(point):
        a,b,c = ((tri-point)/np.linalg.norm(tri-point,axis=2,keepdims=True)).transpose(1,0,2)
        return abs(np.arctan2((a*np.cross(b,c)).sum(1),1+(a*b+b*c+c*a).sum(1)).sum()) > np.pi
    rot, pos = r.frame('dryer')
    test = [[x,0,.038] for x in (.001,.05,.10,.15,.192)] + [[.12,-.08,.032],[.108,-.139,.028]]
    count = sum(inside(pos+rot@v) for v in test)
    area = .5*np.linalg.norm(np.cross(rim,np.roll(rim,-1,axis=0)).sum(0))
    return dict(inside=count==len(test), shut=area < .009, plug_out=not inside(r.frame('plug')[1]),
                released=r.released('dryer') and cloth.let_go(), still=r.speed('dryer') < .03,
                inside_points=count, opening_cm2=1e4*area)
