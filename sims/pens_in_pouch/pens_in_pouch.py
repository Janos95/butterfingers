"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0022/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15910.2,15932.1 | 15910.2–15932.1 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K episode 959. The left hand steadies the
turquoise pouch as the right puts in two black-capped pens, one at a time.
At 9–12 s the loose pen spans 48–50 pixels, about 5 across the caps and 4
across the barrel. Estimate 138 mm long, 13 mm caps and 11 mm barrel.
Use three layers of cloth with a curved cuff. Small flowers approximate
the print. Omit the zip pull, vase and walk up to the table. Estimated
fabric stiffness, pen mass, friction, spacing and clearances.
"""
import numpy as np
from PIL import Image, ImageDraw

from engine.materials import layers
from tools.run import path

X, MOUTH = -.10, .0
PENS = (.115, .181)
W, H, D = 10, 6, 12


def fabric():
    # Two pixels per mm, with the middle of the open hem at (160, 360).
    cloth = Image.new('RGB', (720, 720), '#b5e0e5')
    draw = ImageDraw.Draw(cloth)
    draw.rectangle((0, 0, 720, 382), '#49afa9')
    draw.line((40, 381, 280, 381), '#327e80', 3)
    for x in range(40, 280, 9):
        draw.line((x, 376, x+5, 376), '#c1eee3', 2)
    for x, y, r in ((118, 587, 27), (191, 553, 20), (139, 494, 14)):
        for a in np.arange(6)*np.pi/3:
            u, v = x+r*np.cos(a), y+r*np.sin(a)
            b = .52*r
            draw.ellipse((u-b, v-b, u+b, v+b), outline='#518999', width=3)
        draw.ellipse((x-b, y-b, x+b, y+b), '#f4e1a1', '#518999', 2)
    return np.asarray(cloth), np.full((8, 8, 3), [206, 225, 116], np.uint8), .36


def pouch():
    # A slightly domed top, half-round gussets and a flatter lining.
    # The top lip curves forward over the bottom lip at the open end.
    points, index, triangles = [], {}, []

    def node(i, j, k):
        if (i, j, k) not in index:
            index[i, j, k] = len(points)
            u, h = 2*i/W - 1, k/H
            angle = np.pi*h
            end = max(0, (j-D+2)/2)**2
            lip = max(0, 1-j/2)**2
            x = u*(.044 + .013*np.sin(angle))*(1-.18*end)
            y = .014*j - .008*lip*h*(1-u*u) - .006*end*u*u
            height = .022 + (.007 + .005*lip)*(1-u*u)
            z = .0014 + .5*height*(1-np.cos(angle))*(1-.24*end)
            points.append([X+x, MOUTH+y, z])
        return index[i, j, k]

    def face(a, b, c, d):
        triangles.extend([(a,b,c), (c,d,a)])

    for j in range(D):
        for i in range(W):
            face(node(i,j,H), node(i+1,j,H), node(i+1,j+1,H), node(i,j+1,H))
            face(node(i,j,0), node(i,j+1,0), node(i+1,j+1,0), node(i+1,j,0))
        for k in range(H):
            face(node(W,j,k), node(W,j+1,k), node(W,j+1,k+1), node(W,j,k+1))
            face(node(0,j,k), node(0,j,k+1), node(0,j+1,k+1), node(0,j+1,k))
    for i in range(W):
        for k in range(H):
            face(node(i,D,k), node(i,D,k+1), node(i+1,D,k+1), node(i+1,D,k))
    p, tri = np.array(points), np.array(triangles)
    return dict(name='pouch', stuff=layers('denim', 3, sewn=True), net=(p, tri),
                start=p, faces=fabric())


scene = dict(
    title='Put both pens fully inside the soft blue pouch through its open end, then let go',
    task='pens_in_pouch', exposure=1.84, hands=2,
    objects=[dict(name=name, model='pouch_pen',
                  at=[x,.050,.0066], quat=[2**-.5,0,0,2**-.5], mass=.012, friction=.45)
             for x, name in zip(PENS, ('pen1','pen2'))] + [
        dict(name='table', model=('dark_table', dict(walnut=True)), at=[0,0,0], yaw=-90),
        dict(name='room', model='work_hall', at=[0,0,0])],
    sheets=[pouch()],
    views=[dict(eye=(.04,-.51,.46), target=(0,.012,.015), fov=49),
           dict(eye=(.096,-.448,.165), target=(-.055,.039,.017), fov=43)])


def success(r):
    # A ray from each end and the middle must meet fabric on both sides.
    # Vertical rays also reject pens lying on or underneath a folded pouch.
    cloth = r.sheet('pouch')
    a, b, c = cloth.p[cloth.tri].transpose(1, 0, 2)
    u, v = b-a, c-a
    det = u[:,0]*v[:,1] - u[:,1]*v[:,0]
    def inside(q):
        x, y = (q-a)[:,:2].T
        with np.errstate(divide='ignore', invalid='ignore'):
            s = (x*v[:,1]-y*v[:,0])/det
            t = (y*u[:,0]-x*u[:,1])/det
            hit = (s >= 0) & (t >= 0) & (s+t <= 1)
        z = a[hit,2] + s[hit]*u[hit,2] + t[hit]*v[hit,2]
        return bool((z < q[2]).sum()%2 and (z > q[2]).sum()%2)

    def in_pouch(name):
        m, p = r.frame(name)
        return all(inside(p+d*m[:,2]) for d in np.linspace(-.068,.068,7))
    return dict(first_inside=in_pouch('pen1'), second_inside=in_pouch('pen2'),
                let_go=r.released('pen1','pen2'),
                still=max(r.speed('pen1'), r.speed('pen2')) < .025)


def demo():
    # One hand braces the closed end. Carry each pen by its rear barrel,
    # slide the cap in first, then push the exposed end past the cuff.
    down = np.eye(3)
    a = np.radians(28)
    tilted = np.array([[1,0,0], [0,np.cos(a),-np.sin(a)], [0,np.sin(a),np.cos(a)]])
    right = []
    def key(dt, x, y, z, width, rotation=down):
        right.append(((right[-1][0] if right else 0)+dt, (x,y,z), rotation, width))

    for i, x in enumerate(PENS):
        lane = X + (-.019 if i == 0 else .019)
        key(.55 if i else 0, x, .013, .110, .042)
        key(.54, x, .013, .00895, .042)
        key(.37, x, .013, .00895, .009)
        key(.15, x, .013, .00895, .009)
        key(.29, x, .013, .061, .009)
        key(.76, lane, -.141, .061, .009)
        key(.30, lane, -.130, .015, .009)
        key(.58, lane, -.031, .015, .009)
        key(.33, lane, -.031, .015, .028)
        key(.21, lane, -.034, .057, .028)
        key(.45, lane, -.103, .056, .038, tilted)
        key(.38, lane, -.103, .056, .001, tilted)
        key(.25, lane, -.103, .012, .001, tilted)
        key(.65, lane, -.004, .012, .001, tilted)
        key(.15, lane, -.004, .012, .001, tilted)
        key(.40, lane, -.090, .017, .001, tilted)
        key(.47, lane, -.090, .11, .001)
        key(.42, lane, -.090, .11, .042)
    end = right[-1][0]+.4
    key(.4, X+.045, -.119, .155, .042)
    left = [(t, (X,.177,z), down, .024) for t,z in
            [(0,.134), (.70,.015), (end-.8,.015), (end-.2,.134), (end,.134)]]
    return np.concatenate([path(right, soft=.024), path(left, soft=.024)], axis=1)
