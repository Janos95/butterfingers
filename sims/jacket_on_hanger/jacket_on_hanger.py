"""Source: https://huggingface.co/datasets/agibot-world/AgiBotWorld2026/blob/main/ReinforcementLearning/Home/task_12208/ExpertDemonstration/16835201_16837066.tar.gz | episode 50, 3–36 s | Licence: CC BY-NC-SA 4.0

AgiBot World 2026, task 12208, top_head. Fit a white hanger into both shoulders of an open jacket.
Estimates from a presumed 37 cm hanger: width, sleeve taper, opening, 85 g moulded plastic.
Stand-ins: firm white tabletop for bedding, double denim for lined fabric, no zipper teeth.
Start with both fronts turned out to expose the pale lining, combining the openings made
separately by the operator and the arms in the clip. Our motion.
"""
from pathlib import Path
import numpy as np
from engine.materials import SHEETS, layers, loose

CLOTH = layers('denim', 2)
HALF = SHEETS[CLOTH]['half']
NECK = .20


def jacket():
    # Three pieces. Share nodes along the shoulders, sleeves and sides only.
    p, start, tri, colour, flat, parts = [], [], [], [], [], {}
    seam = {}
    front = []
    for sign in (0, 1, -1):
        ids = {}
        for j in range(13):
            end = 6 if j > 4 else 11
            for i in range(-end if not sign else 0, end+1):
                x = abs(i)*.044
                d = j*.042
                if i and abs(i) > 6:
                    s = (abs(i)-6)/5
                    d += s*(.13-.067*j/4)
                d += .04*max(0, min(1, (abs(i)-2)/4))
                if sign and i < 2:
                    x = .088-(2-i)*min(.039, j*.014)
                    if j == 0:
                        continue
                x *= sign or np.sign(i)
                key = (i*(sign or 1), j)
                sewn = (j == 0 and abs(i) >= 2 or j == 4 and abs(i) >= 6 or abs(i) == 6 and j > 4)
                if sewn and sign:
                    ids[i,j] = seam[key]
                    continue
                ids[i,j] = k = len(p)
                if sewn:
                    seam[key] = k
                z = HALF*(0 if sewn else 1 if sign else -1)
                p.append((x, NECK-d, z))
                a, b, h = x, d, z+2*HALF+.0002
                if sign:
                    u = (.088+.30*d-abs(x))/(1+.30**2)
                    if u > 0:
                        a += sign*1.995*u
                        b -= .30*1.995*u
                        h += .002+.08*u
                start.append((a, NECK-b, h))
        if not sign:
            parts['neck'] = [ids[i,0] for i in range(-2,3)]
        else:
            parts['right' if sign>0 else 'left'] = [ids[0,j] for j in range(1,13)]
        for (i,j), a in ids.items():
            b,c,e = [ids.get(k) for k in ((i+1,j),(i+1,j+1),(i,j+1))]
            faces = [(a,e,c),(a,c,b)]
            if sign and j == 0 and i == 2:
                faces.extend((a,ids[l,j+1],ids[l+1,j+1]) for l in range(i))
            for f in faces:
                if None in f:
                    continue
                if sign != 1:
                    f = f[::-1]
                tri.append(f)
                xy = np.asarray([p[k][:2] for k in f])
                flat.append(xy if sign else xy*[1,-1])
                if sign:
                    front.append(len(tri)-1)
                colour.append((.87,.84,.74) if not sign and -6 <= i < 6 else
                              (.12,.22,.23) if sign and i == 0 or abs(i+.5)>10 else (.045,.109,.119))
    return (np.array(p), np.array(tri), np.array(flat)), np.array(start), np.array(colour), parts, np.array(front)


NET, START, COLOUR, PARTS, FRONT = jacket()
saved = Path(__file__).with_suffix(".npz")
if saved.exists():
    START = np.load(saved)["start"]
scene = dict(
    title='Fit the white hanger inside the open jacket. Slip both ends under the front panels at the shoulders, above the lining, with the hook sticking out through the neck. Leave it lying flat and let go.',
    task='jacket_on_hanger', hands=2, exposure=.85,
    objects=[dict(name='hanger', model='jacket_hanger', at=[0, -.086, .009], **loose('plastic', .085)),
             dict(name='bed', model=('table',dict(x0=-.52,x1=.52,y0=-.42,y1=.48,white=True)), at=[0,0,0]),
             dict(name='room', model='room', at=[0,0,0])],
    sheets=[dict(name='jacket', stuff=CLOTH, net=NET, start=START, colour=COLOUR, parts=PARTS)],
    views=[dict(eye=(0,-.54,.97), target=(0,.01,0), fov=59)])


def demo():
    from tools.run import path
    R = np.array([[0,-1,0],[1,0,0],[0,0,1]])
    def hand(s):
        return path([(t,[s*.095,y,z],R,gap) for t,y,z,gap in [
            (0,-.176,.07,.034),(.23,-.176,.012,.034),(.42,-.176,.012,.016),
            (1.28,.096,.012,.016),(1.44,.096,.012,.026),(1.69,.096,.09,.034),(2.10,.096,.09,.034)]])
    return np.concatenate([hand(1),hand(-1)],axis=1)


def enclosed(p, sign):
    """Look through three places along the shoulder rail, in hanger coordinates.
    A front must cover the rail, and its back lining must lie below it."""
    a, b, c = p[NET[1]].transpose(1,0,2)
    u, v = b-a, c-a
    def det(q,t):
        return q[:,0]*t[:,1]-q[:,1]*t[:,0]
    den = det(u,v)
    front = np.zeros(len(a), bool)
    front[FRONT] = True
    side = NET[0][NET[1],0].mean(1)*sign > 0
    count = 0
    for x,y in ((.127,-.026),(.161,-.043),(.179,-.064)):
        w = [sign*x,y,0]-a
        with np.errstate(divide='ignore', invalid='ignore'):
            m,n = det(w,v)/den, det(u,w)/den
            z = a[:,2]+m*u[:,2]+n*v[:,2]
        hit = (m>=0)&(n>=0)&(m+n<=1)
        if np.any(hit & front & side & (z>.004)) and np.any(hit & ~front & (z<-.004)):
            count += 1
    return count


def success(r):
    cloth = r.sheet('jacket')
    p = r.local(cloth.p, 'hanger')
    neck = p[PARTS['neck']].mean(0)
    left, right = [enclosed(p,s) for s in (-1,1)]
    return dict(left_shoulder=left>=2, right_shoulder=right>=2,
                hook_at_neck=abs(neck[0])<.065 and -.025<neck[1]<.060,
                flat=r.points('hanger')[:,2].max()<.05 and r.frame('hanger')[0][1,1]>.85,
                still=cloth.still()<.009 and r.speed('hanger')<.05,
                released=r.released('hanger') and cloth.let_go(),
                left_hits=left, right_hits=right, neck_x_mm=neck[0]*1000, neck_y_mm=neck[1]*1000)
