"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 484–584 s | Licence: CC BY 4.0

Press the row of wired contacts and the small board into an open power strip. HomER v2, video 745, 484 to 584 s (CC BY 4.0). a chain of five steps.

In the film two hands lay the wired row over the housing (to 541 s) and then press contact after contact into its slots, and the board into its tray. This begins after the
laying: four contacts sit already, four lie crooked on top of their slots, the board on the edge of its tray. All hang on one wire: a contact that is lifted too high pulls its
neighbour out again, one that is pressed in tilts the next one, and the board draws at the last.
Each foot of a contact is 9.4 mm long in a slot of 9.0 mm: a springy side (a slide of its own, 2.5 N/mm) gives way; pushed in crooked it stands 1 to 5 mm too high.

Guessed or left out: sizes from the pictures, the depth, the springs, the weights; the second (blue) wire of the row, only its last piece to the board is there; the first four contacts
are one piece with the housing (the engine joins at most 16 bodies in one chain). In the film the housing lies free on the table too.
"""
import numpy as np
from engine.materials import loose

X = .47
ROW_X = [-67+42*i+s*9.5 for i in range(4) for s in (-1, 1)]    # mm, the contacts along the case
LEAF = dict(mass=.001, stiffness=2500., rest=.0002, damping=2., friction=0., mu=.3)    # the springy side of a foot: 1.5 N when it is .4 mm in
OFF = {4: (-2, 2, 5), 5: (1, -2, -4), 6: (.8, 1.2, 1), 7: (.6, 1.2, 3)}    # mm, mm, degrees from the slots
at = lambda i: [X+(ROW_X[i]+OFF[i][0])*.001, OFF[i][1]*.001, .0162]
objects = [dict(name='case', model='row_case', at=[X, 0, .00005], **loose('plastic', .18)),
           dict(name='board', model='row_board', at=[X+.1045, .003, .0148], yaw=6, **loose('plastic', .017)),
           dict(name='table', model='fan_table', at=[.45, 0, 0], yaw=90), dict(name='room', model='assembly_room', at=[.45, 0, 0], yaw=90)]
objects += [dict(name=f'contact{i}', model='row_contact', at=at(i), yaw=OFF[i][2], **loose('metal', .0034),
                 joints=dict(front=LEAF, back=LEAF)) for i in OFF]


def end(name, x, y, z, d): return dict(to=name, at=[x*.001, y*.001, z*.001], dir=[d, 0, 0])


def frame(name):
    o = next(o for o in objects if o['name'] == name); c, s = np.cos(np.radians(o.get('yaw', 0))), np.sin(np.radians(o.get('yaw', 0)))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array(o['at'])


cables = []
for s, color in ((1, (.06, .16, .43)), (-1, (.72, .10, .07))):
    for i in range(3, 8):
        if s > 0 and i < 7: continue
        a = end('case', ROW_X[3]+1.6, s*22, 17.6, 1) if i == 3 else end(f'contact{i}', 1.6, s*22, 15.6, 1)
        b = end('board', -12, s*21, 3.2, -1) if i == 7 else end(f'contact{i+1}', -1.6, s*22, 15.6, -1)
        (A, p), (B, q) = frame(a['to']), frame(b['to']); p, q = A@a['at']+p, B@b['at']+q; f = lambda u: (1-u)**3*p+3*u*(1-u)**2*(p+[.006, 0, .011])+3*u*u*(1-u)*(q+[-.006, 0, .011])+u**3*q
        a['dir'], b['dir'] = (A.T@[.006, 0, .011]).tolist(), (B.T@[-.006, 0, .011]).tolist()
        cables.append(dict(name=f'wire{s}_{i}', radius=.001, density=.009, EI=1e-6, step=.0055, rgb=color,
                           start=a, end=b, points=[f(u).tolist() for u in (.25, .5, .75)]))
cables.append(dict(name='lead', radius=.0033, density=.06, EI=.0005, step=.012, rgb=(.05, .05, .05), start=end('case', -120, 0, 10, -1),
                   points=[[X-.150, 0, .010], [X-.19, .03, .0035], [X-.22, .16, .0035]]))
scene = dict(title='Put the inside of the open power strip in its place: all four loose brass contacts on the wire pressed all the way down into their slots, level with the four that are already in, and the small green board flat in its lilac tray', task='contact_row', exposure=.8, physics=dict(substeps=5, searches=5, cable_loops=1), objects=objects, cables=cables,
             views=[dict(eye=(.62, -.36, .36), target=(X+.03, 0, .01), fov=45), dict(eye=(.80, .22, .30), target=(X+.05, 0, .01), fov=48)])


def success(r):
    out = {}
    for i in OFF:
        R, t = r.frame(f'contact{i}'); p = np.array([1e3*r.local(t+R@np.array([0, y*.001, 0]), 'case') for y in (-22, 22)])
        out[f'z{i}'], out[f'contact{i}'] = float(p[:, 2].max()-2), bool((abs(p-[[ROW_X[i], y, 2] for y in (-22, 22)]) <= [1., .8, .8]).all())
    R, t = r.frame('board'); p = np.array([1e3*r.local(t+R@np.array([x*.001, y*.001, 0]), 'case') for x in (-15.5, 15.5) for y in (-26.5, 26.5)])
    out['zb'], out['board'] = float(p[:, 2].max()-12), bool((abs(p[:, 2]-12) < .8).all())
    return dict(out, upright=r.tilt('case') < 5, still=max(r.speed(n) for n in ['case', 'board']+[f'contact{i}' for i in OFF]) < .02,
                let_go=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ['board']+[f'contact{i}' for i in OFF]) > .01)
