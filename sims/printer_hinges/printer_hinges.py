"""Source: https://archive.org/details/youtube-F9kSnnj8_ns | 1498.5–1510.5 s | Licence: CC BY 3.0

Internet Archive youtube-F9kSnnj8_ns, 1498.5–1510.5 s, CC BY 3.0.
Own path from the moment the lid is held upright. Estimates from A4 glass.
The two friction hinges turn on the loose cover. Their feet only touch the printer by contact.
"""
import numpy as np

scene = dict(title='Lower both hinge feet of the lid into their sockets on the printer, close the lid and let go.',
             task='ia6_3', hands=2, holding=.016, head=[0,-.6,.7],
             objects=[dict(name='scanner',model='twin_scanner',at=[0,0,0]),
                      dict(name='cover',model='twin_cover',at=[.018,-.056,.211],mass=.31,friction=.65),
                      dict(name='table',model='table',at=[0,-.19,0]),
                      dict(name='room',model='room',at=[0,0,0])],
             views=[dict(eye=(.04,-.87,.64),target=(0,-.05,.22),fov=49),
                    dict(eye=(-.55,-.48,.52),target=(0,0,.16),fov=38)])


def success(r):
    rot, p = r.frame('cover')
    checks = {}
    for name,x in [('west',-.125),('east',.125)]:
        foot, q = r.frame('cover/'+name)
        bottom = q-.04*foot[:,2]
        checks[name+'_seated'] = np.max(np.abs(bottom[:2]-[x,0])) < .0016 and .087 < bottom[2] < .091
    return dict(**checks, closed=rot[1,2] < -.999 and abs(p[2]-.128)<.003,
                released=r.released('cover'),
                height=p[2], angle=r.tilt('cover'))
