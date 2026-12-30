"""Source: https://rh20t.github.io/ (dataset) | 0.1–15.9 s | Licence: CC BY-SA 4.0

RH20T cfg2 episode 144, task_0128_user_0007_scene_0001 (CC BY-SA 4.0).
Wrist enlargement: port ~30 px long (12.4 mm), puck ~137 px, wood ~145 px,
centres ~335 px apart. Heights, cable endpoints and masses estimated. Hub free.
Assume a 0.3 mm shield, 0.2 mm play per
side and four stainless retention springs. No electrical test.
"""
import numpy as np
from engine.materials import loose
from engine.spring_contacts import shield_contacts

scene = dict(
    title='Insert the black USB plug between the wooden blocks fully into the white hub and let go',
    task='usb_plug_in_hub', exposure=.55,
    objects=[
        dict(name='plug', model='usb_connector', at=[.45,0,.0001], **loose('plastic', .009)),
        dict(name='hub', model='wooden_usb_hub', at=[.59,0,.0001], **loose('plastic', .047)),
        dict(name='end', model='usb_weight', at=[.47,-.171,.0001], **loose('plastic', .034)),
        *[dict(name=name, model='usb_block', at=[x,0,.0001], **loose('wood', .0585))
          for name, x in [('left',.4145), ('right',.4855)]],
        dict(name='desk', model='usb_desk', at=[0,0,0]),
        dict(name='room', model=('loft', dict(x0=-2., x1=2., y0=-2., y1=1.)), at=[0,0,-.81])],
    sheets=shield_contacts('leaf', [.59, 0, .01635], [0, 0, -1], [1, 0, 0], parent='hub'),
    cables=[
        dict(name='lead', radius=.0019, density=.023, EI=.00010, friction=.6, step=.010, rgb=(.025,)*3,
             start=dict(to='plug', at=[0,0,.042], dir=[0,0,1]),
             end=dict(to='end', at=[0,.015,.01], dir=[0,1,0]),
             points=[[.45,-.008,.067],[.45,-.033,.077],[.452,-.071,.064],[.46,-.12,.022]]),
        dict(name='feed', radius=.002, density=.026, EI=.00021, friction=.6, step=.012, rgb=(.88,)*3,
             start=dict(to='hub', at=[.028,0,.011], dir=[1,0,0]),
             end=dict(to='world', at=[.29,.31,.0021], dir=[1,0,0]),
             points=[[.67,.007,.004],[.72,.05,.0021],[.73,.16,.0021],[.64,.27,.0021],[.48,.31,.0021]])],
    views=[dict(eye=(.71,-.44,.48), target=(.52,-.03,.02), fov=38),
           dict(eye=(.39,-.19,.49), target=(.52,0,.02), fov=37)])


def success(r):
    R, p = r.frame('plug')
    # Allow 20 microns of contact solver overlap at the shield edges.
    corners = np.array([[x,y,z] for x in (-.00225,.00225) for y in (-.006,.006) for z in (0,.011)])
    q = r.local(corners @ R.T+p, 'hub')
    return dict(seated=np.all(np.abs(q[:,:2]) <= [.00247,.00622]) and .0107 <= q[::2,2].min()
                and q[::2,2].max() <= .012, keyed=np.trace(R.T @ r.frame('hub')[0]) > 2.9,
                released=r.released('plug', hands=('hand',), clearance=.01), still=r.speed('plug') < .02)
