"""Source: https://holoassist.github.io/ (dataset) | 118–138.1 s | Licence: CDLA-Permissive-2.0

HoloAssist R062-15July-circuit-breaker 118–138.1 s CDLA-Permissive-2.0.
Small relay seen between metal unit and white contactor. 20 x 30 mm from
table_40 #23, depth and asymmetric blade layout inferred. Wire bundles
fixed outside the slot. Estimated bronze leaves. First pose holds rear of relay.
"""
import numpy as np

scene = dict(
    task='R062-15July-circuit-breaker', exposure=1.35, holding=.03104,
    title='Seat the amber relay fully in the black socket between the metal box and the white contactor, white mark up. Let go and leave it in place.',
    objects=[dict(name='relay', model='socket_relay', at=[.078, -.142, .101], mass=.026, friction=.38),
             dict(name='panel', model='relay_panel', at=[0, 0, .115]),
             dict(name='desk', model='relay_bench', at=[0, 0, 0])],
    views=[dict(eye=(-.048, -.475, .217), target=(.029, -.063, .127), fov=45),
           dict(eye=(.245, -.46, .246), target=(.035, -.063, .115), fov=47)])


def success(r):
    rot, pos = r.frame('relay')
    # Four extreme pins must enter, housing face flush at both ends.
    p = np.array([[x, y, z] for x in (-6, 6) for z in (-11, 9) for y in (0, 7)])
    error = r.local(p @ rot.T*.001 + pos, 'panel')*1000 - p
    return dict(seated=np.all(abs(error) < [.24, .5, .24]),
                released=np.linalg.norm(r.points('relay', 'hand'), axis=1).min() > .03,
                still=r.speed('relay') < .02)


# Concealed bronze strips. The bearing is 3 mm behind the front face.
from engine.spring_contacts import contact_bank
from engine.materials import MU

scene['physics'] = dict(iterations=16)
scene['sheets'] = contact_bank(
    'blade', [[x*.001, .003, .115+z*.001] for x in (-6,6) for z in (-11,-4,3,9)],
    [0,1,0], [0,0,1], gap=.0002, length=.005, width=.0018, thickness=.00015,
    material=dict(young=110e9, density=8800, nu=.34, mu=MU['metal'], radius=.00025))
