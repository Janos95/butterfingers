"""Source: https://commons.wikimedia.org/wiki/File:Using_a_Microscope_-_Work_by_the_C3BC_consortium_-_CC-BY-3.0.webm | 36.5–50.5 s | Licence: CC BY 3.0

Courtney Harrington / C3BC consortium, Using a Microscope, 36.5–50.5 s, CC BY 3.0.
Own path. 75 x 25 x 1 mm slide already in the right hand, just before insertion.
Spring force, rail height and clearance estimated. Simplified optics and stage.
"""
import numpy as np

scene=dict(title='Hold the spring finger open, set the glass slide flat against both stops under the microscope and let the finger close against it. Let go with both hands.',
           hands=2,holding=.025,head=[0,-.42,.5],task='wc6_10',
           objects=[dict(name='scope',model='slide_scope',at=[0,0,0]),
                    dict(name='slide',model='glass_specimen',at=[.103,-.0015,.163],mass=.0047,friction=.42),
                    dict(name='table',model='table',at=[0,-.19,0]),dict(name='room',model='room',at=[0,0,0])],
           views=[dict(eye=(.05,-.48,.34),target=(0,0,.15),fov=43),
                  dict(eye=(.005,-.245,.239),target=(0,0,.15),fov=40)])


def success(r):
    rot,p=r.frame('slide')
    angle=r.angle('scope/finger')
    return dict(flat=.1448 < p[2] < .14535 and rot[2,2] > .9999,
                against_stops=abs(p[0]) < .001 and abs(p[1]) < .0006 and rot[0,0] > .9997,
                clamped=abs(angle) < 1.4, angle=angle,
                released=r.released('slide', 'scope/finger'),
                x=p[0], y=p[1])
