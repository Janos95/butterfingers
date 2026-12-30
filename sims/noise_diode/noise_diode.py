"""Source: https://archive.org/details/teardown_and_power_up_rohde_and_schwarz_noise_generator_EN | 541.5–549.5 s | Licence: CC BY-SA 4.0

Mees, Power up and tear down of a Rohde & Schwarz SKTU
BN 4151/2/5 noise generator, CC BY-SA 4.0, 541.5–549.5 s, https://archive.org/details/teardown_and_power_up_rohde_and_schwarz_noise_generator_EN
6718eaab-29ef-47e8-885f-6fe56d31cbbb. Starts in hand as at 543 s.

5722 envelope 18x47 mm (r-type.org/exhib/abo0067.htm), B7G pin diameter
1.02, PCD 9.525 (enrylab.it/en/zoccoli/b7g), estimated 6.5 mm protrusion.
In native 1920x1080 frames 541.85 and 549.51, glass 89 px, collar 111 px
outside, ~102 inside, ~126 high, tip ~101 above it. At ~4.9 px/mm and
allowing for tilt: bore 20.6, collar 26.5 above ceramic. The socket is
hidden. Reference Commons Septal (miniature 7-pin) ceramic tube socket
02.jpg, 960 px. Median hole width 39 px, pin spacing 87.6 px = 3.645 mm,
so 1.61 mm holes, ~0.295 radial play. Gap azimuth and hand yaw estimated.
STAND-IN: rigid drilled ceramic with friction, no terminal spring preload.
Own Franka path. Unrelated wiring omitted. Generator and meter stationary.
"""
import numpy as np
from engine.materials import loose

SEAT=np.array([.48,0,.145])
scene=dict(
    title='Fit the glass tube into the brass collar of the noise generator. Seat all seven pins fully in the socket, let go and move the hand clear.',
    task='noise_diode',exposure=.58,holding=.018,
    objects=[dict(name='diode',model='noise_diode',at=[.545,-.042,.231],
                  yaw=34,**loose('glass',.009)),
             dict(name='generator',model='noise_generator',at=SEAT.tolist())],
    views=[dict(eye=(.689,-.399,.445),target=(.49,0,.175),fov=40),
           dict(eye=(.427,-.372,.407),target=(.49,0,.175),fov=43)])


def success(r):
    R,p=r.frame('diode')
    a=np.arange(1,8)*np.pi/4
    centres=np.column_stack((np.cos(a),np.sin(a),np.zeros(7)))*.0047625
    tips=p-SEAT+centres@R.T-.0065*R[:,2]
    return dict(aligned=np.linalg.norm((tips-centres)[:,:2],axis=1).max()<.00036,
                seated=tips[:,2].max()<-.006 and tips[:,2].min()>-.0069,
                released=np.linalg.norm(r.frame('hand')[1]-p)>.075)
