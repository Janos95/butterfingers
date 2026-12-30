"""Source: https://holoassist.github.io/ (dataset) | 122.3–126.6 s | Licence: CDLA-Permissive-2.0

HoloAssist z124-aug-10-22-dslr 122.3–126.6 s, CDLA-Permissive-2.0.
Camera about 5.7 SD widths across, lens about 3.3. Empty battery bay,
open door, spare SD and battery. Strap omitted. Socket hidden by fingers:
estimate .20/.24 mm total play, 2 mm proud, 1 mm overtravel and 4.5 mm
ejection. Grouped contact drag on carriage per push_slot bench, no
individual contacts. Own Franka path, hand-only footage.
"""
import numpy as np
from engine.materials import loose, hinge, catch

card = ('block', dict(size=(.0021, .024, .032), r=.00015, rgb=(.16,.17,.21)))
scene = dict(task='dslr_eject', exposure=.65, clearance=.1,
    title='Take the memory card out of the camera and set it down flat on the table without dropping it. Leave the camera standing on its lens.',
    objects=[
        dict(name='camera', model='camera', at=[0,0,0], **loose('plastic',1.2),
             joints=dict(shoe=dict(mass=.003, friction=.5, damping=20., stiffness=300.,
                                   rest=2/300, **catch(1.5, toggle=True, bottom=-.001)),
                         door=hinge(.008,.042,'stiff'))),
        dict(name='card', model=card, at=[.034,0,.129], **loose('plastic',.002)),
        dict(name='battery', model=('block',dict(size=(.052,.036,.018),r=.002,rgb=(.09,.09,.11))),
             at=[.178,.078,0], yaw=-25, **loose('plastic',.065)),
        dict(name='spare', model=('block',dict(size=(.032,.024,.0021),r=.00015,rgb=(.13,.13,.15))),
             at=[.152,-.005,0], yaw=-18, **loose('plastic',.002)),
        dict(name='desk', model='white_desk', at=[0,0,0]),
        dict(name='room', model='loft', at=[0,0,-.75])],
    views=[dict(eye=(.25,-.38,.54),target=(.065,0,.105),fov=39),
           dict(eye=(-.16,-.36,.5),target=(.035,0,.15),fov=36)])


def success(r):
    p = r.points('card')
    return dict(on_table=p[:,2].min()>-.001 and p[:,2].max()<.0035 and
                (abs(p[:,:2]) < [.4,.315]).all(), standing=r.tilt('camera')<5,
                still=r.speed('card')<.02, put_down=r.falls('card')<1.3,
                released=np.linalg.norm(r.points('card','hand'),axis=1).min()>.04)
