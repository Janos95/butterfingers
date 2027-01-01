"""Source: https://huggingface.co/datasets/EgoSteer/EgoSteer-RealWorld/resolve/main/videos/observation.images.chest/chunk-001/file-649.mp4#t=36.367,48.767 | 36.367–48.767 s | Licence: Apache-2.0

EgoSteer-RealWorld, episode 50026, 0–12.4 s, head and chest views.
Swing the partly open clear cover back, pinch one sealed edge from the full row
and lay the packet down beside the carton. Estimates from a 64 mm wrapper
width, 198 mm box, 71 mm sachet height and about 20 sachets. Masses, friction,
fold resistance and variations in the angles of the seals are estimates.
The 24 degree lid holds its weight on its crease, about .01 Nm.
Flexible, compressible sheets have a thicker centre where the tea sits.
"""
import numpy as np
from engine.materials import loose, hinge, SHEETS
from engine.soft import grid
from tools.run import path

lean = [6, 8, 9, 5, 1, -4, 2, 7, 8, -1, -9, -8, 0, 8, 5, 2, -3, -4, -7, -6]
packets = [f'tea{i}' for i in range(len(lean))]

# Approximate 3.5 g foil packet and fill. The top strip bends more easily.
SHEETS['tea fill'] = dict(SHEETS['paper'], weight=1.1, along=1.5e4, across=1.5e4, both=3000.,
                          shear=5500., bend=(.002,.002), half=.00495, core=.001,
                          firm=3500., press=1e9, side=1e8, mu=.3, crease=0.)
SHEETS['tea seal'] = dict(SHEETS['tea fill'], weight=.29, half=.00085, core=.00018,
                          firm=6e4, bend=(.00045,.00045))


def sachet(i, name, angle):
    flat, tri = grid((.060,.065), .015)
    y,z = flat.T
    z = z+.0325
    tip = np.maximum(0,z-.04875)
    a = np.radians(angle)
    p = np.column_stack([tip*np.sin(a), y, z+tip*(np.cos(a)-1)])
    p += [(i-9.5)*.00972,.001*np.sin(i*2.),.0062]
    edge = np.flatnonzero(z[tri].mean(1)>.049)
    return dict(name=name, stuff='tea fill', net=(p,tri), patches={'tea seal':edge},
                at=[0,0,0], colour=(.035,.48,.10), rough=.4)


scene = dict(
    sheets=[sachet(i, name, a) for i,(name,a) in enumerate(zip(packets,lean))],
    title='Open the clear lid, take one green tea packet out and lay it flat beside the box. Leave the rest inside.',
    task='tea_packet_out', exposure=1.35,
    objects=[
        dict(name='carton', model='tea_carton', at=[0,0,.0001], **loose('plastic', .068),
             joints=dict(lid=hinge(.021,.09,'fold',angle=24,mu=.25,friction=.011))),
        dict(name='mat',model=('block',dict(size=(.88,.74,.003), r=.001, rgb=(.13,.29,.37), rough=.86)),at=[0,0,-.003]),
        dict(name='table', model='table', at=[0,-.19,-.003]),
        dict(name='room', model=('room',dict(rack=False)), at=[0,0,0])],
    views=[dict(eye=(-.12,-.42,.46),target=(0,.03,.05),fov=43),
           dict(eye=(.21,-.31,.24),target=(0,0,.065),fov=47)])


def demo():
    down = np.eye(3)
    def tilt(deg):
        c,s = np.cos(np.radians(deg)),np.sin(np.radians(deg))
        return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    return path([(0,(-.23,-.15,.24),tilt(25),.045),
                 (1,(-.015,-.09,.10),tilt(58),.009),
                 (1.45,(-.015,-.049,.092),tilt(58),.009),
                 (1.8,(-.015,-.034,.119),tilt(50),.009),
                 (2.2,(-.015,-.009,.154),tilt(30),.009),
                 (2.6,(-.015,.042,.168),tilt(8),.009),
                 (3.1,(-.015,.1,.124),down,.009),
                 (3.32,(-.015,.107,.099),down,.009),
                 (3.78,(-.015,.112,.19),down,.01),
                 (4.2,(.0244,0,.13),down,.008),
                 (4.7,(.0244,0,.0728),down,.008),
                 (4.95,(.0244,0,.0728),down,0.),
                 (5.2,(.0244,0,.0728),down,0.),
                 (6.1,(.0244,0,.191),down,0.),
                 (7.,(-.154,.09,.112),down,0.),
                 (7.42,(-.154,.09,.074),down,0.),
                 (7.78,(-.194,.09,.061),down,0.),
                 (8.11,(-.194,.09,.061),down,.032),
                 (8.5,(-.19,.08,.17),down,.04),
                 (9.,(-.21,.08,.21),down,.04)])


def success(r):
    inside = []
    for name in packets:
        x,y,z = r.local(r.sheet(name).p.mean(0), 'carton')
        if abs(x)<.098 and abs(y)<.037 and 0<z<.073:
            inside.append(name)
    outside = set(packets)-set(inside)
    laid = False
    if len(outside)==1:
        name, = outside
        c = r.sheet(name)
        p = c.p
        xy = r.local(p, 'carton')[:,:2]
        laid = (c.touches('mat') and p[:,2].max()<.026 and
                np.all((abs(xy[:,0])>.099) | (abs(xy[:,1])>.037)) and
                np.linalg.norm(xy.mean(0))<.26 and c.let_go() and c.still()<.006 and c.lifted()>.067)
    return dict(opened=r.angle('carton/lid')>90, upright=r.tilt('carton')<15,
                one_out=len(outside)==1, laid_flat=laid, count_out=len(outside))
