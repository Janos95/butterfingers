"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0181/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17895.640,17906.880 | 17895.640–17906.880 s | Licence: CC BY 4.0

Pull the hair dryer's plug out of a power strip and lay it on the table. Recording: hifi_unplug_the_hair_dryer_plug_from_the_power_strip.

The jaws close on the slim neck of the round plug (6.5 s), pull it straight up (7.0 s), carry it to the front and drop it (8.6 s). The strip follows from its lamp, its slots and its edges
in frames of the glove camera from 5 to 9 s, the plug from the grip and its outline. The strip is loose, as it was there: it was dragged along by about 8 mm.
Guesses: the strip's mass, the blades' grip, and the cord's stiffness and way on the table (the bundled part of it is left out)."""
import numpy as np

SPOT, YAW, H = np.array([.0050, .2015]), 157., .028      # the slots the plug sits in; direction along the strip, away from its lamp
a = np.radians(YAW)
turn = np.array([[np.cos(a-np.pi/2), -np.sin(a-np.pi/2)], [np.sin(a-np.pi/2), np.cos(a-np.pi/2)]])
spot = lambda x, y, z: [*(SPOT+turn @ [x, y]).tolist(), z]
r = .0032

scene = dict(
    title='Unplug the hair dryer', task='hifi_unplug_the_hair_dryer_plug_from_the_power_strip', exposure=.85,
    objects=[
        dict(name='plug', model='round_plug', at=spot(0, 0, H+.0003), yaw=YAW-90, mass=.030, friction=.7),
        dict(name='strip', model=('outlet_strip', dict(outlets=(0, 1, 2), step=.046, height=H)), at=spot(0, 0, 0), yaw=YAW-90, mass=.30, friction=.7),
        dict(name='dryer', model='hair_dryer', at=[.135, .235, 0], yaw=-22),
        dict(name='table', model=('pale_round_table', dict(r=.45, height=.74)), at=[.02, -.03, 0]),
        dict(name='chair', model='office_chair', at=[-.95, -.10, -.74], yaw=90),
        dict(name='room', model=('loft', dict(x0=-1.9, x1=2.4, y0=-2.6, y1=.46, floor='epoxy', back='white', left='white')), at=[0, 0, -.74], yaw=0),
    ],
    cables=[dict(name='cord', radius=r, density=.045, EI=5e-4, friction=.5, step=.012, rgb=(.03, .03, .03),
                 start=dict(to='plug', at=[0, 0, .052], dir=[0, 0, 1]), end=dict(to='world', at=[.186, .052, .024], dir=[-.4, -.9, 0]),
                 points=[[.003, .200, H+.082], [-.020, .190, H+.094], [-.070, .165, .100], [-.115, .130, .055], [-.130, .085, .012], [-.115, .035, r], [-.060, .000, r], [.000, -.010, r], [.060, -.040, r], [.120, -.050, r],
                         [.165, -.010, .008]])],
    views=[dict(eye=(.46, -.36, .46), target=(.05, .13, .05), fov=50), dict(eye=(-.46, -.30, .42), target=(.03, .13, .05), fov=50)],
)


def success(r):
    p = r.points('plug')
    out = np.linalg.norm(r.track('plug')[-1, :2]-r.track('strip')[-1, :2])
    return dict(lifted_out=r.track('plug')[:, 2].max() > H+.03, away=out > .03, on_table=-.003 < p[:, 2].min() < .004 and p[:, 2].max() < .06, still=r.speed('plug') < .03, released=r.distance('hand', 'plug') > .06,
                strip_stays=np.linalg.norm(r.track('strip')[-1]-r.track('strip')[0]) < .06, out_mm=1e3*out)
