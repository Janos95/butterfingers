"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0371/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=14510.160,14517.760 | 14510.160–14517.760 s | Licence: CC BY 4.0

Pull the desk lamp's plug out of a power strip and lay it on the table. Recording: hifi_unplug_the_desk_lamp_from_the_outlet.

The jaws close on the shoulders of the plug (3.1 s), pull it out (4.2 s), carry it to the front and drop it there (5.1 s). The strip's outline and all eight outlets were read from six
frames of the glove camera, laid flat at the height where they agree; the plug's size from the grip and its outline.
In the recording the other hand holds the strip, here its weight does. Guesses: that weight, how high the plug's shoulders are, how tightly the outlet holds (only by the blades' play), and the cord's stiffness."""
import numpy as np

SPOT, YAW, H = np.array([.0305, .181]), 8.5, .037        # the pair of slots the plug sits in; direction of the strip from left to right
a = np.radians(YAW)
turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
spot = lambda x, y, z: [*(SPOT+turn @ [x, y]).tolist(), z]  # x to the right along the strip, y away from the viewer
r, LAMP = .0033, np.array([.47, .20])

scene = dict(
    title='Unplug the desk lamp', task='hifi_unplug_the_desk_lamp_from_the_outlet', exposure=.85,
    objects=[
        dict(name='plug', model=('shoulder_plug', dict(ear=.034)), at=spot(0, 0, H+.0003), yaw=YAW+90, mass=.035, friction=.7),
        dict(name='strip', model=('outlet_strip', dict(outlets=(-1, 0, 1, 2), rows=(0, .028), x=(-.031, .054), y=(-.066, .156), height=H, lamp=False)), at=spot(0, 0, 0), yaw=YAW+90, mass=.60, friction=.8),
        dict(name='lamp', model='globe_lamp', at=[*LAMP.tolist(), 0], yaw=200),
        dict(name='lead', model=('cord', dict(points=[(.110, .255, .012), (.125, .285, .0036), (.150, .36, .0036), (.10, .47, .0036), (-.05, .55, .0036)], r=.0035)), at=[-.055, 0, 0]),
        dict(name='pouch', model='pouch', at=[.12, .62, 0], yaw=15),
        dict(name='table', model=('pale_round_table', dict(height=.692)), at=[.10, .32, 0]),
        dict(name='chair', model='office_chair', at=[-.70, .95, -.692], yaw=140),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.6, y0=-2.4, y1=2.4, floor='grey', back='white', left='windows')), at=[0, 0, -.692], yaw=8),
    ],
    cables=[dict(name='cord', radius=r, density=.045, EI=5e-4, friction=.5, step=.012, rgb=(.03, .03, .03),
                 start=dict(to='plug', at=[0, 0, .066], dir=[0, 0, 1]), end=dict(to='world', at=[LAMP[0]-.056, LAMP[1], .0085], dir=[-1., 0, 0]),
                 points=[spot(.004, .004, H+.095), spot(.030, .020, H+.112), spot(.080, .040, H+.095), spot(.135, .040, .070), spot(.190, .020, .018), spot(.225, -.020, r), spot(.240, -.075, r),
                         spot(.290, -.110, r), spot(.335, -.075, r)])],
    views=[dict(eye=(.48, -.34, .44), target=(.10, .17, .05), fov=50), dict(eye=(-.42, -.22, .40), target=(.08, .17, .05), fov=50)],
)


def success(r):
    p = r.points('plug')
    out = np.linalg.norm(r.track('plug')[-1, :2]-SPOT)
    return dict(started_in=np.linalg.norm(r.track('plug')[0]-r.track('plug')[50]) < .003, lifted_out=r.track('plug')[:, 2].max() > H+.03, away=out > .07, on_table=-.003 < p[:, 2].min() < .004 and p[:, 2].max() < .06,
                strip_stays=np.linalg.norm(r.track('strip')[-1]-r.track('strip')[0]) < .06, still=r.speed('plug') < .03, released=np.linalg.norm(r.points('plug')-r.frame('hand')[1], axis=1).min() > .05, out_mm=1e3*out)
