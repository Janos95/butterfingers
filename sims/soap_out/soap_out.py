"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0330/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=4036.240,4044.240 | 4036.240–4044.240 s | Licence: CC BY 4.0

Take the soap out of the soap dish. Test only: held-out recording. Recording: hifi2_take_the_soap_out_of_the_soap_dish.

A china pig carries the soap on its back. The jaws come over its head, close on the soap's long sides at 5.4 s and lift it.
This recording's frame is upside down and leans by 9 degrees: after record.py's own turn, up is (-.04, .15, -1) in it, seen from the walls and door posts in
the wrist video. The path was turned upright as one stiff piece and is otherwise unchanged (soap_out.npz, table at .628). Its places agree with the video to
some 4 px only, so the dish stands where the hand takes the soap, and its height is judged from the
picture, then lowered by 10 mm: the jaws are still too narrow for the soap at its first height.
"""
import numpy as np

PLACE, YAW, LOW = np.array([.1113, -.0990]), -46.2, -.010
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
SOAP = PLACE+.003*np.array([-s, c])

scene = dict(
    title='Take the soap out of the soap dish', task='hifi2_take_the_soap_out_of_the_soap_dish', exposure=.9,
    objects=[
        dict(name='soap', model=('oval_soap', dict(width=.0630)), at=[*SOAP, .0533+LOW], yaw=YAW, mass=.10, friction=.5),
        dict(name='dish', model='pig_dish', at=[*PLACE, .0002+LOW], yaw=YAW, mass=.42, friction=.5),
        dict(name='table', model=('honey_table', dict(r=.41)), at=[.144, -.158, LOW], yaw=20),
        dict(name='chair', model='office_chair', at=[1.15, .15, -.74+LOW], yaw=-70),
        dict(name='bench', model='work_bench', at=[-1.30, .95, -.74+LOW], yaw=70),
        dict(name='rack', model='clothes_rail', at=[.10, 1.95, -.74+LOW], yaw=5),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.6, y0=-2.4, y1=2.6, floor='epoxy', back='windows', left='white')), at=[0, 0, -.74+LOW]),
    ],
    views=[dict(eye=(-.22, -.46, .36), target=(.11, -.09, .05), fov=46), dict(eye=(.50, -.42, .34), target=(.11, -.09, .05), fov=46)],
)


def success(r):
    z, d = r.points('soap')[:, 2], r.track('dish')
    return dict(firm=np.ptp([r.local(r.frame('soap', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005, lifted=z.min() > r.points('soap', i=0)[:, 2].min()+.03,
                held=np.linalg.norm(r.points('soap')-r.frame('hand')[1], axis=1).min() < .045,
                dish_stays=r.tilt('dish') < 30 and np.linalg.norm(d[-1]-d[0]) < .06, dish_moved_mm=1e3*np.linalg.norm(d[-1]-d[0]))
