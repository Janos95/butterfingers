"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0303/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15754.640,15773.240 | 15754.640–15773.240 s | Licence: CC BY 4.0

Take the black remote control out of the brown desk organizer and hold it up. Recording: hifi4_take_the_remote_control_out_of_the_storage_box__0303_795, left hand.

The remote stands upright in the near right cell. The open hand comes from the front, fingers nearly level, closes on it just above the low front wall (8 s, 48 mm), waits and lifts it 12 cm straight up
(13 to 18 s); it is still held at the end.
Measured in the wrist video: the organizer's corners and walls (4 to 8 mm), the remote's place, height and how it widens to the top (3 mm; 48 mm at the jaws); table and things behind by the head video (2 cm).
The table is .637 m below the head. Guesses: what the remote looks like in front (it is all black), weights, the room.
Steady at 3 mm: 31 of 32 with the recorded hand, 29 with the Franka (path from the recording). Text actions: 9 of 10 usual, 7 of 10 wide. `ready --physics`: DOUBTFUL, start 21/32 with the remote
and the box off by 5 mm and 4 degrees; all else ok.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

c, s = np.cos(np.radians(80)), np.sin(np.radians(80))
z = np.array([[np.cos(.15), -np.sin(.15), 0], [np.sin(.15), np.cos(.15), 0], [0, 0, 1]])

scene = dict(
    title='Take the black remote control out of the brown box and hold it up', task='hifi4_take_the_remote_control_out_of_the_storage_box__0303_795', exposure=.5,
    objects=[
        dict(name='remote', model='glove_remote', at=[-.138, .0155, .0054], **loose('plastic', .110)),
        dict(name='box', model='organizer', at=[-.178, .0745, .0002], **loose('wood', .85)),
        dict(name='jug', model='black_jug', at=[.027, .257, .0002], yaw=-50),
        dict(name='frame', model='picture_frame', at=[-.215, .262, .0758], quat=mat_quat(z @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])).tolist()),
        dict(name='table', model='small_plain_table', at=[-.045, .050, 0]),
        dict(name='chair', model='office_chair', at=[.62, -.30, -.74], yaw=-70),
        dict(name='room', model=('storage_hall', dict(x0=-1.1, x1=2.0, y0=-2.4, y1=.55, floor='planks', back='windows')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.34, -.44, .52), target=(-.10, .06, .06), fov=48), dict(eye=(-.52, -.40, .50), target=(-.12, .06, .06), fov=48)],
)


def success(r):
    p, b = r.points('remote'), r.track('box')
    return dict(lifted=p[:, 2].min() > .085, held=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() < .04, firm=np.ptp([r.local(r.frame('remote', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .006,
                box_stays=np.linalg.norm(b[-1]-b[0]) < .06, box_stands=r.tilt('box') < 30)
