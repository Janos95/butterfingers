"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0141/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5862.880,5877.720 | 5862.880–5877.720 s | Licence: CC BY 4.0

Pull the tray out of a small refrigerator. Recording: hifi2_pull_out_the_refrigerator_tray.

The jaws reach over and under the front edge of the grid tray, close on it 7 cm behind the edge (5.8 s) and draw it off its ledges, 31 cm to the front (13.3 s), where it hangs
freely from the grip. The liner's right side, its height and the desk were measured by the glove camera, the tray's height and thickness by the grip.
Guesses: the tray's depth and mass, the shape of the ledges, and the refrigerator's direction (that of the pull, 3 degrees from the hand's)."""
import numpy as np

YAW, FRONT = 21., np.array([.0163, .3111])               # direction of the refrigerator, middle of the liner's front edge
a = np.radians(YAW)
across, inward = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
tray = FRONT+.058*inward

scene = dict(
    title='Pull the refrigerator tray out and hold it', task='hifi2_pull_out_the_refrigerator_tray', exposure=.8,
    objects=[
        dict(name='tray', model=('grid_tray', dict(size=(.322, .200), lip=.0068)), at=[*tray.tolist(), .2272], yaw=YAW, mass=.16, friction=.5),
        dict(name='fridge', model='cube_fridge', at=[*FRONT.tolist(), 0], yaw=YAW),
        dict(name='table', model=('maple_table', dict(size=(1.25, .70), warm=True)), at=[-.34, -.05, 0], yaw=YAW),
        dict(name='plant', model='potted_plant', at=[.75, .75, 0]),
        dict(name='chair', model='office_chair', at=[1.45, 1.3, -.70], yaw=-60),
        dict(name='room', model=('loft', dict(x0=-1.9, x1=2.8, y0=-2.4, y1=1.6, floor='planks', back='white', left='white')), at=[0, 0, -.74], yaw=YAW),
    ],
    views=[dict(eye=(.62, -.52, .62), target=(.04, .26, .20), fov=52), dict(eye=(-.45, -.50, .46), target=(.04, .26, .20), fov=52)],
)


def success(r):
    p = r.points('tray')
    out = -((p[:, :2]-FRONT) @ inward)                   # how far in front of the liner each point is
    path = r.track('tray')[:, :3]
    return dict(started_inside=bool(((r.track('tray')[0][:2]-FRONT) @ inward) > .02), clear_of_ledges=out.min() > 0, in_hand=np.linalg.norm(r.points('tray', 'hand'), axis=1).min() < .02,
                still=r.speed('tray') < .03, out_mm=1e3*out.min(), pulled_mm=1e3*np.linalg.norm(path[-1]-path[0]))
