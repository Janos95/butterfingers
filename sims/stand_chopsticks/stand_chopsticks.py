"""Source: https://huggingface.co/datasets/agibot-world/AgiBotWorld2026/blob/main/ImitationLearning/Home/task_4713/509560_509994.tar.gz | 14.7–122.7 s | Licence: CC BY-NC-SA 4.0

AgiBotWorld2026, Home 4713, episode 35, top_head. The left hand gathers loose
chopsticks on the counter and clears the last pair from across the plate.
Scripted for one arm. The partly obscured fan is simplified to two pairs,
with the crock initially empty. Other cooking and the open drawer are omitted.
Assumed 22 cm sticks, 8 mm across the flats. Plate, crock and spacing estimated
against them, with extra clearance behind the pile for the wider Franka palm.
Wood, weights, taper, cross section and friction are guesses.
"""
import numpy as np

from engine.materials import loose
from tools.run import path

# centre, heading, support height and separation
pairs = [(-.082, .335, -6, 0, .013), (-.074, .407, 14, 0, .014), (.140, .274, -15, .0175, .010)]
crock = (-.095, .600)
sticks = {}
for i, (x, y, yaw, z, spread) in enumerate(pairs):
    a = np.radians(yaw)
    for j, side in enumerate((-1, 1)):
        d = side*spread/2
        sticks[f'stick{2*i+j+1}'] = dict(model=('chopstick', dict(dark=i == 1)),
                                        at=[x-d*np.sin(a), y+d*np.cos(a), z+.0042],
                                        yaw=yaw, **loose('wood', .008))

scene = dict(
    title='Stand all six chopsticks from the counter and the plate in the white holder and let go',
    task='agibot_home_4713_35', exposure=1., physics=dict(iterations=12),
    objects=[dict(name=k, **v) for k, v in sticks.items()]+[
        dict(name='holder', model='chopstick_crock', at=[*crock, .0001], **loose('glaze', .52)),
        dict(name='plate', model='wide_rim_plate', at=[.140, .274, .0001], **loose('glaze', .30)),
        dict(name='table', model='table', at=[0, .11, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.08, -.17, .68), target=(.00, .392, .042), fov=42),
           dict(eye=(-.50, .02, .39), target=(-.02, .416, .08), fov=51)],
)


def success(r):
    def standing(k):
        p = r.points(k, 'holder')
        low = p[p[:, 2] < .122]
        return (len(low) > 0 and .003 < low[:, 2].min() < .025 and
                np.abs(low[:, 0]).max() < .074 and np.abs(low[:, 1]).max() < .039 and
                p[:, 2].max() > .180)
    return dict(**{k: standing(k) for k in sticks}, upright=r.tilt('holder') < 15,
                released=r.released(*sticks, 'holder'), still=max(r.speed(k) for k in [*sticks, 'holder']) < .04)


def demo():
    keys = []
    t = 0
    def move(dt, xyz, rot, gap):
        nonlocal t
        t += dt
        keys.append((t, xyz, rot, gap))

    def pose(yaw, up):
        a, b = np.radians([yaw, up])
        across = [np.sin(a), -np.cos(a), 0.]
        along = [np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)]
        return np.column_stack([across, along, np.cross(across, along)])

    for i, (x, y, yaw, z, spread) in enumerate(pairs):
        down, vertical = pose(yaw, 0), pose(90, 90)
        here = (x, y, .0094 if not z else z+.004)
        above = (x, y, .15)
        dx, dy = crock[0]+(i-1)*.046, crock[1]
        grip = .014
        move(1.5 if i else 0, above, down, .040)
        move(.85, here, down, .040)
        move(.18, here, down, .040)
        move(.36, here, down, grip)
        move(.22, here, down, grip)
        move(.9, above, down, grip)
        move(1.65, (dx, dy, .29), vertical, grip)
        move(.70, (dx, dy, .181), vertical, grip)
        move(.18, (dx, dy, .181), vertical, grip)
        move(.25, (dx, dy, .181), vertical, .038)
        move(.6, (dx, dy-.13, .19), vertical, .038)
    move(.8, (dx, dy-.13, .19), vertical, .038)
    return path(keys)
