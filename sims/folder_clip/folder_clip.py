"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val/resolve/main/videos/observation.images.top/chunk-000/file-080.mp4#t=210.8,240.8 | 210.8–240.8 s | Licence: Apache 2.0

XDOF ABC-130k episode 1465, 32–62 s. Start after transfer from the stack.
Assumed A4, estimated vinyl folder size, weights, clip travel and resistance.
The open covers lie as a single board. A friction hinge and closing catch
approximate the lever mechanism, with a paddle directly on the moving jaw.
"""
import numpy as np
from engine.materials import loose, catch
from engine.soft import grid
from tools.run import path

flat, tri = grid((.297, .210), .018)
page = np.column_stack((flat, .003*(np.maximum(flat[:, 1]-.073, 0)/.032)**2))

scene = dict(
    title='Slide the white sheet under the silver clip on the red folder, press the clip shut and let go',
    task='folder_clip',
    sheets=[dict(name='page', stuff='paper', net=(page, tri), at=[0, -.106, .0017],
                 colour=(.96, .96, .95))],
    objects=[dict(name='folder', model='red_lever_file', at=[0, .045, .00005],
                  **loose('plastic', .215),
                  joints=dict(clip=dict(mass=.032, friction=.009, damping=.004,
                                        **catch(2., .024, near=.10)))),
             dict(name='desk', model='stapling_bench', at=[0, 0, 0]),
             dict(name='light', model='store_lamps', at=[0, 0, 0])],
    views=[dict(eye=(.13, -.49, .68), target=(0, .008, .01), fov=43),
           dict(eye=(.26, -.26, .17), target=(0, .02, .01), fov=40)])


def success(r):
    sheet = r.sheet('page')
    edge = r.local(sheet.edge('back'), 'folder')
    mid = edge[abs(edge[:, 0]) < .04]
    p = r.local(sheet.p, 'folder')
    angle = r.angle('folder/clip')
    return dict(inserted=len(mid) >= 3 and mid[:, 0].min() < -.016 and mid[:, 0].max() > .016
                and mid[:, 1].min() > -.021 and mid[:, 2].max() < .007,
                on_folder=(abs(p[:, 0]) < .17).all() and p[:, 1].min() > -.24 and p[:, 2].min() > 0,
                closed=abs(angle) < 1 and sheet.gap('folder/clip') < .0005, released=r.released('folder') and sheet.let_go(),
                degrees=angle, feed_mm=edge[:, 1].mean()*1000)


def demo():
    def key(t, y, z, gap=78):
        return t + (.27 if t >= 2.55 else 0), np.array([0, y, z])*.001, np.eye(3), gap*.001

    return path([key(0, -36, 95), key(.5, -36, 16), key(.75, -36, 9.65),
                 key(1, -36, 9.65), key(1.7, 2, 9.65), key(1.95, 2, 9.65),
                 key(2.2, 2, 48), key(2.55, 28, 48, 18), key(2.85, 28, 35, 18),
                 key(3.2, 28, 22, 18), key(3.5, 28, 22, 18), key(4, 28, 105, 18)])
