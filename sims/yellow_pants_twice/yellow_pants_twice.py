"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0137/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=18971.960,18989.520 | 18971.960–18989.520 s | Licence: CC BY 4.0

HiFi-UMI-2K 0137_1236 1.8–17.6 s, CC BY 4.0.
Cuffs to waist 190 px against 224 px for a ~1.1 m table, hips ~50 px.
Folded once lengthways at the start, as in the film: four layers of light shirt cotton that nobody parts, so one sheet of four times the cloth. STAND-IN: no waistband elastic.
"""
import numpy as np
from engine.materials import SHEETS, layers
from engine.soft import grid

flat, tri = grid((.92, .23), .018)
flat[:, 1] *= np.interp(flat[:, 0], [-.46, .14, .29, .46], [.75, 1.04, .96, .88])          # waist, seat, knees, cuffs
stuff = layers('shirt', 4)
across = [np.flatnonzero(abs(flat[:, 0]-x) < .0091) for x in (-.46, -.23, 0, .23, .46)]     # the nodes in a line from side to side: waist, first fold, middle, first fold, cuffs
scene = dict(task='hifi4_fold_the_pajama_pants__0137_1236',
             title='Fold the yellow pajama pants in half twice, with the waistband and cuffs together. Leave the folded pants flat on the table and let go.',
             objects=[dict(name='table', model='folding_bench', at=[0, 0, 0]),
                      dict(name='light', model='store_lamps', at=[0, 0, 0])],
             sheets=[dict(name='pants', stuff=stuff, at=[0, 0, SHEETS[stuff]['half']+.0001], net=(flat, tri), colour=(.96, .83, .51))],
             views=[dict(eye=(.1, -.78, .88), target=(0, 0, 0), fov=55),
                    dict(eye=(-.35, -.52, .84), target=(0, 0, 0), fov=62)])


def success(r):
    c = r.sheet('pants')
    line = [c.p[i] for i in across]
    at = np.array([x.mean(0) for x in line])
    ends, folds = at[[0, 2, 4]], at[[1, 3]]
    return dict(aligned=np.ptp(ends, axis=0).max() < .085,
                folded=np.linalg.norm(folds[0]-folds[1]) < .08 and .145 < np.linalg.norm(folds.mean(0)-ends.mean(0)) < .29,
                flat=c.p[:, 2].min() > -.001 and c.p[:, 2].max() < .085 and np.mean([np.linalg.norm(x[0]-x[-1]) for x in line]) > .14,
                released=c.let_go(), still=c.still() < .008,
                ends_apart_mm=1e3*np.ptp(ends, axis=0).max(), folds_apart_mm=1e3*np.linalg.norm(folds[0]-folds[1]), high_mm=1e3*c.p[:, 2].max())
