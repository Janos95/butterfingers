"""Small wooden arch set, dimensions in mm."""
from pathlib import Path
import tempfile
import numpy as np

from models import kit as K
from models.computer_and_scales import lamp


def _grain(name, rgb):
    import bpy
    y, x = np.mgrid[:256, :256]*np.pi/128
    v = y+.058*np.sin(x+.5*np.sin(y))+.034*np.sin(3*x+y)+.016*np.cos(6*x-3*y)
    shade = .93+.067*np.sin(7*v)+.044*np.cos(32*v)+.036*np.sin(55*v+x)
    shade += np.random.default_rng(64).normal(0, .027, x.shape)
    img = bpy.data.images.new(name, width=256, height=256)
    img.pixels = np.dstack([np.clip(shade[..., None]*np.array(rgb), 0, 1)**2.2, np.ones_like(x)]).astype('f').ravel()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/(name+'.png')
        img.filepath_raw = str(path)
        img.file_format = 'PNG'
        img.save()
        mat = K.material(name, image=path)
        bpy.data.images.load(str(path), check_existing=True).pack()
    return mat


@K.model
def arcade_beam():
    a = _grain('maple', (.84, .53, .31))
    return [K.box_uv(K.box('sleeper', (-.036, -.012, 0), (.036, .012, .024), a, .00072, 2), .08)]


@K.model
def arcade_arch():
    a = _grain('cherry', (.78, .35, .16))
    arc = [(12*np.cos(t), 12*np.sin(t)) for t in np.linspace(np.pi, 0, 25)]
    outline = [(-24, 0), *arc, (24, 0), (24, 24), (-24, 24)]
    ob = K.extrude('arch', np.array(outline)*.001, -.012, .012, a, .00055, 2, axes='yzx')
    return [K.box_uv(ob, .064)]


@K.model
def arcade_lintel():
    a = _grain('walnut', (.47, .26, .16))
    return [K.box_uv(K.box('plank', (-.025, -.012, 0), (.025, .012, .013), a, .0005, 2), .069)]


@K.model
def arcade_column():
    a = _grain('pear', (.91, .46, .23))
    return [K.box_uv(K.disc('post', .0115, 0, .044, a, 48, bevel=.00065, segments=2), .075)]


@K.model
def arcade_table():
    ivory, steel = K.material('ivory', (.91, .89, .85)), K.material('edge', (.57, .6, .62), .32, .7)
    parts = [lamp(), K.box('top', (-.64, -.41, -.029), (.64, .41, 0), ivory, .002, 2),
             K.box('back', (-1.2, .42, -.6), (1.2, .44, 1.25), ivory),
             K.box('rail', (-.64, .397, 0), (.64, .41, .013), steel, .001, 2)]
    for x in (-480, 480):
        parts.append(K.box('side', K.mm((x-7, 397, 13)), K.mm((x+7, 410, 640)), steel, .001, 2))
    return parts
