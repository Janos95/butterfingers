"""Small wooden arch set, dimensions in mm."""
import tempfile
from pathlib import Path
import numpy as np
from models.computer_and_scales import box, lamp, model, K, disc


def grain(name,rgb):
    import bpy
    y,x=np.mgrid[:256,:256]*np.pi/128
    v=y+.058*np.sin(x+.5*np.sin(y))+.034*np.sin(3*x+y)+.016*np.cos(6*x-3*y)
    shade=.93+.067*np.sin(7*v)+.044*np.cos(32*v)+.036*np.sin(55*v+x)
    shade+=np.random.default_rng(64).normal(0,.027,x.shape)
    img=bpy.data.images.new(name,width=256,height=256)
    img.pixels=np.dstack([np.clip(shade[...,None]*np.array(rgb),0,1)**2.2,np.ones_like(x)]).astype('f').ravel()
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/(name+'.png')
        img.filepath_raw=str(path)
        img.file_format='PNG'
        img.save()
        mat=K.material(name,image=path)
        bpy.data.images.load(str(path),check_existing=True).pack()
    return mat


@model
def arcade_beam():
    a=grain('maple',(.84,.53,.31))
    return [K.box_uv(box('sleeper',(-36,-12,0),(36,12,24),a,.72),.08)]


@model
def arcade_arch():
    a=grain('cherry',(.78,.35,.16))
    arc=[(12*np.cos(t),12*np.sin(t)) for t in np.linspace(np.pi,0,25)]
    outline=[(-24,0),*arc,(24,0),(24,24),(-24,24)]
    ob=K.extrude('arch',np.array(outline)*.001,-.012,.012,a,.00055,2,axes='yzx')
    return [K.box_uv(ob,.064)]


@model
def arcade_lintel():
    a=grain('walnut',(.47,.26,.16))
    return [K.box_uv(box('plank',(-25,-12,0),(25,12,13),a,.5),.069)]


@model
def arcade_column():
    a=grain('pear',(.91,.46,.23))
    return [K.box_uv(disc('post',11.5,0,44,a,bevel=.65),.075)]


@model
def arcade_table():
    ivory=K.material('ivory',(.91,.89,.85))
    steel=K.material('edge',(.57,.6,.62),.32,.7)
    parts=[lamp(),box('top',(-640,-410,-29),(640,410,0),ivory,2),
           box('back',(-1200,420,-600),(1200,440,1250),ivory),
           box('rail',(-640,397,0),(640,410,13),steel,1)]
    for x in (-480,480):
        parts.append(box('side',(x-7,397,13),(x+7,410,640),steel,1))
    return parts
