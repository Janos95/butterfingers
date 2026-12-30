"""Folding wood wine rack and empty, labelled bottles."""
from models.computer_and_scales import box, K, model, lamp
from models.mixer_axles import spin


@model
def cellar_lattice():
    wood=K.material('teak',(.56,.31,.16),.46)
    end=K.material('teak_cut',(.66,.39,.2),.45)
    p=[]
    for s in (-1,1):
        for i in (-1,0,1):
            for side in (-1,1):
                # Overlapping scissors in separate planes.
                length=69*(2-i)*2**.5
                bar=box('slat',(0,-4,-6),(length,4,6),wood,.45)
                p.append(K.move(bar,(s*i*.138,side*.066+s*.004,.0085),(0,-45 if s==1 else -135,0)))
    for j in range(4):
        for x in ((-2,0,2) if j==0 else (-3,-1,1,3) if j==1 else (-2,0,2) if j==2 else (-1,1)):
            tie=box('rung',(-5.8,-58,-5.8),(5.8,58,5.8),end,.6)
            p.append(K.move(tie,(x*.069,0,.0085+.069*j),(0,45,0)))
    return p


def bottle(clear,dark):
    glass=K.material('bottle_glass'+str(clear),(.87,.94,.98) if clear else (.33,.34,.09),.18,clear=.72 if clear else .18)
    label=K.material('label'+str(dark),(.22,.12,.09) if dark else (.93,.86,.72),.57)
    foil=K.material('foil'+str(dark),(.73,.72,.68) if dark else (.13,.12,.1),.3,.4)
    gilt=K.material('trim',(.89,.67,.32),.3,.47)
    return [spin('bottle',[(0,0),(34,0),(37,3),(37,174),(36,182),(32,190),(19,201),(14,208),(14,294),(0,294)],glass),
            spin('label',[(37,38),(37.2,38),(37.2,134),(37,134)],label),
            *[spin('band',[(37.2,z),(37.3,z),(37.3,z+3),(37.2,z+3)],gilt) for z in (42,127)],
            spin('seal',[(14,237),(14.4,237),(14.4,284),(15.8,284),(15.8,296),(0,296),(0,294),(14,294)],foil)]


@model
def cellar_olive(): return bottle(False,True)


@model
def cellar_moss(): return bottle(False,False)


@model
def cellar_clear(): return bottle(True,False)


@model
def cellar_bench():
    cloth=K.material('flax',(.91,.89,.83),.8)
    wall=K.material('wall_wh',(.8,.8,.78),.75)
    edge=K.material('binding',(.42,.51,.47),.7)
    return [lamp(),box('table',(-580,-148,-35),(580,510,0),cloth,3),
            box('board',(-226,142,0),(226,328,58),K.material('butcher',(.71,.52,.32),.55),3),
            box('trim',(-580,-149,-26),(580,-148,-7),edge),
            box('wall',(-1200,516,-900),(1200,540,1200),wall)]
