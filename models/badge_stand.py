"""Badge stand. Dimensions here in mm."""
import numpy as np
from models import kit as K



def lamp():
    light = K.material('badge_light', (1., .985, .96), .5, emit=12.)
    return K.box('light', K.mm((-440, -620, 1280)), K.mm((360, 80, 1290)), light)


def palette():
    return [K.material('badge_'+name, rgb, .42, metal) for name, rgb, metal in [
        ('black', (.028, .032, .038), 0), ('steel', (.52, .54, .56), .55),
        ('board', (.02, .11, .16), 0), ('gold', (.88, .56, .13), .4),
        ('white', (.8, .8, .78), 0), ('red', (.67, .045, .026), 0)]]

@K.model
def display_form():
    white = palette()[4]
    # Horizontal elliptical sections incl. recessed neck and chin.
    rings = []
    for z, rx, ry, dy in [(0, 72, 72, 0), (10, 72, 72, 0), (24, 52, 49, 0),
                          (59, 43, 46, 0), (72, 44, 51, -2), (84, 49, 68, -19),
                          (109, 58, 76, -14), (148, 69, 89, -6), (190, 73, 96, 0),
                          (218, 73, 94, 2), (245, 68, 84, 3), (268, 53, 67, 4),
                          (282, 35, 43, 4), (289, 12, 18, 4)]:
        rings.append([(.001*rx*np.cos(a), .001*(dy+ry*np.sin(a)), .001*z)
                      for a in np.arange(36)*np.pi/18])
    form = K.loft('form', rings, white)
    K.join(form, K.extrude('profile', np.array([(-89, 126), (-110, 134),
                                                (-88, 167)])*.001, -.01, .01, white, axes='yzx'))
    return [form]

@K.model
def badge_stand_desk():
    blue = K.material('badge_cloth', (.018, .081, .124))
    return [lamp(), K.box('felt', K.mm((-570, -410, -30)), K.mm((570, 410, 0)), blue),
            K.box('wall', K.mm((-700, 480, -620)), K.mm((700, 510, 1200)), palette()[0])]


@K.model
def swivel_id():
    black, steel, board, gold, white, red=palette()
    parts=[K.box('card', K.mm((-27,-105,0)), K.mm((27,-15,1.6)), white, .0006, 2),
           K.box('clip', K.mm((-6,-19,1.6)), K.mm((6,-3,4)), steel),
           K.box('hub', K.mm((-6,-4,0)), K.mm((6,4,10)), black)]
    joints={}
    for name,s in [('left',-1),('right',1)]:
        pivot=(.006*s,0,.0081)
        tab=K.box(name, K.mm((-2,-1,-7.9)), K.mm((2,1,7.9)), steel)
        K.move(tab,(.002*s,0,0))
        tab.location=pivot
        parts.append(tab)
        joints[name]=dict(joint='hinge',axis=[s,0.,0.],limits=[-3.14,3.14])
    return parts,joints
