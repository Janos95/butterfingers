"""Assembly101 9085-b05c, C10115/C10118. Dedicated bench for the mixer dry fit.

Details of the kit printed here are redrawn, including the layout of the
illustrated key. The lettering in the recording is too small to transcribe.
Distances in mm. The original work surface and support stay under the toy.
"""
from math import cos, sin, pi

import bpy

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from models import kit as K
from models.computer_and_scales import palette


def _box(name, lo, hi, color, radius=0):
    return K.box(name, K.mm(lo), K.mm(hi), color, radius*.001, 2)


def _spin(name, profile, mat, n=32):
    return K.revolve(name, K.mm(profile), mat, n)


def place(parts, at, yaw=0):
    return [K.move(ob, np.array(at)*.001, (0,0,yaw)) for ob in parts]


def laminate():
    """Cream-painted grain, old tape residue on the right and a pair of worn tracks."""
    rng = np.random.default_rng(10115)
    w, h = 2048, 1252
    def noise(a, b):
        im = Image.fromarray(rng.standard_normal((b,a)).astype('f'))
        return np.asarray(im.resize((w,h), Image.Resampling.BICUBIC))
    light = noise(24, 20)*1.8 + noise(48, 920)*2.85 + noise(134, 700)*1.8 + noise(w,h)*2
    rgb = light[:,:,None] + np.array([222,220,190], dtype='f')
    mask = Image.new('L', (w,h))
    d = ImageDraw.Draw(mask)
    d.line([(1645,645),(1601,511),(1604,381),(1651,232),(1712,188),(1787,209),
            (1844,324)], 175, 51, joint='curve')
    d.line([(1643,655),(1675,634),(1684,556),(1662,423),(1670,273)], 150, 27)
    d.line([(1784,503),(1846,573),(1818,654),(1885,709)],148,36)
    d.line([(967,817),(960,1131)], 165, 14)
    d.line([(1022,929),(1029,1109)], 110, 21)
    for i in range(90):
        x = int(rng.normal(1023,12))
        y = int(rng.normal(1090,27))
        d.line((x,y,x+int(rng.integers(8,46)),y+1), 118, 2)
    a = np.asarray(mask.filter(ImageFilter.GaussianBlur(9)),dtype='f')
    a = np.clip(a*(1+noise(56,55)*.4+noise(486,404)*.3),0,255)
    rgb -= a[:,:,None]*np.array([.024, .139, .439], dtype='f')
    im = Image.fromarray(np.clip(rgb,0,255).astype('uint8'))
    d = ImageDraw.Draw(im,'RGBA')
    for i in range(470):
        x,y = rng.integers([0,0],[w,h])
        l = rng.integers(5,110)
        d.line((x,y,x+l,y+rng.integers(-4,5)), (112,86,56,int(rng.integers(6,36))))
    for i in range(34):
        x,y = rng.integers([0,0],[w,h])
        a, b = rng.uniform(3,18,2)
        for j in range(rng.integers(7,36)):
            u,v = x+rng.normal(0,a), y+rng.normal(0,b)
            d.line((u,v,u+rng.integers(1,6),v+rng.integers(-1,3)), (79,65,48,int(rng.integers(14,69))),2)
    for x,y in [(162,28),(1712,37),(155,460),(1965,599),(362,1221),(1497,1223)]:
        d.ellipse((x-6,y-5,x+6,y+6),(252,245,212))
        d.ellipse((x-5,y-5,x+5,y+4),(79,71,59))
        d.ellipse((x-3,y-3,x+3,y+2),(154,146,131))
        d.line((x-2,y+2,x+2,y-2),(47,41,36),2)
    path = K.TEX/'mixer_laminate.jpg'
    im.save(path, quality=93)
    return K.material('ivory_bench', rough=.58, image=path)


def instructions():
    im = Image.new('RGB', (1350,936), (246,245,235))
    d = ImageDraw.Draw(im)
    blue, yellow, orange = '#288ba6', '#efa72b', '#ec7046'
    ink, black, steel, white = '#26617b', '#243443', '#748fa0', '#e2dfce'
    def rect(x,y,w,h,c,r=6):
        d.rounded_rectangle((x,y,x+w,y+h),r,c)
    def circle(x,y,r,c):
        d.ellipse((x-r,y-r,x+r,y+r), c)
    def wheel(x,y,r):
        for k,c in [(1,black),(.68,'#425563'),(.49,black),(.29,steel),(.15,'#f3e7bf')]:
            circle(x,y,r*k,c)
    def frame(x,y):
        rect(x,y,96,250,yellow,14)
        for a in [40,193]:
            rect(x-25,y+a,146,17,yellow)
        for a,b in [(23,121),(73,121),(48,79)]:
            circle(x+a,y+b,11,'#c27e25')
            circle(x+a,y+b,5,'#fbf7eb')
        rect(x+12,y+148,72,25,'#ffcf51')
    def bowl(x,y):
        d.polygon([(x-55,y-32),(x-28,y-46),(x+28,y-46),(x+55,y-32),
                   (x+55,y+32),(x+28,y+46),(x-28,y+46),(x-55,y+32)],orange)
        d.line((x,y-43,x,y+43),'#cf553c',6)
        circle(x,y,15,'#be4a27')
        circle(x,y,7,'#fff8ee')
    def side(x,y):
        rect(x,y,136,24,blue)
        for a in [0,111]:
            rect(x+a,y,25,71,blue)
            circle(x+a+12,y+64,19,blue)
            circle(x+a+12,y+64,10,'#fbf7eb')
    def cab(x,y):
        rect(x,y,84,100,'#b9c2c0')
        rect(x+5,y+4,74,92,white)
        rect(x+11,y+50,62,30,'#fdfcf2')
        circle(x+42,y+27,12,'#c8c1ab')
    # A miniature completed mixer and the two rows of parts on the folded plan.
    rect(75,515,226,56,yellow)
    rect(149,466,133,48,blue)
    cab(81,420)
    bowl(223,426)
    wheel(129,570,39)
    wheel(253,570,39)
    frame(375,292)
    cab(377,581)
    for y in [380,528]:
        side(541,y)
    for x in [771,852]:
        for y in [529,610]:
            wheel(x,y,36)
            rect(x-20,y-188,40,12,steel)
            rect(x-8,y-184,16,32,steel)
    for y in [368,505]:
        bowl(1000,y)
    rect(959,604,82,44,blue)
    frame(1145,291)
    rect(1130,604,117,50,steel)
    for x in [403,576,612,778,842,991,1172]:
        end = 170 if x!=612 else 128
        d.line((x,275 if x in (403,1172) else 309,x+28,end),ink,2)
        rect(x+6,end-9,51,17,'#89b6bb')
    for x,y,text in [(416,690,'01  CAB'),(590,613,'02  FRAME'),(810,672,'03  TYRES'),
                     (998,665,'04  DRUM'),(1190,670,'05  BASE')]:
        d.line((x,y,x-24,771),ink,2)
        rect(x-86,766,124,29,'#afcdd0')
        d.text((x-24,781),text,ink,font=ImageFont.load_default(size=19),anchor='mm')
    rect(1130,848,145,36,'#cedfd9')
    d.text((1202,866),'1  /  2',ink,font=ImageFont.load_default(size=23),anchor='mm')
    path = K.TEX/'mixer_key.png'
    im.resize((900,624), Image.Resampling.LANCZOS).save(path)
    face = K.material('parts_key', rough=.81, image=path)
    sheet = K.material('leaflet',(.936,.928,.885),.8)
    parts = []
    for z,rot in [(.12,-14),(.36,-16)]:
        p = _box('paper',(-108,-75,z-.12),(108,75,z+.12),sheet)
        parts.extend(place([p],(-337,-3,0),rot))
    loops = []
    for x,z in [(-108,2.9),(-96,.94),(-80,.5),(-15,.52),(0,1.6),(8,.78),
                (28,.5),(84,.51),(98,1.5),(108,3.7)]:
        loops.append([(x,-75,z),(x,75,z),(x,75,z+.23),(x,-75,z+.23)])
    top = K.loft('illustrated_key', np.array(loops)*.001, face)
    K.fit_uv(top, (-.108,-.075), (.108,.075))
    return parts + place([top],(-314,-16,0),-20)


def driver(yellow, graphite):
    # Two diagonal moulded ribs on each face of the short yellow handle.
    outline = K.rounded_rect((-21,-31),(21,35),9,5)
    handle = K.extrude('screwdriver', np.array(outline)*.001, -.014, .014, yellow, .005, 3)
    parts = [handle]
    for s in (-1,1):
        for a in (-1,1):
            p = _box('grip_rib',(-3,-23,-2),(3,20,2),yellow,1.75)
            parts.extend(place([p],(s*9,3,a*13.5),-s*29))
    for a,b,r,m in [(-34,-30,8,yellow),(-89,-33,4.25,graphite)]:
        parts.append(K.move(_spin('shank',[(0,a),(r,a),(r,b),(0,b)],m,16),rot=(-90,0,0)))
    for a in [0,90]:
        p = _box('tip',(-3.9,-97,-1.2),(3.9,-88,1.2),graphite,.7)
        parts.append(K.move(p,rot=(0,a,0)))
    return place(parts,(-303,155,15.5),37)


def fixings(blue, grey):
    # Unused in the dry fit. These match the blue-grey fasteners, funnel and
    # two detachable bumpers laid out on the right at 126 s.
    parts = []
    profile = [(0,-15),(2.4,-15),(3,-14)]
    for z in (-13,-9,-5):
        profile.extend([(3,z),(4.35,z+.6),(3,z+1.9)])
    profile += [(3,-1),(6.6,-1),(7,0),(7,2.6),(6.4,3.2),(0,3.2)]
    screw = _spin('plastic_screw', profile, grey, 8)
    cross = [(-1,-4),(1,-4),(1,-1),(4,-1),(4,1),(1,1),(1,4),(-1,4),
             (-1,1),(-4,1),(-4,-1),(-1,-1)]
    K.cut(screw, K.extrude('socket',np.array(cross)*.001,.0003,.005,grey))
    for x,y,yaw in [(221,92,-25),(247,77,56),(291,129,27),(238,147,-71),
                    (266,94,151),(217,-111,63),(238,-135,179)]:
        ob = screw.copy()
        ob.data = screw.data.copy()
        screw.users_collection[0].objects.link(ob)
        parts.extend(place([K.move(ob,rot=(79,0,0))],(x,y,6.872),yaw))
    bpy.data.objects.remove(screw, do_unlink=True)
    # Socket nuts resting on the side with the washer flange.
    for x,y in [(-211,50),(-202,-85),(208,-42),(207,40)]:
        nut = _spin('nut',[(3.95,0),(7.4,0),(7.4,1.3),(6.65,1.3),(6.65,5.8),(3.95,5.8)],grey,6)
        parts.extend(place([nut],(x,y,0),x))
    for x,y,yaw in [(259,-34,-17),(266,-96,28)]:
        body = _box('bumper',(-31,-10,0),(31,10,9),grey,3.8)
        K.cut(body, _spin('bore',[(0,-1),(4.3,-1),(4.3,11),(0,11)],grey,18))
        boss = _spin('bumper_boss',[(4.3,9),(10,9),(10,14),(9.3,14.6),(4.3,14.6)],grey,20)
        trim = [body,boss]
        for s in (-1,1):
            trim.append(_box('return',(26*s-4,-8,6),(26*s+4,9,15),grey))
            for i in (13,17,21):
                trim.append(_box('flute',(s*i-1,-8,8),(s*i+1,8,10.5),grey))
        parts.extend(place(trim,(x,y,0),yaw))
    base = _box('hopper',(-13,-13,0),(13,13,6),blue,2)
    cup = _spin('lip',[(0,6),(8,6),(13,19),(12.6,20),(10.6,20),(6.5,8),(0,8)],blue,20)
    return parts+place([base,cup],(251,115,0),-14)


def cable(name, path, radius, mat, up=(0,0,1), n=7):
    return K.sweep(name, np.asarray(path)*.001, K.circle(radius*.001,n), mat, up)


def surround():
    """Foam, gaffer tape, camera frame, and leads seen around the overhead shot."""
    yellow = K.material('powder_coat', (.96,.76,.075), .28, .26)
    foam = K.material('edge_pad', (.9,.435,.18), .84)
    tape = K.material('gaffer', (.19,.18,.163), .54)
    steel = K.material('bracket', (.58,.57,.53), .31,.7)
    lens = K.material('lens', (.07,.08,.098), .19,.5)
    rubber = K.material('black_lead', (.082,.075,.083), .43)
    red = K.material('signal', (.72,.13,.087), .38)
    out = []
    for x0,x1 in [(-585,-93),(-92,238),(239,585)]:
        out.append(_box('foam',(x0,353,-30),(x1,384,3),foam,12))
    for x in [-431,-269,-111,63,246,477]:
        strip = _box('tape',(-10,-18,-19),(10,18,16),tape,4)
        out.extend(place([strip],(x,368,-12),x%17-8))
    for s in (-1,1):
        x = s*630
        out.append(K.move(_spin('stand',[(0,-105),(19,-105),(19,580),(0,580)],yellow,10),(x*.001,0,0)))
        for z in [-84, 106, 390]:
            out.append(K.move(_spin('band',[(0,z),(22,z),(22,z+19),(0,z+19)],rubber,10),(x*.001,0,0)))
        out.append(_box('clamp',(x-26,-29,62),(x+26,27,101),steel,4))
        out.append(_box('camera',(x-31,-42,124),(x+31,42,181),tape,4))
        for r,h,mat in [(25,25,rubber),(18,29,lens)]:
            out.append(K.move(_spin('lens',[(0,0),(r,0),(r,h),(0,h)],mat,12),
                              ((x-30*s)*.001,0,.152),rot=(0,-90*s,0)))
        out.append(cable('crossbar',[(x,-1,316),(s*441,495,610)],15,yellow))
        out.append(cable('rail',[(x,-10,-92),(x,790,-92)],17,yellow))
        out.append(cable('rail_wire',[(x,-10,-72),(x,730,-72),(x,762,-74),(x,793,-88),(x,788,-103),(x,749,-111),(x,598,-112)],3,red))
        for i,mat in enumerate([red,rubber]):
            out.append(cable('harness',[(x+s*(21+6*i),5,-100),(x+s*(24+7*i),5,83),
                                        (x+s*47,-4,155),(x+s*25,0,288),
                                        (s*607,53,332+i*7),(s*451,502,595+i*7)],3,mat,(0,1,0)))
        out.append(cable('loom',K.smooth([(x,-1,-89),(x,220,-730),(s*410,740,-738),
                                        (s*483,1220,-738),(s*350,1450,-738)],3),4,red,n=5))
        coil = [(s*413+cos(a)*(84+a*.8),1510+sin(a)*(88+a*.51),-738+.35*a)
                for a in np.linspace(0,pi*5.5,30)]
        out.append(cable('coil',coil,3.6,red,n=5))
    return out


def room():
    wall = K.material('studio_wall',(.64,.628,.563),.84)
    seat = K.material('chair',(.208,.20,.202),.48)
    tile = K.material('linoleum',(.37,.35,.32),.65)
    # Back of the recording bay, behind the arm base.
    out = [_box('floor',(-1700,250,-772),(1500,1800,-742),tile),
           _box('wall',(-1700,1740,-742),(1500,1770,1230),wall),
           _box('wall',(-1670,-905,-742),(-1640,1740,1230),wall),
           _box('seat',(-212,483,-334),(212,896,-302),seat,14)]
    for s in [-1,1]:
        out.append(_box('table_leg',(s*520-26,274,-742),(s*520+26,326,-26),wall))
        out.append(_box('stile',(s*174-12,846,-742),(s*174+12,874,202),seat))
        out.append(_box('foot',(s*174-12,517,-742),(s*174+12,545,-334),seat))
    for z in (-88,8,104):
        out.append(_box('slat',(-223,821,z),(223,851,z+64),seat,7))
    return out


@K.model
def mixer_workbench():
    steel = palette()[1]
    yellow = K.material('taxi',(.995,.726,.024),.315)
    graphite = K.material('tool_bit',(.31,.326,.357),.34,.4)
    grey = K.material('pewter_plastic',(.445,.524,.595),.35)
    blue = K.material('petrol',(.118,.553,.639),.34)
    top = _box('bench',(-585,-363,-27),(586,353,0),laminate(),3)
    K.fit_uv(top,(-.585,-.363),(.586,.353))
    out = [top, _box('support',(-18,-58,0),(18,58,14),steel,1)]
    out += instructions()+driver(yellow,graphite)+fixings(blue,grey)
    out += surround()+room()
    light = K.material('diffuser', (1.,.995,.971), .5, emit=7.5)
    out.append(_box('diffuser',(-850,-665,1190),(655,545,1205),light))
    return out
