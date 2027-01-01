"""Open office file and a green-bar sheet with bending across its two ends."""
from PIL import Image, ImageDraw
from models import kit as K


def paper():
    path = K.TEX/'ledger.png'
    image = Image.new('RGB', (560, 440), '#f6f5eb')
    draw = ImageDraw.Draw(image)
    for x in range(8, 552, 16):
        draw.rectangle((x, 27, x+7, 413), fill='#d6e7d8')
        draw.line((x, 20, x, 420), fill='#c4cec3')
    for y in (22, 418):
        draw.line((8, y, 552, y), fill='#abc5b9')
    image.save(path)
    return K.material('ledger', rough=.8, image=path)


def leaf(name, x0, x1, z0, z1, punched=True):
    mat = paper()
    part = K.box(name, (x0, -.010, z0), (x1, .210, z1), mat)
    if punched:
        for x in (-.04, .04):
            for y in (0, .20):
                K.cut(part, K.extrude('punch', [(x+a, y+b) for a, b in K.circle(.004, 24)],
                                      z0-.002, z1+.002, mat))
    return K.fit_uv(part, (-.14, -.01), (.14, .21))


@K.model
def open_ring_file():
    blue = K.material('cover', (.09, .21, .53), .48)
    steel = K.material('steel', (.69, .70, .74), .26, .82)
    parts = [K.box('cover', (-.164, -.256, 0), (.164, .256, .003), blue, .001),
             K.box('mechanism', (-.116, -.014, .003), (.116, .014, .009), steel, .0017)]
    parts.append(K.box('bottom_pages', (-.14, .023, .003), (.14, .229, .009), paper()))
    for i, s in enumerate((-1, 1)):
        stack = leaf('stack'+str(i), -.14, .14, .009 if s > 0 else .003, .014)
        stack.location.y = -.238 if s < 0 else .019
        parts.append(stack)
        for x in (-.04, .04):
            arc = [(.009, .006), (.019, .008), (.019, .033), (.0186, .036),
                   (.0176, .039), (.0158, .0416), (.013, .044)]
            parts.append(K.sweep('ring', [(x, s*y, z) for y, z in arc], K.circle(.0015, 12), steel))
    return parts


@K.model
def ledger_sheet():
    parts = [leaf('centre', -.068, .068, -.0003, .0003)]
    joints = {}
    for name, s in [('near', 1), ('far', -1)]:
        pivot = s*.068
        a, b = sorted([s*.0682, s*.14])
        end = leaf(name, a, b, -.0003, .0003, False)
        for vertex in end.data.vertices:
            vertex.co.x -= pivot
        end.location.x = pivot
        parts.append(end)
        joints[name] = dict(joint='hinge', axis=[0., -s, 0.], limits=[-1.5, 1.5],
                            q0=.82, mass=.004, stiffness=.003, rest=0., damping=.00024,
                            friction=0., mu=.56)
    return parts, joints
