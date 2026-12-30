"""Finishes and work area from G1_Dex1_Store_Earphones, episode 5. All maps generated here."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from models import kit as K
from models.kit import TEX, model


def _map(name, im, rough, metal=0.):
    path = TEX/f'audio_{name}.png'
    im.save(path)
    return K.material('audio_'+name, image=path, rough=rough, metal=metal)


def _project(ob, project):
    """Choose a planar projection per face, in millimetres. Keep the contact mesh intact."""
    mesh = ob.data
    uv = (mesh.uv_layers.active or mesh.uv_layers.new()).data
    for face in mesh.polygons:
        mapping = project(face.center*1000, face.normal)
        for i in face.loop_indices:
            u, v = mapping(*(mesh.vertices[mesh.loops[i].vertex_index].co*1000))
            uv[i].uv = u, 1-v


def _grille(im, centre, size, pixels):
    """Oval inset at a pixel centre, with size in mm and pixels per mm set by the UV patch."""
    w, h = (round(v*pixels) for v in size)
    patch = Image.new('RGB', (w, h), '#292e36')
    d = ImageDraw.Draw(patch)
    pitch = round(.28*pixels)
    r = round(.105*pixels)
    bevel = round(.025*pixels)
    for row, y in enumerate(range(0, h, round(pitch*.866))):
        for x in range(row % 2*(pitch//2), w, pitch):
            d.ellipse((x-r, y-r, x+r, y+r), '#707580')
            d.ellipse((x-r+bevel, y-r+bevel, x+r, y+r), '#08090d')
    # Clip the holes as a group so the last row can't break the oval outline.
    mask = Image.new('L', (w, h))
    lip = round(.19*pixels)
    ImageDraw.Draw(mask).ellipse((lip, lip, w-1-lip, h-1-lip), 255)
    x, y = round(centre[0]-w/2), round(centre[1]-h/2)
    d = ImageDraw.Draw(im)
    for margin, colour in ((0, '#b6bac1'), (.06, '#494e56'), (.10, '#111318')):
        m = round(margin*pixels)
        d.ellipse((x+m, y+m, x+w-1-m, y+h-1-m), colour)
    im.paste(patch, (x, y), mask)


def _refine(ob, target, normal, pockets=False):
    """Subdivide the finished contact mesh, interpolating UVs on each side of a seam.
    The callbacks use millimetres. Each new point stays within 0.1 mm of its parent edge.
    """
    import bmesh
    mesh = ob.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    # Cutting the long spans across the inner roof gives two shallow dishes
    # and a central web. Leave the lower lining around the buds untouched.
    if pockets:
        spans = [e for e in bm.edges if all(f.material_index == 1 for f in e.link_faces)
                 and min(v.co.z for v in e.verts) > .013 and abs(e.verts[0].co.x-e.verts[1].co.x) > .03]
        cuts = bmesh.ops.subdivide_edges(bm, edges=spans, cuts=15)
        for v in cuts['geom_split']:
            if isinstance(v, bmesh.types.BMVert):
                x, _, z = v.co*1000
                v.co.z += .00009*np.cos(np.pi*(abs(x)-11)/11)*np.clip((z-13)/2, 0., 1.)
    edges, dest = [], {}
    for e in bm.edges:
        a, b = e.verts
        q = target(np.array(a.co)*1000, np.array(b.co)*1000, e)
        if q is not None:
            edges.append(e)
            dest[frozenset((tuple(a.co), tuple(b.co)))] = q/1000
    # Use the two halves of each original edge to recover its new midpoint.
    cuts = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    split = set(cuts['geom_split'])
    for v in cuts['geom_split']:
        if isinstance(v, bmesh.types.BMVert):
            ends = frozenset(tuple(e.other_vert(v).co) for e in v.link_edges if e in split)
            v.co = dest[ends]
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    normals = [loop.vector[:] for loop in mesh.corner_normals]
    for f in mesh.polygons:
        for i in f.loop_indices:
            p = np.array(mesh.vertices[mesh.loops[i].vertex_index].co)*1000
            n = normal(p, f)
            if n is not None:
                normals[i] = n/np.linalg.norm(n)
    mesh.normals_split_custom_set(normals)


def _round_bud(ob, side, eggs, stem):
    # Only the exposed cap of each ellipsoid. Keep the entire equatorial grip band,
    # seating faces and stem, including the facets used to cut the matching well.
    ellipsoids = [(np.array(r)*1000, np.array(c)*[1000*side, 1000, 1000]) for r, c in eggs]
    x, y, radius, _ = stem
    axis = np.array([x*side, y])*1000

    def target(a, b, edge):
        if any(v.co.z < -.0018 for f in edge.link_faces for v in f.verts):
            return
        for r, c in ellipsoids:
            if all(abs(np.linalg.norm((v-c)/r)-1) < 1e-5 for v in (a, b)):
                m = (a+b)*.5
                d = (m-c)*(1/np.linalg.norm((m-c)/r)-1)
                # A partial step towards the ellipsoid keeps the centroid shift below 1%.
                return m+d*min(.155, .068/np.linalg.norm(d))

    def normal(p, f):
        radial = p[:2]-axis
        if p[2] < -1.99 and abs(np.linalg.norm(radial)-radius*1000) < .3 and abs(f.normal.z) < .01:
            return np.r_[radial, 0.]
        if p[2] < -8.6:
            return
        # A single normal per point across the moulded joint. Choosing an
        # ellipsoid per face puts a hard step through the specular highlight.
        (rh, ch), (rt, ct) = ellipsoids
        h, t = (p-ch)/rh, (p-ct)/rt
        blend = np.clip(.5+((np.linalg.norm(h)-1)*min(rh)-(np.linalg.norm(t)-1)*min(rt))/2, 0., 1.)
        return (1-blend)*h+blend*t

    _refine(ob, target, normal)


def _round_case(ob, half, height, lid):
    """Outer roll and curved ends of the shell, keeping the rim loop and jaw flats."""
    K.finish(ob)
    a, b = np.array(half)*1000
    radius = 8.5 if lid else 8.
    start = height*1000-radius
    sign = 1 if lid else -1
    centre = np.array([0., -b, .1]) if lid else np.zeros(3)
    spine = np.array([a-b+.2, .2])

    def roll(p):
        x, y, z = p-centre
        # Radial distance from the rectangle swept by the corner arcs.
        u = np.array([x, y])-np.clip([x, y], -spine, spine)
        rho = np.linalg.norm(u)
        dz = max(0., sign*z-start)
        dr = rho-(b-.2-radius)
        n = np.r_[u*dr/rho, sign*dz]
        return n, radius-np.linalg.norm(n)

    def target(a, b, edge):
        m = (a+b)*.5
        materials = {f.material_index for f in edge.link_faces}
        if materials != {0} or abs(m[2]-centre[2]) < .001:
            return
        n, sag = roll(m)
        if .006 < sag < .1:
            return m+n*(.65*sag/np.linalg.norm(n))

    def normal(p, f):
        if f.material_index == 0 and abs(f.normal.z) < .9999:
            return roll(p)[0]

    _refine(ob, target, normal, pockets=lid)


def finish_bud(ob, vent, side, eggs, stem):
    """Front of the head, back and stem each have their own patch of the atlas."""
    im = Image.new('RGB', (2048, 2048), (246, 247, 251))
    d = ImageDraw.Draw(im)
    # The front speaker sits above the rim and clear of the ear tip. The
    # narrow vent follows the outside of the head towards the stem.
    _grille(im, (552, 458), (5.7, 3.8), 48)
    _grille(im, (1482, 421), (2.5, 5.7), 48)
    for r, colour in ((38, '#9ca1aa'), (33, '#1b1d25'), (23, '#080c18')):
        d.ellipse((738-r, 480-r, 738+r, 480+r), colour)
    _grille(im, (458, 1516), (3., 8.4), 62)
    # Collar, hairline mould parting and the side designation on the stem.
    d.rectangle((0, 1940, 2047, 1951), '#878b92')
    d.rectangle((0, 1952, 2047, 2047), '#bfc3c8')
    d.line((0, 1922, 2047, 1922), '#ced0d4', 4)
    d.text((1540, 1786), 'R' if side > 0 else 'L', fill='#93979d', anchor='mm', font_size=110)
    ob.data.materials[0] = _map(f'phones_{side}', im, .105)

    def atlas(c, n):
        if c.z < -8 or (c.z < -4 and c.y > 1 and n.z > -.45):
            if side*n.x > .4:
                return lambda x, y, z: ((229+31*(y-4.5))/1024, (317-31*z)/1024)
            return lambda x, y, z: ((770+31*(x-side*2.5))/1024, (317-31*z)/1024)
        if c.y >= 0 and side*c.x > 0:
            return lambda x, y, z: ((768+(y-3.9)*24)/1024, (256-z*24)/1024)
        if c.y < 0:
            return lambda x, y, z: ((256+side*x*24)/1024, (256-z*24)/1024)
        return lambda x, y, z: (.54, .08)

    _project(ob, atlas)
    # The existing bevel and end cap are the split charging contact and microphone.
    cap = Image.new('RGB', (256, 256), '#d8d9d8')
    d = ImageDraw.Draw(cap)
    d.rectangle((121, 0, 135, 255), '#37383c')
    d.ellipse((68, 68, 188, 188), '#66696b')
    d.ellipse((77, 77, 179, 179), '#101115')
    contact = _map('ear_contact', cap, .22, .88)
    K.paint(ob, contact, lambda c, n: c.z < -.0214 and n.z < -.2)
    uv = ob.data.uv_layers.active.data
    for f in ob.data.polygons:
        if ob.data.materials[f.material_index] == contact:
            for i in f.loop_indices:
                x, y, z = ob.data.vertices[ob.data.loops[i].vertex_index].co*1000
                uv[i].uv = .5+(x-side*2.5)/6.4, .5+(y-4.5)/6.4
    grille = Image.new('RGB', (640, 320), '#f6f7fb')
    _grille(grille, (320, 160), (5.8, 2.5), 100)
    vent.data.materials[0] = _map('ear_vent', grille, .44, .25)
    _project(vent, lambda c, n: (lambda x, y, z: (.5+x/6.4, .5-(y+1.2)/3.2))
             if n.z > .99 else (lambda x, y, z: (.01, .01)))
    # Export normally splits normals at 35 degrees. Smooth across the stem's 45 degree flats.
    K.finish(ob, angle=49)
    _round_bud(ob, side, eggs, stem)


def finish_case(body, lid, strip, half, low, high):
    b = half[1]
    shell = Image.new('RGB', (1024, 512), (243, 245, 250))
    d = ImageDraw.Draw(shell)
    # Two sides of the hairline where the lid closes, LED lens on the front only.
    d.rectangle((0, 188, 1023, 191), '#b2b3b8')
    d.rectangle((0, 189, 1023, 190), '#666870')
    d.ellipse((505, 240, 519, 254), '#adaeb4')
    d.ellipse((507, 242, 517, 252), '#656a70')
    rng = np.random.default_rng(13)
    for x, y in rng.integers((0, 0), (1024, 512), (100, 2)):
        d.line((x, y, x+1, y+2), '#d1d1d3', 1)
    for x in rng.integers(0, 1024, 72):
        d.line((x, 189, x+2, 192), '#888888', 1)
    case = _map('charge_shell', shell, .11)

    def outside(c, n):
        # Keep the seam at the same height all the way round.
        if n.y < -.8:
            return lambda x, y, z: (.5+x/64, (190-z*10)/512)
        return lambda x, y, z: (.18+x/192, (190-z*10)/512)

    rim = Image.new('RGB', (1024, 448), '#eef0f6')
    d = ImageDraw.Draw(rim)
    d.rounded_rectangle((36, 40, 988, 408), 179, outline='#b0b2ba', width=3)
    collar = _map('case_rim', rim, .24)
    for ob, offset in ((body, 0.), (lid, -b)):
        ob.data.materials[0] = case
        K.paint(ob, collar, lambda c, n: abs(c.z) < .00015 and abs(n.z) > .99)
        _project(ob, lambda c, n: (lambda x, y, z: (.5+x/56, .5-(y-1000*offset)/24.5))
                 if abs(c.z) < .15 and abs(n.z) > .99 else outside(c, n))
    # The white moulding between the two cooler, inset lining panels.
    y, x = np.mgrid[-12:12:480j, -28:28:1120j]
    r = np.hypot((abs(x)-12.7)/11.5, y/8.65)
    colour = np.clip((r-.90)*10, 0., 1.) - .85*np.exp(-((r-.96)/.027)**2)
    lining = np.array([220, 225, 234]) + colour[..., None]*[24, 21, 17]
    lid.data.materials[1] = _map('lid_pockets', Image.fromarray(lining.astype('uint8')), .20)
    uv = lid.data.uv_layers.active.data
    for f in lid.data.polygons:
        if f.material_index == 1:
            for i in f.loop_indices:
                x, y, _ = lid.data.vertices[lid.data.loops[i].vertex_index].co
                uv[i].uv = .5+x/.056, .5+(y+b)/.024
    _round_case(body, half, low, False)
    _round_case(lid, half, high, True)
    hinge = Image.new('RGB', (420, 48), '#bebfc1')
    d = ImageDraw.Draw(hinge)
    for y in range(48):
        a = int(rng.integers(173, 198))
        d.line((0, y, 420, y), (a, a+2, a+5))
    for x in (0, 64, 354, 417):
        d.line((x, 0, x, 47), '#44454b', 4)
    strip.data.materials[0] = _map('hinge_steel', hinge, .27, .86)
    K.fit_uv(strip, (-.0105, -.0028), (.0105, -.0004), (0, 2))


def finish_clamp(parts):
    # Anodised base with recessed hex fasteners. The black jaws stand in for the other hand.
    im = Image.new('RGB', (640, 520), '#272c33')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((17, 17, 623, 503), 14, outline='#16191f', width=4)
    for x in (61, 579):
        for y in (61, 459):
            for r, col in [(32, '#090c10'), (26, '#828690'), (23, '#515560')]:
                d.ellipse((x-r, y-r, x+r, y+r), col)
            d.regular_polygon((x, y, 14), 6, fill='#0e1014')
    parts[0].data.materials[0] = _map('fixture_base', im, .39, .58)
    K.fit_uv(parts[0], (-.032, -.026), (.032, .026))
    rubber = Image.new('RGB', (320, 160), '#15191c')
    d = ImageDraw.Draw(rubber)
    for i in range(0, 160, 8):
        d.line((0, i, 320, i), '#33373b', 2)
    for jaw in parts[1:]:
        jaw.data.materials[0] = _map('fixture_rubber', rubber, .68)
        K.box_uv(jaw, .022)
    return parts


def _laminate():
    """Cream melamine. Long, low-contrast fibres, handling marks and the join behind the buds."""
    rng = np.random.default_rng(56)
    w, h = 2048, 1536
    grain = np.zeros((h, w), np.float32)
    for nx, ny, scale in [(17, 9, 2.7), (9, 164, 3.2), (60, 600, 4.), (w, h, 6.)]:
        a = Image.fromarray(rng.random((ny, nx), dtype=np.float32))
        grain += scale*(np.asarray(a.resize((w, h), Image.Resampling.BICUBIC))-.5)
    im = Image.fromarray((grain[..., None]+np.array([211, 199, 174], np.float32)).astype('uint8'))
    d = ImageDraw.Draw(im)
    d.line((0, 1386, w, 1386), '#b3a792', 3)
    d.line((0, 1387, w, 1387), '#6e6659', 1)
    d.line((0, 1389, w, 1389), '#e2d4ba', 1)
    for x, y in rng.integers((0, 0), (w, h), (270, 2)):
        colour = rng.choice(['#baae97', '#e1d4bb', '#c3b9a5', '#a99f8c'])
        d.line((x, y, x+rng.normal(0, 5), y+rng.normal(0, 3)), fill=colour)
    path = TEX/'audio_worktop.jpg'
    im.save(path, quality=94)
    return K.material('audio_worktop', rough=.61, image=path)


def _computer():
    """The laptop at the left edge of the head camera. Screen faces +y."""
    metal = K.material('audio_graphite', (.285, .30, .36), .36, .65)
    black = K.material('audio_bezel', (.045, .048, .06), .3)
    keys = Image.new('RGB', (960, 640), '#444753')
    d = ImageDraw.Draw(keys)
    d.rounded_rectangle((46, 37, 914, 389), 14, '#1b1c25')
    for row, text in enumerate(('1234567890-+', 'QWERTYUIOP[]', "ASDFGHJKL;' ", 'ZXCVBNM,./  ', '            ')):
        y = 91+row*59
        for col, char in enumerate(text):
            x = 119+col*58+row*8
            if row == 4 and 2 <= col <= 7:
                continue
            d.rounded_rectangle((x, y, x+52, y+51), 6, '#292a34', outline='#555760', width=2)
            d.text((x+12, y+16), char, fill='#c0c2cd', font_size=16)
        for x1, x2 in ((54, 111+row*8), (815+row*8, 905)):
            d.rounded_rectangle((x1, y, x2, y+51), 5, '#292a34', outline='#555760', width=2)
    d.rounded_rectangle((266, 327, 610, 378), 6, '#292a34', outline='#555760', width=2)
    for i in range(15):
        d.rounded_rectangle((54+i*57, 44, 105+i*57, 84), 5, '#282932', outline='#555760')
    d.rounded_rectangle((290, 410, 670, 615), 10, '#4e505b', outline='#22232b', width=3)
    deck = K.box('deck', (-.16, -.11, 0), (.16, .11, .014), metal, .004, 2)
    K.paint(deck, _map('keyboard', keys, .52, .2), lambda c, n: n.z > .99)
    _project(deck, lambda c, n: lambda x, y, z: (.5-x/320, .5+y/220))
    # Small camera previews in the pale pink display seen behind the left gripper.
    screen = Image.new('RGB', (800, 500), '#d9b3bd')
    d = ImageDraw.Draw(screen)
    d.rectangle((0, 0, 800, 24), '#635567')
    d.rectangle((0, 24, 80, 500), '#ae929f')
    for i in range(3):
        x = 100+i*230
        d.rectangle((x, 64, x+216, 218), '#786e78')
        d.polygon([(x, 184), (x+38, 110), (x+178, 110), (x+216, 184)], '#ac9295')
        for j in (0, 1):
            d.line((x+j*216, 210, x+62+j*92, 143), '#413c4a', 24)
        d.rectangle((x, 225, x+130, 232), '#9e818f')
    for y in range(266, 380, 24):
        d.rectangle((100, y, 310+(y*41 % 340), y+7), '#bf9da8')
    screen = screen.filter(ImageFilter.GaussianBlur(1))
    panel = K.box('panel', (-.16, -.007, 0), (.16, 0, .208), black, .002, 2)
    display = K.box('display', (-.153, 0, .012), (.153, .0005, .201), _map('monitor', screen, .25))
    K.fit_uv(display, (-.153, .012), (.153, .201), (0, 2), flip=True)
    hinge = K.move(K.revolve('barrel', [(0, -.13), (.006, -.13), (.006, .13), (0, .13)], metal, 12),
                   (0, -.106, .014), (0, 90, 0))
    return [deck, hinge, *[K.move(o, (0, -.106, .014), (15, 0, 0)) for o in (panel, display)]]


def _pack():
    """Clear thermoformed cover and flanged base around the coloured supplies."""
    clear = K.material('audio_pet', (.96, .975, 1.), .09, clear=.91)
    bottom = K.material('audio_pack_base', (.80, .78, .72), .38)
    parts = [K.box('backing', (-.145, -.082, 0), (.145, .082, .002), bottom, .0007, 1)]
    packs = [(.101, .052, (.22, .66, .78)), (.044, .053, (.86, .28, .37)),
             (-.033, .095, (.96, .72, .16)), (-.103, .04, (.92, .66, .13))]
    for i, (x, width, rgb) in enumerate(packs):
        m = K.material(f'audio_pack_{i}', rgb, .35)
        parts.append(K.box(f'packet_{i}', (x-width/2, -.062, .002), (x+width/2, .062, .031-i*.002), m, .006, 2))
    white = K.material('audio_sticker', (.92, .95, .97), .62)
    for i in range(2):
        parts.append(K.box(f'tab_{i}', (.084, -.055+i*.078, .031), (.117, -.027+i*.078, .0315), white))
    loops = []
    for w, d, z in [(.144, .081, .0021), (.144, .081, .0028), (.138, .075, .003),
                    (.134, .071, .036), (.13, .067, .04)]:
        loops.append([(x, y, z) for x, y in K.rounded_rect((-w, -d), (w, d), .009, 3)])
    # Open underneath, with a thin continuous roof.
    cover = K.loft('cover', loops, clear)
    K.cut(cover, K.loft('void', [[(x, y, z) for x, y in K.rounded_rect((-w, -d), (w, d), .008, 3)]
                                 for w, d, z in ((.1375, .0745, .001), (.1335, .0705, .0355), (.1295, .0665, .0395))], clear))
    return parts+[cover]


@model
def audio_bench():
    """Same bench and datum as washer_bench. Equipment at the two rear corners."""
    from models.mug_rack_and_hardware import washer_bench, _wire
    parts = washer_bench(size=(1.4, 1.))
    top = parts[0]
    top.data.materials[0] = _laminate()
    K.fit_uv(top, (-.70, -.50), (.70, .50))
    parts += [K.move(ob, (.35, -.31, 0), (0, 0, 5)) for ob in _computer()]
    parts += [K.move(ob, (-.445, -.388, 0), (0, 0, -4)) for ob in _pack()]
    lead = K.material('audio_lead', (.085, .09, .115), .54)
    parts.append(K.box('plug', (.514, -.375, .004), (.539, -.363, .012), lead, .002, 1))
    path = K.smooth([(.539, -.369, .008), (.571, -.372, .004),
                     (.622, -.424, .003), (.603, -.491, .003), (.596, -.515, -.016),
                     (.593, -.534, -.147), (.538, -.566, -.369), (.51, -.67, -.704),
                     (.483, -.81, -.737), (.29, -.96, -.737)], 3)
    for p in path:
        p.z = max(p.z, .0028 if p.y > -.50 else -.7372)
    parts.append(_wire('power', path, .0028, lead, 6, (0, 1, 0)))
    return parts


@model
def audio_room():
    """Pale lab walls, grey divider and cool overhead lighting. Floor at z=0."""
    paint = K.material('audio_paint', (.795, .82, .87), .84)
    grey = K.material('audio_divider', (.48, .5, .55), .8)
    trim = K.material('audio_trim', (.345, .37, .41), .49, .3)
    floor = K.material('audio_vinyl', (.40, .415, .46), .48)
    ceiling = K.material('audio_ceiling', (.88, .89, .9), .87)
    parts = [K.box('floor', (-2.6, -2., -.1), (2., 2.4, 0), floor),
             K.box('ceiling', (-2.6, -2., 2.92), (2., 2.4, 3.), ceiling),
             K.box('wall_front', (-2.6, -1.03, 0), (2., -.95, 2.92), paint),
             K.box('wall_back', (-2.6, 2.4, 0), (2., 2.48, 2.92), paint),
             K.box('wall_left', (-2.68, -1.03, 0), (-2.6, 2.48, 2.92), paint),
             K.box('wall_right', (2., -1.03, 0), (2.08, 2.48, 2.92), paint),
             K.box('partition', (-1.04, -.95, 0), (-1., .62, 1.82), grey),
             K.box('skirting', (-1., -.95, 0), (2., -.937, .085), trim, .002, 1),
             K.box('divider_edge', (-1., -.95, 0), (-.988, -.918, 1.82), trim, .002, 1)]
    for i, (x, y, width, strength) in enumerate(((.78, -.28, .21, 20.), (-.85, .03, .16, 22.), (.12, 1.37, .18, 20.))):
        lamp = K.material(f'audio_led_{i}', (.98, .985, 1.), .4, emit=strength)
        parts += [K.box(f'housing_{i}', (x-width/2-.015, y-.6, 2.85), (x+width/2+.015, y+.6, 2.92), ceiling, .005, 1),
                  K.box(f'light_{i}', (x-width/2, y-.58, 2.84), (x+width/2, y+.58, 2.85), lamp)]
    return parts
