"""Episode 1397. Tinted stemware, varnished stand and the YAM test booth."""
import numpy as np
from PIL import Image, ImageDraw

from models import kit as K
from models.glass_tree import glass_tree, stemmed_glass
from models.assembly_room import assembly_room


def _finish(name, base, grain, rough, metal=0):
    file = K.TEX / (name + '.png')
    Image.fromarray(np.clip(base + grain[..., None], 0, 255).astype('uint8')).save(file)
    return K.material(name, rough=rough, metal=metal, image=file)


def _round_shoulder(glass):
    """Round only the two exposed bands below the shoulder where bowls meet."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(glass.data)
    # The inner bowl uses different ring heights. Keep every original ring,
    # including the entire foot, grip, hanging seat and lip.
    bands = {(66.5, 74.), (74., 84.)}  # mm
    edges, slopes = [], {}
    for edge in bm.edges:
        lo, hi = sorted(edge.verts, key=lambda v: v.co.z)
        heights = round(1000*lo.co.z, 1), round(1000*hi.co.z, 1)
        if heights in bands:
            edges.append(edge)
            slopes[sum(heights)/2] = (hi.co.xy.length-lo.co.xy.length)/(hi.co.z-lo.co.z)
    # Lift each new midpoint 90 microns along the section normal, short of
    # the full arc through the old corners.
    split = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    for v in split['geom_split']:
        if isinstance(v, bmesh.types.BMVert):
            normal = v.co.xy.normalized().to_3d()
            normal.z = -slopes[round(1000*v.co.z, 2)]
            v.co += .00009*normal.normalized()
    bm.to_mesh(glass.data)
    bm.free()


@K.model
def tinted_glass(rgb=(.10, .55, .65)):
    """The existing spun section. Extra dye at the lip and in the thicker foot and stem."""
    glass, = stemmed_glass(rgb)
    _round_shoulder(glass)
    dye = np.array(rgb) / max(rgb)
    tag = '_'.join(str(round(c*100)) for c in rgb)
    # A small constant term approximates light scattered in the dyed plastic
    # under the booth diffuser. It keeps overlapping colours from going black
    # without tracing diffuse rays at every pixel of the wrist view.
    glass.data.materials[0] = K.material('tint_'+tag, .44+.41*dye, .09, clear=.997, emit=.105)
    K.paint(glass, K.material('edge_'+tag, .43+.44*dye, .07, clear=.997, emit=.068),
            lambda p, n: p.z > .177 or (p.z < .003 and p.xy.length > .033))
    K.paint(glass, K.material('foot_'+tag, .19+.74*dye, .57),
            lambda p, n: p.z < .069 and p.xy.length < .033)
    return [glass]


@K.model
def scroll_stand():
    parts = glass_tree()
    # Irregular long pores and growth lines under amber lacquer, along the board.
    rng = np.random.default_rng(1397)
    y = np.arange(512)[:, None]

    def noise(h, w):
        field = Image.fromarray(rng.standard_normal((h, w)).astype('f'))
        return np.asarray(field.resize((512, 512), Image.Resampling.BICUBIC))

    line = y + 7*noise(5, 3) + .7*noise(30, 8)
    pores = np.maximum(noise(440, 88)-1.15, 0)
    grain = 4*noise(18, 2) + 3*noise(175, 8) + 2*np.sin(line*.55) - 12*pores + noise(512, 512)*2
    wood = _finish('grinder_honey', [170, 108, 39], grain, .58)
    brass = K.material('grinder_gilt', (.99, .78, .39), .16, .87)
    for ob in parts:
        if ob.name == 'board':
            ob.data.materials[0] = wood
            K.box_uv(ob, .228)
        else:
            ob.data.materials[0] = brass
    return parts


def _fastener():
    # A recessed hex socket painted on the actual head.
    image = Image.new('RGB', (96, 96), '#b4b7b7')
    draw = ImageDraw.Draw(image)
    draw.regular_polygon((48, 48, 27), 6, fill='#dedede')
    draw.regular_polygon((48, 46, 24), 6, fill='#45464a')
    draw.regular_polygon((48, 49, 20), 6, fill='#242529')
    file = K.TEX/'grinder_socket.png'
    image.save(file)
    return K.material('grinder_socket', image=file, metal=.55, rough=.33)


@K.model
def assembly_bay():
    """Fluted white work surface, black mounting apron, pale partitions and slotted rails."""
    parts = []
    rng = np.random.default_rng(381)
    y, x = np.indices((384, 384))
    ridges = 2.2*np.cos(y*np.pi/4) - 4*(y % 8 == 0)
    white = _finish('grinder_polyboard', [232, 231, 222], ridges+rng.normal(0, 1.7, x.shape), .59)
    panel = _finish('grinder_partition', [176, 177, 191], rng.normal(0, 2.5, x.shape), .84)
    anodized = K.material('grinder_channel', (.66, .68, .69), .37, .6)
    slot = K.material('grinder_recess', (.21, .22, .23), .62, .35)
    rubber = K.material('grinder_gasket', (.072, .078, .084), .61)
    steel = _finish('grinder_lacquer', [40, 46, 44], rng.normal(0, 3, x.shape), .41, .36)
    lead = K.material('grinder_lead', (.24, .19, .25), .52)
    socket = _fastener()

    def box(name, lo, hi, mat, r=0., scale=.3):
        parts.append(K.box_uv(K.box(name, lo, hi, mat, r, 2), scale))

    def screw(x, y, z, size=.006):
        head = K.revolve('cap', [(0, 0), (size, 0), (size, .002), (size-.0008, .0028), (0, .0028)], socket, 12)
        K.fit_uv(head, (-size, -size), (size, size))
        parts.append(K.move(head, (x, y, z)))

    # Wider than the video to clear the Franka elbow and the last inverted carry.
    box('top', (-.700, -.33, -.030), (.700, .50, 0), white, .002, .192)
    box('support', (-.695, -.323, -.054), (.695, .499, -.030), anodized, .001)
    box('back', (-.701, .501, -.029), (.701, .521, .75), panel, .0015)
    box('rear_channel', (-.700, .478, 0), (.700, .501, .008), slot)
    for y0 in (.478, .492):
        box('flange', (-.699, y0, .008), (.699, y0+.009, .013), anodized, .0008)
    # Slotted extrusion extending past the worktop on the right, as in the top view.
    # Leave the Franka's separate floor pedestal clear of both sections.
    for left, right in ((-.700, .07), (.29, .795)):
        box('beam', (left, -.498, -.055), (right, -.330, -.009), slot, .002)
        for i in range(4):
            y0 = -.497+i*.042
            for offset in (0, .024):
                box('land', (left, y0+offset, -.009), (right, y0+offset+.017, -.004), anodized, .001)
        box('mounting_plate', (left+.003, -.496, -.004), (min(.624, right-.003), -.332, -.001), steel, .001)
    for s in (-1, 1):
        def span(a, b):
            return sorted((s*a, s*b))

        l, h = span(.701, .721)
        box('return', (l, -.33, -.03), (h, .500, .75), panel, .0015)
        l, h = span(.677, .701)
        box('channel', (l, -.33, 0), (h, .478, .008), slot)
        for a in (.677, .692):
            l, h = span(a, a+.009)
            box('flange', (l, -.33, .008), (h, .478, .013), anodized, .0008)
        l, h = span(.700, .724)
        box('edge_post', (l, -.353, 0), (h, -.33, .751), anodized, .001)
        box('seal', (l+.008, -.354, 0), (h-.008, -.353, .751), rubber)
        l, h = span(.679, .700)
        box('upright', (l, .48, .013), (h, .501, .75), anodized, .001)
        box('seal', (l+.007, .479, .013), (h-.007, .48, .75), slot)
        # Angle brackets fastening the lower track to the posts.
        outline = [(s*x0, z) for x0, z in ((.615, .013), (.679, .013), (.679, .077),
                                           (.671, .077), (.615, .021))]
        parts.append(K.extrude('brace', outline[::s], .482, .496, anodized, .001, 1, axes='xzy'))
        for x0, z in ((.64, .025), (.666, .05)):
            screw(0, 0, 0, .005)
            K.move(parts[-1], (s*x0, .482, z), (90, 0, 0))
        for y0 in (-.31, .456):
            box('tab', (l, y0-.016, .013), (h, y0+.016, .016), steel, .001)
            screw(.689*s, y0, .016)
        for x0 in (.28, .60):
            screw(x0*s, .489, .013)
        for x0 in (.39, .598):
            for y0 in (-.469, -.36):
                screw(x0*s, y0, -.001, .009)
        # Strain relief and cable droop below the front beam, outside the work area.
        l, h = span(.495, .545)
        box('anchor', (l, -.506, -.05), (h, -.498, -.012), steel, .002)
        boot = K.revolve('strain_relief', [(0, 0), (.015, 0), (.015, .009), (.011, .011),
                                           (.009, .034), (.007, .035), (0, .035)], rubber, 12)
        parts.append(K.move(boot, (.52*s, -.506, -.031), (90, 0, 0)))
        cable = [(.52, -.541, -.031), (.52, -.567, -.034), (.54, -.598, -.104),
                 (.596, -.566, -.22), (.627, -.47, -.259), (.65, -.44, -.34)]
        parts.append(K.sweep('lead', K.smooth([(s*x0, y0, z) for x0, y0, z in cable], 4),
                             K.circle(.0055, 8), lead))
        l, h = span(.624, .676)
        for y0 in (-.414, .455):
            top = -.055 if y0 < 0 else -.054
            box('leg', (l, y0-.026, -.722), (h, y0+.026, top), steel, .003)
            box('shoe', (l-.002, y0-.028, -.7497), (h+.002, y0+.028, -.722), rubber, .003)
    return parts


@K.model
def stemware_room():
    """A broad overhead diffuser in the white room around the booth."""
    shell = assembly_room(ground=(.34, .41, .40))[:6]
    mat = K.material('grinder_softbox', (1., .993, .967), emit=9.)
    shell.append(K.box('diffuser', (-.87, -.62, 1.43), (.43, -.19, 1.46), mat))
    return shell
