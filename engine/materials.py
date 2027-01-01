"""Look up physical properties shared by all scenes.

    from engine.materials import loose, hinge, slide
    dict(name='bottle', model='olive_pump', at=..., **loose('glass', .31))                    weigh by volume(litres) * DENSITY, or by known things
    dict(name='cabinet', model=..., at=..., joints={'door': hinge(mass=2.0, width=.35)})

The engine takes the root of the product of both frictions, and the jaws have 1: plastic (.25) in the jaws gives .5, on wood (fixed things: .5) .35, on plastic .25.
A sim that passes only with another value is dropped, or says so in its docstring under "Tuned:".
Grip force: up to 40 N, the engine's default for every hand. Never changed per sim.
"""
# plastic, glaze and ROLL: chosen on 6 and checked on 5 other real DROID episodes that no sim was built from. With metal .4 the three
# DROID sims with cutlery still pass. All others are guesses.
MU = dict(glass=.4, glaze=.25, metal=.4, lacquer=.45, plastic=.25, wood=.5, paper=.5, skin=.5, food=.5, cloth=.6, leather=.6, foam=.7, rubber=.9)
ROLL = .0005                                             # m; what rolls is slowed by this over its radius times its weight. Without it pens and sticks roll on where real ones lie still. A loose thing that says nothing gets it too (engine)
GLIDE = .15                                              # chairs and the like, on plastic or felt glides over tile, epoxy, wood: against the floor and all that is fixed. .1 to .3 do
# kg per litre of the material itself; for a hollow thing count the walls and the contents
DENSITY = dict(glass=2.5, glaze=2.3, metal=7.8, aluminium=2.7, plastic=1.0, wood=.65, paper=.8, food=.95, water=1.0, cloth=.3, leather=.9, foam=.05, rubber=1.2)


def loose(material, mass, glide=None):
    """What every loose thing gets: weight, friction, resistance to rolling. A chair: loose('metal', 5.5, glide=GLIDE), with the material of what the hand holds;
    glide is its friction on fixed things, itself, not a root. Without it the feet stick and the chair tips when it is pushed by its back."""
    return dict(mass=mass, friction=MU[material], roll=ROLL, **({'glide': glide} if glide else {}))


def hinge(mass, width, kind='plain', **more):
    """A door or lid of this mass and width (m, from the hinge to its free edge). plain: furniture hinge, no catch. stiff: holds where it is left (friction hinge,
    microwave, small lids). soft: damped toilet lids. fold: paper, cloth or card, as in the spine of a book: .04 N, and the air brakes it (fitted within 1 degree on the falling
    cover of the blue book, .3 s from 80 degrees). Force needed at the free edge: about .5 N, 2 N, .5 N and .04 N plus the weight.
    A lid that a finger pushes or lifts by its surface: mu=MU[its material], as for loose things (else .4).
    On a loose thing (one with `mass`) the lid is a body of its own and takes the thing along; the thing's mass is then that of the rest, without the lid."""
    f, d = dict(plain=(.5, .3), stiff=(2., .5), soft=(.5, 8.), fold=(.04, .19))[kind]
    return {**dict(mass=mass, friction=round(f*width, 4), damping=round(d*width*max(width, .1), 5), mu=.4), **more}


def catch(force, width=1., at=0., **more):
    """What holds a lid or drawer shut until it is pulled with `force` (N) more, at `width` m from the hinge (a slide: leave it out). at: angle in radians or way in m where it
    holds, within `near` of it (.02, .002 m). key='box/button', keyed=.003: pressing that button in by so much lets it go. Give the lid a spring to make it jump up: stiffness (N m per
    radian, N per m), rest (where the spring is slack). To be added to a joint: {**hinge(.1, .08), **catch(3., .08), 'stiffness': .1, 'rest': 1.6}."""
    # Push-push slide: force is inward follower drag below the seat, in N; the outward seat is a stop.
    if more.get('toggle') and (width != 1. or 'bottom' not in more):
        raise ValueError('toggle needs bottom and unit width')
    return dict(hold=round(force*width, 4), at=at, **more)


def slide(mass, kind='runner', **more):
    """A drawer or tray. runner: metal runners, plastic tray boxes: 5 % of its weight. wood: wood on wood, old dressers: 25 %.
    bearing: ball bearings, rolls on after a push: 1.2 % (fitted on the video of the sliding board, where the board loses .2 m/s in a second; the kitchen drawer of push_drawer loses .09)."""
    share, d, least, low = dict(runner=(.05, 3., .4, 1.), wood=(.25, 8., .4, 1.), bearing=(.012, .5, 0, 0))[kind]
    return dict(mass=mass, friction=round(max(least, share*9.81*mass), 2), damping=round(max(low, d*mass**.5), 2), mu=.5, **more)

# What bends (engine/soft.py). Weight kg/m2; stretch, shear N/m; bending N m; how it is pressed: `half` its free thickness (m), `core` what of that is fibre and does not give, `firm` (Pa) of van Wyk's law.
# terry: fabric 1 of nine cotton towels, a thin one (353 g/m2, JTATM 9/3, 2015, jtatm.textiles.ncsu.edu/index.php/JTATM/article/view/7926/4091): weight and thickness (5.01 mm at 100 Pa, 3.18 mm at 1 kPa: with
#   the core, 353 g/m2 of cotton at 1,520 kg/m3, that gives firm and half); friction there .33 to .5 at rest, cloth on what is .5 or so. How firmly the pile holds sideways is a guess.
#   Threads rub on each other (engine/cuda/soft.h, rubs). What a towel does not give back is measured there too; the values come from reproducing those tests:
#   shear, lock: a strip cut at 45 degrees gets 12.4 % longer from .1 to 1 N/cm and keeps 57 % of that; with these two 12.4 and 53 %. NOT the table's "stiffness at shear, 9.9 N/m": its formula is for a load of
#   4.9 N/m, theirs was 100. What holds the threads there, rub[2], is the friction of the cotton below (2HG 5.38 gf/cm, both ways together); it is no value to be fitted: with 6.8 the strip comes out nearly as well,
#   but a towel then stands like a board (towel_over_bar, unlike its film).
#   along, across, rub[:2]: from .1 to 5 N/cm and back it keeps 37 and 28 %; how much longer it gets is not said there: 9.1 % in cotton of 0.6 mm (Kawabata test, pmc.ncbi.nlm.nih.gov/articles/PMC5452122, control).
#   grow and fold: from the same cotton: friction in shear 1.46 times as high at 5 degrees as at .5 (2HG5, 2HG), in bending .55/cm of the stiffness (2HB .113, B .103), and with it `bend` is what lets a strip hang
#   over an edge as far as measured (12.6 mm bending length). stuck: how quickly the friction builds up; with 8 all three shares above come out near at once (53, 37, 30 %).
SHEETS = dict(
    terry=dict(weight=.353, along=3500., across=3500., both=0., shear=31., lock=4., bend=(3.85e-6, 4.0e-6), poisson=0., slow=0., bends=0., stuck=8., rub=(115., 95., 2.64), grow=5.8, fold=2.15e-4,
               half=.0029, core=.00012, firm=175., side=1e8, mu=MU['cloth'], crease=0.),
    # paper: copy paper of 80 g/m2, .106 mm, x along the machine: resistance to bending 110 and 55 mN by ISO 2493 (10 mm long, 38 mm wide, 15 degrees; data sheet cdn.lomax.dk/image/upload/dokumenter/1515200_4.pdf),
    #   as stiffness 60 F l2 / (pi 15 w). along, across: 12 bend/(.106 mm)2, as in a plate that is the same all through; both, poisson and shear are guesses. crease: folded in two and pressed with whatever force it
    #   opens again to 36 degrees within 3 s, and 6 more for ten times as long (arxiv.org/abs/1905.09220): 42 degrees over a net of 10 mm, so take that net. It is also .4 % of strain at the surface, where paper begins
    #   to yield. half, core, firm, press: two sheets begin to touch .13 mm apart and lie on each other at .11 (softer than real paper, whose fibres give way by a few thousandths; harder, and the rounding of places
    #   shakes a sheet that weighs so little). bends: a guess; a hanging sheet then loses 5 % of its swing each time, and the air takes far more.
    paper=dict(weight=.080, along=3.95e5, across=1.96e5, both=5.6e4, shear=1.16e5, lock=0., bend=(3.7e-4, 1.84e-4), poisson=.2, slow=0., bends=2e-3, stuck=0., rub=(0., 0., 0.), grow=0., fold=0.,
               half=.000065, core=.00004, firm=30., press=1e12, side=1e9, mu=MU['paper'], crease=73., pieces=True),
    # card: a playing card, 88 x 63 mm, 1.8 g, .30 mm. bend: E t3/12 with 7 GPa along and 3.5 across: flexural modulus of card stock 3.5 to 10 GPa (US patent 7632566); weight and thickness are those of common cards, not measured
    #   on ours. crease: at .6 % of strain at the surface, a guess: cards are bent to a radius of 25 mm when shuffled and spring back. mu: varnished, a guess.
    card=dict(weight=.325, along=2.1e6, across=1.05e6, both=3e5, shear=6.2e5, lock=0., bend=(1.57e-2, 7.9e-3), poisson=.2, slow=0., bends=2e-3, stuck=0., rub=(0., 0., 0.), grow=0., fold=0.,
              half=.00015, core=.00012, firm=100., press=1e12, side=1e9, mu=.25, crease=40., pieces=True),
    # ribbon: flat cable of a camera or a display (FFC), 1 mm from wire to wire, .17 mm thick, x along the wires. Built up as in the data sheets of such cables: on each side .06 mm of polyester with its glue
    #   (.036 film + .024 glue, the shares are a guess), between them copper .05 x .65 mm. From that, with 4.7 GPa for the film (Kodak's data sheet of polyester film base) and 110 for copper: weight, along, across, bend. No measured bending found.
    #   crease: polyester begins to yield at some 1.5 % at its surface; so it springs back from a radius of 6 mm, and a sharper bend stays as a kink. The copper keeps a little of any bend (a radius of about 60 mm): left out.
    ribbon=dict(weight=.45, along=3.9e6, across=5.0e5, both=1.2e5, shear=1.5e5, lock=0., bend=(2.3e-3, 2.0e-3), poisson=.3, slow=0., bends=2e-3, stuck=0., rub=(0., 0., 0.), grow=0., fold=0.,
                half=.000085, core=.00006, firm=60., press=1e12, side=1e9, mu=MU['plastic'], crease=160., pieces=True),
    # film: motion picture film on acetate, .15 mm thick, 1300 kg/m3; E 3.6 GPa (cellulose acetate 2.4 to 4.1, azom.com ArticleID=1461; films of it 2.5 to 5, US patent 6881454), Poisson's ratio .35 a guess. crease: it may
    #   run round a radius of 4.76 mm (SMPTE RP 74-1992) and springs back.
    film=dict(weight=.195, along=6.15e5, across=6.15e5, both=2.15e5, shear=2.0e5, lock=0., bend=(1.15e-3, 1.15e-3), poisson=.35, slow=0., bends=2e-3, stuck=0., rub=(0., 0., 0.), grow=0., fold=0.,
              half=.000075, core=.00005, firm=60., press=1e12, side=1e9, mu=MU['plastic'], crease=210., pieces=True),
)
# Thin cotton cloths, each measured whole with Kawabata's instruments (KES-F): jersey (vest, underwear), tshirt (outer jersey), shirt (plain weave), trousers (plain weave, 246 g/m2) from table 3 of
#   static.fibre2fashion.com/articleresources/PdfFiles/60/5963.pdf; denim (353 g/m2) from table 3 of li05.tci-thaijo.org/index.php/Textile/article/view/1056.
#   How tshirt stretches is from elsewhere: cotton single jersey, 9.0 % along the wales and 10.3 along the courses at 490 N/m, LT .26 and .40, RT 45 and 48 % (Fig. 1, mean of four; or.niscpr.res.in/index.php/IJFTR/article/view/9540).
#   The outer jersey of the first table has 5 % elastane and yet gives 3.2 %, half of the woven shirt: not a T-shirt.
#   Guesses: lock and stuck as terry's, mu, and that both ways of the cloth are alike (the tables give their mean); of denim also grow (2HG5 is not given: as for trousers).
#   Not found: canvas, fleece. Denim has the weight of a light canvas.
for name, weight, along, shear, bend, rub, grow, fold, half, core, firm in (
        ('jersey', .1255, 716., 26.4, 6.47e-7, (28.7, 1.22), 0., 3.97e-5, .000472, .000041, 513.),
        ('tshirt', .1586, 1195., 27.0, 1.59e-6, (16.3, .92), 0., 2.12e-4, .000480, .000052, 771.),
        ('shirt', .1252, 2516., 29.2, 2.65e-6, (15.1, .61), 5.6, 1.36e-4, .000316, .000041, 380.),
        ('trousers', .246, 2822., 88.8, 1.22e-5, (19.8, 1.74), 15.1, 8.92e-4, .000523, .000081, 579.),
        ('denim', .3536, 2527., 197.2, 2.68e-5, (17.7, 3.04), 15.1, 1.39e-3, .000418, .000116, 270.)):
    SHEETS[name] = dict(SHEETS['terry'], weight=weight, along=along, across=along, shear=shear, bend=(bend, bend), rub=(rub[0], *rub), grow=grow, fold=fold, half=half, core=core, firm=firm)

# Estimated woven nylon backing with compressible pile on both faces.
SHEETS['hook tape'] = dict(SHEETS['terry'], weight=.32, along=5500., across=4200.,
                           shear=450., bend=(1.1e-5, 1.1e-5), half=.00064, core=.00027, firm=900., mu=.62)

# The outermost row of a net is its hem, if there is one here: a towel has no loops there, but its ground fabric folded into three layers. Thickness 2 mm is a guess, by eye.
SHEETS['terry hem'] = dict(SHEETS['terry'], half=.001, core=.00036)
def layers(name, n, sewn=False):
    """The name of a cloth that is `n` layers of this one lying on each other, as one sheet: folded trousers, say, that nobody unfolds. They slip on each other: n times as heavy, as strong and as stiff to bend.
    sewn: a band, stitched so closely that they do not slip: n^3 times as stiff to bend."""
    key, m = f'{name} x{n}{" sewn"*sewn}', SHEETS[name]
    SHEETS[key] = dict(m, **{k: n*m[k] for k in 'weight along across both shear fold half core'.split()}, bend=tuple(n**(3 if sewn else 1)*b for b in m['bend']), rub=tuple(n*r for r in m['rub']))
    return key
# Thin walls of plastic (engine/shells.py), hard and elastic: E (Pa), Poisson's ratio, kg/m3, and their friction in MU. Clear polystyrene: data sheet of BASF Polystyrol 158 K (3.35 GPa by ISO 527, 1050 kg/m3), .33 from
# Callister. Polypropylene: 1.3 GPa in the usual tables (1.1 to 1.6 by grade), .35 to .41 in Machinery's Handbook; 905 kg/m3 is common knowledge, not looked up.
WALLS = dict(polystyrene=dict(young=3.35e9, nu=.33, density=1050., mu='plastic'), polypropylene=dict(young=1.3e9, nu=.40, density=905., mu='plastic'),
             PET=dict(young=2.5e9, nu=.38, density=1340., mu='plastic'))       # sheet for lids and bottles, not stretched: data sheets 2.2 to 2.8e9
AIR = 1.4                                                # kg/m3: 1.2 of the air times the drag of a flat plate, 1.17

# Grains (engine/grains.py). core: points, m; r: the round skin around their hull; mass (kg) or density; mu; roll: resistance to rolling, m (with 0 a ball rolls on for ever; 2e-5 if not said); back: how fast one bounces back; firm: N/m.
# The engine takes the root of the product of both frictions, as everywhere, and between two grains the larger roll and the smaller back.
# chickpea: Konak et al. 2002 at 5 to 17 % water (acikerisim.selcuk.edu.tr/items/6e4f9c39-c228-4a37-b970-a1101bbab5b2): 9.34 x 7.72 x 7.75 mm, .324 g, .238 cm3, so it is more pointed than an egg: four
#   points, one of them the beak, with that volume (and each side 4 % shorter than measured, or it would be too sharp). Friction, bounce and rolling as soybeans among each other (USDA, ars.usda.gov/ARSUserFiles/30200525/432%20Material%20Interaction%20Properties.pdf): .45, .6, .05 of the radius.
# nugget: a decorative glass nugget, 17 mm across, 6.6 mm thick, flat below, domed above. Friction of glass on glaze .15 to .25 from tables, bounce a guess.
GRAINS = dict(
    chickpea=dict(core=[(.002331, 0, -.000335), (-.001429, .001103, -.000782), (-.001429, -.001103, -.000782), (-.000752, 0, .001453)], r=.0026, mass=.000324, mu=.45, roll=0., back=.5, firm=2e4,
                  colour=(.72, .52, .27), rough=.7),
    nugget=dict(core=[(.0073*c, .0073*s, 0) for c, s in ((1, 0), (.7071, .7071), (0, 1), (-.7071, .7071), (-1, 0), (-.7071, -.7071), (0, -1), (.7071, -.7071))]+[(.0036, 0, .0042), (0, .0036, .0042), (-.0036, 0, .0042), (0, -.0036, .0042)],
                r=.0012, density=2500., mu=.2, back=.4, roll=0., firm=5e4, colour=(.12, .35, .55), rough=.1),
)

# Liquids (engine/liquid.py). Water at 20 degrees: 1,000 kg/m3, .072 N/m. angle: at which it meets a wall, 20 to 40 degrees on glass, 70 to 90 on plastic. viscosity, m2/s: real water has 1e-6; the particles need a little more to stay calm.
# firm, Pa: 10 cm of water press it together by half a percent. colour, clear: what a wall of it lets through, as for `clear` in engine/compile.py.
LIQUIDS = dict(
    water=dict(density=1000., tension=.072, angle=50., viscosity=5e-6, firm=1e5, colour=(.90, .96, .98), clear=.97),
)
