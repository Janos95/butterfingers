"""Fire pump discharge outlet, red hand-primer pump, swivel hose coupling, and hose anchor.
For task hose_on_pump (Internet Archive youtube-miazzc_1uL8, 146-158 s, CC BY 3.0).

Thread: standard 1.5-inch NH/NPSH fire hose thread:
  50.5 mm male crest OD, 9 TPI (2.82 mm pitch).
All threaded parts have their thread axis along local +Z, pointing from pump body toward hose.
"""
from math import cos, pi, sin
from models import kit as K
from models.kit import model
from models.threads import ridge

# Shared 1.5-inch fire hose thread parameters (SI, metres)
PITCH = .00282
R_MALE = .02385      # male root radius (crest = 0.02385 + 0.0014 = 0.02525 -> 50.5 mm OD)
OUT = .00140
WIDTH = .00160
FOOT = .00060
PLAY = .00035
R_FEM = R_MALE + OUT + PLAY  # 0.02560 female bore root (crest = 0.02420 -> 1.05 mm radial overlap)
PER_TURN = 48

MALE_Z0 = .0420      # first male thread ridge center in pump_outlet frame
MALE_TURNS = 5.5     # 15.51 mm threaded length (0.0420 to 0.05751), tip at 0.0600
MALE_FACE = .0600    # outlet tip face

RING_Z0 = -.0200     # first female ridge center in hose_coupling/ring frame
RING_TURNS = 3.5     # 9.87 mm threaded length (-0.0200 to -0.01013), seat at 0.0

HP_Z0 = -.0160       # first female ridge center in hand_pump frame
HP_TURNS = 3.0       # 8.46 mm threaded length (-0.0160 to -0.00754), seat at +0.0040 (face_off = 0.0200, matching ring)
HP_FACE = .0040


@model
def pump_outlet():
    """Male 1.5-inch NH discharge nipple on the Mark III fire pump volute.
    Local +Z points OUT of the pump toward the hose.
    z = 0 is the front face of the volute; z = 0.060 is the discharge tip (60 mm free length).
    """
    brass = K.material('pump_outlet_brass', (.46, .35, .17), .35, .82)
    red = K.material('pump_volute_red', (.44, .055, .055), .38, .25)
    bore = .0190
    # Smooth neck from z=0 to z=0.060 with slight lead-in chamfer at tip and base collar at volute
    profile = [
        (bore, 0.),
        (.0290, 0.),
        (.0290, .0060),
        (R_MALE, .0080),
        (R_MALE, .0578),
        (.0226, MALE_FACE),
        (bore + .0008, MALE_FACE),
        (bore, .0590),
    ]
    nipple = K.revolve('nipple', profile, brass, 64)
    # Paint base collar red to match volute
    K.paint(nipple, red, lambda c, n: c.z < .007)
    th = ridge('thread', R_MALE, OUT, WIDTH, PITCH, MALE_TURNS, 0., MALE_Z0, brass, per_turn=PER_TURN, foot=FOOT, face=MALE_FACE)
    return [nipple, th]


@model
def hand_pump_body():
    """Fixed Mark III centrifugal fire pump volute, support cradle, and left-side engine block.
    Placed in world frame (z = 0 is table top).
    Outlet centerline sits at (0, y_volute, 0.20), protruding toward -y from y = +0.060 to y = 0.000
    (when hand_pump_body is placed at at=[0, 0.060, 0], volute front face is at y = 0.060).
    Local origin (0, 0, 0): x=0 aligned with outlet, y=0 at volute front face (behind outlet), z=0 on table.
    """
    red = K.material('pump_pump_red', (.42, .05, .05), .38, .25)
    dark = K.material('pump_pump_dark', (.07, .07, .075), .48, .35)
    alloy = K.material('pump_engine_alloy', (.56, .57, .59), .36, .75)
    steel = K.material('pump_frame_steel', (.16, .16, .17), .42, .65)

    parts = []
    # Main red centrifugal volute housing behind y=0: round drum (R=80 mm, y in [0.000, 0.140], centered at (0, y, 0.20))
    # Matches the round Mark III pump volute in the film and keeps wrist camera >24 mm clear at all turning angles.
    volute_prof = [(0., 0.), (.074, 0.), (.080, .008), (.080, .132), (.074, .140), (0., .140)]
    volute = K.move(K.revolve('volute', volute_prof, red, 48), (0., 0., .20), (-90, 0, 0))
    parts.append(volute)
    # Top filler / priming cap boss on volute (seen in film)
    cap = K.move(K.revolve('top_cap', [(0, 0), (.022, 0), (.022, .020), (.018, .024), (0, .024)], dark, 32), (0, .070, .276))
    parts.append(cap)
    # Right-side suction inlet pipe stub (seen on right of volute in film, y > 0.055 so well behind outlet)
    inlet = K.move(K.revolve('suction_stub', [(0, 0), (.034, 0), (.034, .090), (0, .090)], dark, 32), (.076, .080, .175), (0, 90, 0))
    parts.append(inlet)
    # Support cradle / frame lifting pump to z = 0.20 (stays behind y = 0.005 so space under outlet is clear)
    parts.append(K.box('stand_base', (-.260, .008, .000), (.110, .210, .018), steel, .003, 2))
    parts.append(K.box('stand_post_r', (.025, .018, .016), (.070, .132, .135), steel, .003, 2))
    parts.append(K.box('stand_post_l', (-.070, .018, .016), (-.025, .132, .135), steel, .003, 2))
    # Engine block on the LEFT side (x in [-0.275, -0.118], y in [0.000, 0.195], z in [0.018, 0.305])
    parts.append(K.box('engine_block', (-.275, .000, .018), (-.118, .195, .305), alloy, .010, 2))
    parts.append(K.box('engine_grille', (-.262, -.005, .075), (-.132, .002, .265), dark, .002, 2))
    parts.append(K.box('shaft_housing', (-.122, .040, .155), (-.074, .115, .240), dark, .004, 2))
    return parts


@model
def hand_pump():
    """Red hand-primer pump with integral female 1.5-inch NH thread, yellow label band,
    black front flange, pulled-out brass plunger rod, and black handle.
    Local +Z points away from the pump outlet (same as outlet +Z when assembled).
    z = 0 is the internal seat face; open threaded mouth at z = -0.018.
    """
    red = K.material('pump_hp_red', (.76, .08, .07), .35, .10)
    yellow = K.material('pump_hp_yellow', (.90, .74, .06), .42, .05)
    black = K.material('pump_hp_black', (.04, .04, .045), .55, .10)
    brass = K.material('pump_hp_brass', (.62, .50, .20), .30, .82)

    # Outer barrel + integral female threaded collar (z in [-0.018, 0.132])
    # Collar OD = 60 mm (R = 0.030) for z in [-0.018, 0.006], barrel OD = 50 mm (R = 0.025) for z in [0.006, 0.132].
    # Internal bore R_FEM = 0.02560 from z=-0.018 to z=HP_FACE (+0.0040), solid inner wall behind z=HP_FACE.
    profile = [
        (R_FEM + .0008, -.0180),
        (.0292, -.0180),
        (.0300, -.0170),
        (.0300, .0050),
        (.0250, .0080),
        (.0250, .1320),
        (0., .1320),
        (0., HP_FACE),
        (R_FEM, HP_FACE),
        (R_FEM, -.0168),
    ]
    barrel = K.revolve('barrel', profile, red, 64)
    # Paint dark collar and bright yellow label band on barrel (as in film 1d.jpg/1e.jpg)
    K.paint(barrel, black, lambda c, n: c.z < .006)
    K.paint(barrel, yellow, lambda c, n: .035 < c.z < .098 and c.y > .008)

    th = ridge('thread', R_FEM, -OUT, WIDTH, PITCH, HP_TURNS, 0., HP_Z0, black, per_turn=PER_TURN, foot=FOOT, face=HP_FACE)

    # Front black flange (72 mm OD, z in [0.126, 0.144])
    flange = K.revolve('flange', [
        (.007, .126), (.035, .126), (.036, .128), (.036, .142), (.034, .144), (.007, .144)
    ], black, 48)
    # Pulled-out brass plunger rod (14 mm OD, z in [0.144, 0.264])
    rod = K.revolve('rod', [(0, .142), (.007, .142), (.007, .266), (0, .266)], brass, 24)
    # Black T/cylindrical plunger handle (34 mm OD, z in [0.264, 0.334])
    handle = K.revolve('handle', [
        (0, .264), (.015, .264), (.017, .268), (.017, .330), (.014, .334), (0, .334)
    ], black, 32)
    return [barrel, th, flange, rod, handle]


@model
def hose_coupling():
    """Female 1.5-inch NH swivel fire-hose coupling:
    - Main body (`shank`): 48 mm OD brushed aluminum ferrule (z in [0.001, 0.084]) to which
      the white flat fire hose is stitched and which the second arm holds steady.
    - Hinged swivel nut (`ring`, joint='hinge' around +Z): 62 mm OD dark aluminum collar
      (z in [-0.022, 0.003]) with internal female 1.5-inch NH thread and rotation markers.
    Local +Z points from the open threaded mouth toward the hose (same as outlet +Z when assembled).
    """
    alu = K.material('pump_alu', (.70, .71, .73), .30, .85)
    collar = K.material('pump_collar', (.26, .28, .30), .36, .75)
    stripe = K.material('pump_stripe', (.92, .68, .08), .35, .15)
    band = K.material('pump_band', (.18, .19, .21), .45, .60)

    # Shank / ferrule body: z = 0.0015 to 0.084
    # Front retention collar z=0.0015..0.032 (round R=24.5 mm);
    # Rear wrench-flat ferrule z=0.030..0.084 (octagonal, 46 mm across flats -> R_circum = 0.023 / cos(pi/8) = 0.0249 m)
    # so the holding Franka pads sit flush on flat faces to hold the coupling straight against the hanging hose!
    shank_front = K.revolve('shank_front', [
        (.0185, .0015), (.0250, .0015), (.0250, .0050), (.0240, .0070),
        (.0240, .0320), (.0185, .0320),
    ], alu, 48)
    # Hollow octagonal ferrule z=0.030..0.084 (8-sided outer wall, 46 mm across flats, rotated 22.5 deg so flats align with +-X, +-Y!)
    oct_pts = [(.0249 * cos(pi/8 + 2*pi*k/8), .0249 * sin(pi/8 + 2*pi*k/8)) for k in range(8)]
    ferrule_outer = K.extrude('ferrule_o', oct_pts, .0300, .0840, alu)
    ferrule_bore = K.extrude('ferrule_b', K.circle(.0185, 24), .0280, .0860, alu)
    K.cut(ferrule_outer, ferrule_bore)
    shank = K.group('shank', [shank_front, ferrule_outer])
    K.paint(shank, band, lambda c, n: .052 < c.z < .078)

    # Hinged swivel ring: 12-sided grip collar (62 mm across flats -> R_circum = 0.031 / cos(pi/12) = 0.0321 m), z in [-0.022, 0.0035]
    # 12 flat facets give flat-on-flat jaw torque at every 30 deg stroke while fitting 80 mm jaws with >15 mm spare!
    ring_inner = K.revolve('ring_inner', [
        (R_FEM + .0008, -.0220), (.0295, -.0220), (.0295, .0035),
        (.0258, .0035), (.0258, .0000), (R_FEM, .0000), (R_FEM, -.0208),
    ], collar, 48)
    dod_pts = [(.0321 * cos(pi/12 + 2*pi*k/12), .0321 * sin(pi/12 + 2*pi*k/12)) for k in range(12)]
    ring_outer = K.extrude('ring_outer', dod_pts, -.0215, .0030, collar)
    ring_bore = K.extrude('ring_bore', K.circle(.0288, 32), -.0230, .0050, collar)
    K.cut(ring_outer, ring_bore)
    th = ridge('ring_thread', R_FEM, -OUT, WIDTH, PITCH, RING_TURNS, 0., RING_Z0, collar, per_turn=PER_TURN, foot=FOOT, face=0.0)
    # Drawn Buna-N swivel coupling gasket seated at z in [0.0, 1.4 mm] (clear of shank_front at z=1.5 mm)
    rubber = K.material('pump_gasket', (.05, .05, .055), .75, .0)
    gasket = K.revolve('gasket', [
        (.0192, .0000), (.0260, .0000), (.0260, .0014), (.0192, .0014),
    ], collar, 48)
    ring = K.group('ring', [ring_inner, ring_outer, gasket, th])
    # Paint bright gold/yellow index stripe on +X flat and black rubber on swivel gasket
    K.paint(ring, stripe, lambda c, n: c.x > .028 and abs(c.y) < .009 and -.020 < c.z < .002)
    K.paint(ring, rubber, lambda c, n: -.00005 < c.z < .00145 and (c.x*c.x + c.y*c.y)**.5 < .02575)

    joints = dict(
        ring=dict(joint='hinge', axis=[0., 0., 1.], limits=[-1e4, 1e4], q0=0.,
                  mass=.11, damping=.002, friction=.005, mu=.55)
    )
    return [shank, ring], joints


@model
def hose_anchor():
    """Small dark hose clamp block on the table edge to anchor the far end of the fire hose."""
    dark = K.material('pump_anchor_dark', (.12, .12, .13), .55, .40)
    base = K.box('base', (-.042, -.025, .000), (.042, .025, .006), dark, .001, 2)
    clamp = K.box('clamp', (-.038, -.020, .007), (.038, .020, .020), dark, .002, 2)
    joints = dict(clamp=dict(joint='slide', axis=[0., 0., 1.], limits=[-.0005, .0005], q0=0., mass=5.0, damping=50., friction=50., mu=.6))
    return [base, clamp], joints
