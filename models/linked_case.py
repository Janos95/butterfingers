"""Class 15 sewing bobbin case, race and spool."""
from math import pi
from models import kit as K


@K.model
def linked_race():
    metal = K.material('steel', (.55, .54, .52), .37, .78)
    dark = K.material('dark', (.12, .12, .13))
    shell = K.material('ivory', (.88, .88, .87))
    race = K.tube('race', .0162, .023, .003, .015, metal, 64, rot=(-90, 0, 0))
    K.cut(race, K.box('notch', (-.0018, 0, .014), (.0018, .020, .020), metal))
    pin = K.move(K.revolve('pin', K.mm([(0, -4), (1.65, -4), (2.05, -3.5), (2.05, -2.3),
                                        (1.69, -2.1), (1.69, -1.3), (2.05, -1.1), (2.05, 15), (0, 15)]),
                           metal, 32), rot=(-90, 0, 0))
    housing = [K.box(n, K.mm(lo), K.mm(hi), m) for n, lo, hi, m in [
        ('rear', (-76, 15, -43), (81, 21, 44), dark),
        ('roof', (-76, -24, 23), (81, 17, 45), shell),
        ('base', (-76, -65, -43), (81, 17, -23), shell),
        ('left', (-76, -18, -23), (-25, 15, 23), dark),
        ('right', (25, -18, -23), (81, 15, 23), dark),
    ]]
    return [race, pin, *housing]


@K.model
def linked_bobbin_case():
    metal = K.material('polished', (.76, .73, .72), .26, .77)
    shell = K.move(K.revolve('cup', K.mm([(2.23, 0), (11.5, 0), (11.5, 13.4), (10.55, 13.4),
                                          (10.55, 1.1), (2.87, 1.1), (2.87, 13.4), (2.23, 13.4)]),
                             metal, 32), rot=(-90, 0, 0))
    tab = K.box('tab', (-.015, -.0007, -.003), (0, .0007, .003), metal, .0003)
    K.cut(tab, K.box('clear', (-.0105, -.002, -.00235), (-.0055, .002, .00235), metal))
    lever = K.group('lever', [tab])
    lever.location = (.008, -.0017, 0)
    # Groove on the pin is centred at y=-1.7 mm in the race (3.2 mm in front of the shell).
    plate = K.box('plate', (.00184, -.00341, -.00065), (.0078, -.00299, .00065), metal, .00004)
    gate = K.box('gate', (.01066, .01312, -.0012), (.01148, .01337, .0012), metal, .00004)
    K.cut(shell, K.box('slot', (.0101, .013, -.00135), (.012, .0136, .00135), metal))
    finger = K.box('finger', (-.00095, .004, .011), (.00095, .009, .0185), metal, .00025)
    return [shell, plate, gate, finger, lever], dict(
        plate=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .00065], q0=.00065),
        gate=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .0011], q0=.0011),
        lever=dict(joint='hinge', axis=[0., 0., 1.], limits=[0., pi/2], q0=pi/2))


@K.model
def linked_spool():
    mat = K.material('thread', (.45, .12, .17))
    profile = [(3.1, 0), (10.25, 0), (10.25, .6), (9.35, .6),
               (9.35, 10.9), (10.25, 10.9), (10.25, 11.5), (3.1, 11.5)]
    return [K.move(K.revolve('spool', K.mm(profile), mat, 24), rot=(-90, 0, 0))]
