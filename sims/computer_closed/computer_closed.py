"""Source: https://holoassist.github.io/ (dataset) | 152–199.6 s | Licence: CDLA-Permissive-2.0

Put a computer back together: graphics card into its slot, lever over the brackets, side cover on. HoloAssist R209-16Nov-GraphicsCard, 152 to 199.6 s (CDLA-Permissive-2.0).
Chain: card out of the hand into the free slot (tongue of its bracket in the pocket, contacts in the slot, tab on the ledge), lever swung down over the brackets until it catches, side cover from the edge of the tray, its tabs into the slots
hidden behind the tower's front, pushed forward, laid flat. A card 1.3 mm too high keeps the lever open by 2.4 degrees, and the cover then hides both.
Tight: card in its slot +-.3 mm, tabs of the cover 1 mm. Own path (Franka) 38.7 s.
Guessed: all sizes inside the tower, place and catch of the lever, weights. Left out: the force of the card's contacts, the latch in the cover's handle. The other card is in already (in the film it went in just before), the tower is fixed,
the card begins in the hand.
"""
import numpy as np

from engine.materials import hinge, catch, loose

DESK, SLOT = -.0142, -.046
HAND = np.array([-.100, -.0535, .300])                    # where the hand begins, the card between its fingers

LIES = [-0.4785, .0, -0.0964, 0., 0.14436, 0., 0.98953]

scene = dict(
    title='Close up the computer: the graphics card in your hand all the way in the free slot beside the other card, the black lever at the back shut over the ends of both cards, and the black side cover on, level with the tower and tight against its front',
    task='computer_closed', exposure=1., holding=.0166, clearance=.3,
    objects=[
        dict(name='card', model='graphics_card', at=[HAND[0]+.100, HAND[1]+.0075, HAND[2]-.0760], **loose('metal', .19)),
        dict(name='tower', model='open_tower', at=[0, 0, 0], joints=dict(lever={**hinge(.03, .13, 'stiff'), **catch(4., .13)})),
        dict(name='card_2', model='graphics_card', at=[0, -.0866, 0]),
        dict(name='cover', model='tower_cover', at=LIES[:3], quat=LIES[3:], **loose('metal', .95)),
        dict(name='tray', model=('yellow_tray', dict(size=(.88, .50))), at=[-.055, 0, 0]),
        dict(name='desk', model=('stool_assembly_table', dict(size=(1.9, 1.3), height=.60, rgb=(.12, .12, .13))), at=[-.1, 0, DESK]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.7, floor='planks', back='white', left='white')), at=[0, 0, DESK-.60]),
    ],
    views=[dict(eye=(.25, -.45, .60), target=(-.10, -.02, .08), fov=50), dict(eye=(.45, .35, .62), target=(-.10, -.02, .08), fov=52)],
)


def success(r):
    R, p = r.frame('card')
    K, k = r.frame('cover')
    c = np.array([[x, y, .169] for x in (-.217, .189) for y in (-.174, .174)])
    d = c@K.T+k-c
    e = np.array([[-.189, 0, .1215], [-.050, 0, .0186], [-.1355, 0, .0186]])
    g = e@R.T+p-[0, SLOT, 0]-e                              # tab of the bracket and both ends of the contacts, from their places in the free slot
    lever = r.angle('tower/lever')
    return dict(card_in=np.abs(g[:, 2]).max() < .0012 and np.abs(g[:, 1]).max() < .0015 and np.abs(g[:, 0]).max() < .0015, lever_shut=lever < 1.5, cover_level=np.abs(d[:, 2]).max() < .0015, cover_at_the_front=np.abs(d[:, 0]).max() < .0015, sideways=np.abs(d[:, 1]).max() < .0025,
                still=max(r.speed('cover'), r.speed('card')) < .01, let_go=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('cover', 'card')) > .03,
                card_high_mm=1e3*g[:, 2].max(), lever_deg=lever, high_mm=1e3*d[:, 2].max(), back_mm=-1e3*d[:, 0].min(), side_mm=1e3*np.abs(d[:, 1]).max())
