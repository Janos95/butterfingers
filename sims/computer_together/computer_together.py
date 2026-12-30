"""Source: https://huggingface.co/datasets/FraunhoferIPK/IndEgo/resolve/main/Mistake_Detection/Task_22/mp4_480/22_u01_r07_c_01_480.mp4 | 38–142 s | Licence: CC BY 4.0

An open computer is put together: both ends of the red cable, memory bar, plug of the fan, battery, side cover. IndEgo, Mistake_Detection task 22 (22_u01_r07_c_01), 38 to 142 s (CC BY 4.0, Fraunhofer IPK).

A CHAIN: six parts, any order, every seat lies under the cover at the end. The set films this very work with its typical faults: battery loose, memory loose, disk or fan not plugged in.
Known: SATA plugs and sockets, header of a fan (2.54 mm, plug 10.2 x 5.8), CR2032 (20 x 3.2) and the hooks of its holder, DDR memory and slot are drawn to their standard sizes. Room between plug and tongue 0.25 mm a side, holes over pins 0.3 mm; tongues and walls of the SATA sockets are bevelled by 0.45 mm at the mouth.
Guessed: the case (that of computer_closed), places on the board, length of the red cable 0.61 m, masses.
Hidden: whether each plug sits on its floor (0.9 mm; seated and pulled by its cable it stands 0 to 0.6 mm high), whether the fan's plug stands on its four pins or beside them, whether the battery lies under both hooks and its spring or only on them, whether both ends of the memory are down with the clips over them.
STAND-INS: the friction of the contacts is a spring catch in each socket (0.05 to 0.2 Nm a radian); the clips of the memory turn hard, where the real bar pushes them; plugs weigh 6 g instead of 2 to 4; the red bin is 19 mm high, the real one higher; the disk's power plug sits further from the socket; the cover starts beside the case, not behind it; one arm, where the film has two hands. Left out: plugging in the power, wiping the case.
"""
import numpy as np

from engine.materials import catch, loose

BOARD = .016                                             # as in models/coffee_and_tools.py: top of the main board, floor of a socket over it, and the places of the sockets
SATA, DISK, FAN, CELL, RAM = np.array([.033, -.112, .01801]), np.array([.075, -.035, .036]), np.array([-.072, -.050, .01801]), np.array([-.068, -.108, .01721]), np.array([-.004, -.005, .01921])
BIN = np.array([-.36, -.285])
LIES = [-.464, 0., -.1474, 0., .02853, 0., .99959]       # the cover flat on the desk: on the tub of its handle and on its front edge
_s, _c = np.sin(np.radians(5)), np.cos(np.radians(5))
LEANS = (np.array([-_s, _s, _c, _c])*np.sqrt(.5)).tolist()
RED = (.75, .02, .06)
spring = lambda k, first: dict(mass=.003, friction=.0006, damping=.0004, mu=.25, stiffness=k, rest=-first)

scene = dict(
    title='Put the computer together: both ends of the red cable plugged in all the way, one in the orange socket on the main board and one in the disk, the green memory bar in the blue slot, down at both ends with both white clips shut, the white plug of the fan '
          'all the way down on its four pins, the round battery flat in its round holder under the two hooks and the spring, plus side up, and the black cover on, level all round and tight against the front',
    task='computer_together', exposure=.8, clearance=.2, physics=dict(substeps=12),
    objects=[
        dict(name='red_plug', model='red_plug', at=[-0.22875, -0.33722, 0.00026], yaw=-49.81, **loose('plastic', .006)),
        dict(name='disk_plug', model='disk_plug', at=[0.34801, -0.28849, 0.0034], yaw=-19.77, **loose('plastic', .006)),
        dict(name='fan_plug', model='fan_plug', at=[FAN[0], -.044, .0163], **loose('plastic', .006)),
        dict(name='memory', model='memory', at=[BIN[0], BIN[1]+.0524, .0022], quat=LEANS, **loose('plastic', .022)),
        dict(name='battery', model='desktop_cell', at=[BIN[0]+.004, BIN[1]-.022, .0023], yaw=25, **loose('metal', .003)),
        dict(name='bin', model='desktop_bin', at=[*BIN, .0001], **loose('plastic', .12)),
        dict(name='computer', model='desktop', at=[0, 0, 0], joints=dict(clip_a=dict(mass=.004, friction=.025, damping=.0002, mu=.25), clip_b=dict(mass=.004, friction=.025, damping=.0002, mu=.25),
             catch_board=spring(.2, .08), catch_disk=spring(.2, .08), catch_fan=spring(.10, .08), catch_cell=spring(.05, .06))),
        dict(name='cover', model='black_cover', at=LIES[:3], quat=LIES[3:], **loose('metal', .95)),
        dict(name='desk', model='desktop_bench', at=[-.12, .05, -.0001]),
        dict(name='room', model='desktop_lab', at=[0, 0, -.7201]),
    ],
    cables=[
        dict(name='red_cable', radius=.0026, density=.030, EI=3e-4, friction=.35, step=.010, rgb=RED, start=dict(to='red_plug', at=[0, .012, .013], dir=[0, 1, 0]), end=dict(to='disk_plug', at=[-.024, 0, 0], dir=[-1, 0, 0]),
             points=[[-0.203, -0.3156, 0.0082], [-0.172, -0.2906, 0.004], [-0.1397, -0.2671, 0.0025], [-0.1058, -0.2459, 0.0025], [-0.07, -0.228, 0.0025], [-0.0323, -0.2147, 0.0025], [0.0068, -0.2069, 0.0025], [0.0467, -0.2049, 0.0025], [0.0866, -0.2081, 0.0025], [0.1259, -0.2153, 0.0025], [0.1646, -0.2252, 0.0025], [0.2029, -0.2367, 0.0025], [0.2409, -0.2494, 0.0025], [0.2785, -0.2631, 0.0027]]),
        dict(name='fan_lead', radius=.0015, density=.010, EI=3e-6, step=.005, rgb=(.05, .05, .055), start=dict(to='world', at=[FAN[0], -.026, .0555], dir=[0, -1, 0]), end=dict(to='fan_plug', at=[0, 0, .013], dir=[0, 0, 1]),
             points=[[FAN[0], -.038, .0555], [FAN[0], -.050, .052], [FAN[0], -.053, .042], [FAN[0], -.047, .034]]),
        # a lead from the power supply to the board, fast at both ends. With it more than eight nodes are held by bodies, and only then does the engine count the mass of a light plug in what touches its cable (without it: broken physics when a plug is jammed)
        dict(name='board_lead', radius=.0019, density=.012, EI=2e-5, step=.008, rgb=(.80, .66, .06), start=dict(to='world', at=[-.150, .0955, .052], dir=[0, -1, 0]), end=dict(to='world', at=[-.150, .076, .0185], dir=[0, 0, 1]),
             points=[[-.150, .0855, .0515], [-.150, .0775, .044], [-.150, .076, .034]]),
    ],
    views=[dict(eye=(-.20, .50, .95), target=(-.16, -.10, .02), fov=60), dict(eye=(-.10, .12, .42), target=(-.02, -.06, .03), fov=58)],
)


def off(r, name, seat, to=np.eye(3)):
    """How far a thing is from its seat (m, in the room's axes) and how much it is turned (degrees)."""
    R, p = r.frame(name)
    return p-seat, float(np.degrees(np.arccos(np.clip((np.trace(R.T @ to)-1)/2, -1, 1))))


def let_go(r, names):
    """The jaws hold and touch nothing: 1 cm away from every part, or shut and clear above them all."""
    g, away = r.states[-1, r.index('hand'), 13], r.released(*names, hands=('hand',), clearance=.01)
    return bool(away or g < .005 and r.frame('hand')[1][2] > .20)


def success(r):
    a, at = off(r, 'red_plug', SATA)
    b, bt = off(r, 'disk_plug', DISK)
    f, ft = off(r, 'fan_plug', FAN)
    m, mt = off(r, 'memory', RAM)
    R, _ = r.frame('memory')
    ends = [1e3*(m+R @ [0, s*.0666, 0])[2] for s in (-1, 1)]
    B, c = r.frame('battery')
    c = c-CELL
    clips = [r.angle('computer/clip_a'), r.angle('computer/clip_b')]
    K, k = r.frame('cover')
    e = np.array([[x, y, .169] for x in (-.217, .189) for y in (-.174, .174)])
    d = 1e3*(e @ K.T+k-e)
    names = ('red_plug', 'disk_plug', 'fan_plug', 'memory', 'battery', 'cover')
    moves = max(float(np.ptp(r.states[-50:, r.index(n), :3], axis=0).max()) for n in names)            # by place, not by speed: a plug may hum in its socket by a micrometre
    return dict(red_in_board=bool(abs(a[2]) < .0009 and np.abs(a[:2]).max() < .001 and at < 8), red_in_disk=bool(abs(b[0]) < .0009 and np.abs(b[1:]).max() < .001 and bt < 8), fan_in=bool(abs(f[2]) < .0007 and np.abs(f[:2]).max() < .001 and ft < 8),
                memory_down=bool(max(map(abs, ends)) < .5 and np.abs(m[:2]).max() < .001), clips_shut=max(clips) < 6, battery_in=bool(abs(c[2]) < .0006 and np.hypot(*c[:2]) < .0012 and B[2, 2] > .998),
                cover_level=bool(np.abs(d[:, 2]).max() < 1.5), cover_at_the_front=bool(np.abs(d[:, 0]).max() < 1.5 and np.abs(d[:, 1]).max() < 2.5), still=moves < .001, let_go=let_go(r, names),
                red_board_mm=1e3*a[2], red_disk_mm=-1e3*b[0], fan_mm=1e3*f[2], fan_side_mm=1e3*f[0], memory_a_mm=ends[0], memory_b_mm=ends[1], clip_a_deg=clips[0], clip_b_deg=clips[1], battery_mm=1e3*c[2], battery_tilt=float(np.degrees(np.arccos(min(1, B[2, 2])))),
                cover_high_mm=d[:, 2].max(), cover_back_mm=-d[:, 0].min())
