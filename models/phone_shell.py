"""White smartphone and clear flexible bumper. Long axis X, screen up."""
from models import kit as K


@K.model
def white_smartphone():
    ceramic = K.material('phone_white', (.94, .93, .90), .28)
    glass = K.material('sleeping_screen', (.047, .051, .085), .15)
    steel = K.material('phone_trim', (.73, .72, .68), .29, .72)
    body = K.extrude('phone', K.rounded_rect((-.070, -.034), (.070, .034), .007, 5),
                     0, .009, steel, .0008, 2)
    K.paint(body, ceramic, lambda c, n: abs(n.z) > .91)
    screen = K.extrude('display', K.rounded_rect((-.059, -.031), (.059, .031), .0015, 3),
                       .0089, .00908, glass)
    speaker = K.extrude('speaker', K.rounded_rect((.063, -.006), (.0644, .006), .00065, 4),
                        .0089, .00908, glass)
    key = K.move(K.revolve('key', [(.0039, .0089), (.0045, .0089), (.0045, .00908),
                                   (.0039, .00908)], steel, 24), (-.0645, 0, 0))
    return [body, screen, speaker, key]


@K.model
def clear_phone_shell():
    plastic = K.material('clear_bumper', (.79, .92, .95), .21, clear=.83)
    outline = K.rounded_rect((-.073, -.037), (.073, .037), .0085, 6)
    parts = [K.extrude('back', outline, 0, .0016, plastic, .00035, 2)]
    joints = {}
    # Continuous back and end stops. Leave the long edges free to flex at the corners.
    for i in range(2):
        end = K.extrude(f'end{i}', [(.0708, .0015), (.073, .0015), (.073, .012),
                                   (.072, .012), (.0708, .009)], -.0285, .0285, plastic, .0003, 2, axes='xzy')
        parts.append(K.move(end, rot=(0, 0, i*180)))
        side = K.box(f'side{i}', (-.029, .0347, .0015), (.029, .037, .009), plastic, .0005, 2)
        parts.append(K.move(side, rot=(0, 0, i*180)))
        for j in range(2):
            name = f'rim{i}{j}'
            # Section relative to the bend line. Sloping lead-in and an undercut.
            section = [(-.0012, 0), (.0012, 0), (.0012, .0143), (-.0008, .0143),
                       (-.0032, .0101), (-.0032, .0097), (-.0012, .0091)]
            lip = K.extrude(name, section, -.0173, .0173, plastic, .00018, 2, axes='yzx')
            lip.location = ((2*j-1)*.0467, (1-2*i)*.0358, .0016)
            lip.rotation_euler.z = i*3.141592653589793
            parts.append(lip)
            joints[name] = dict(joint='hinge', axis=[-1., 0., 0.], limits=[-.15, .55], q0=0.)
    return parts, joints
