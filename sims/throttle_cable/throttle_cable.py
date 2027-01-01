"""Source: https://archive.org/details/youtube-Bm8P_ZxscXU?start=266 | 266–310 s | Licence: CC BY 3.0

Aaron Greenway, How To Fix A Sticky Throttle On A Dirt Bike. Scale estimated
from a 22 mm handlebar. The exposed wire, slot profile, clearances, masses
and stiffness are estimates. The bar stands upright in a bench for one arm.
The bench supports the halves while the arm changes grip. The short exposed
wire flexes between the adjuster and the loose brass nipple. The elbow and stub
of outer sheath are rigid. The rest of the bike, including the return spring
and lever, is omitted. The clip ends before the clamp bolts go in.
"""
import numpy as np
from engine.materials import loose
from tools.run import path


def xyz(x, y, z):
    """Millimetres relative to the foot of the bar, in world metres."""
    return np.array([x, y+330, z])*.001


scene = dict(
    title=('Slide the black grip onto the upright handlebar. Line up the pale index mark with the brass cable end. '
           'Fit the brass end into the slot in the cream cam, then twist the grip counterclockwise as seen from above '
           'to hook it. Close both housing halves around the cam and let go.'),
    task='throttle_cable', exposure=.95,
    objects=[
        dict(name='bar', model='throttle_bar', at=xyz(0, 0, 0)),
        dict(name='grip', model='throttle_grip', at=xyz(0, 130, .05), **loose('rubber', .109)),
        dict(name='elbow', model='throttle_elbow', at=xyz(-84, 0, .05), **loose('metal', .076)),
        dict(name='barrel', model='cable_nipple', at=xyz(-103.5, 0, 14.55), **loose('metal', .0034)),
        dict(name='cover', model='throttle_cover', at=xyz(84, 0, .05), **loose('metal', .046)),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0])],
    cables=[dict(name='wire', radius=.00085, density=.012, EI=.00012, step=.0045,
                 friction=.3, rgb=(.65, .66, .68), points=[xyz(-111, 0, 14.55).tolist()],
                 start=dict(to='elbow', at=[-.0315, 0, .0145], dir=[1, 0, 0]),
                 end=dict(to='barrel', at=[-.003, 0, 0], dir=[-1, 0, 0]))],
    views=[dict(eye=(.105, -.10, .38), target=(0, .36, .066), fov=43)])


def demo():
    keys = []

    def move(t, x, y, z, gap, turn=0, lean=0):
        a, b = np.radians([turn, lean])
        c, s = np.cos(a), np.sin(a)
        jaw = [-s, c, 0]
        up = [c*np.sin(b), s*np.sin(b), np.cos(b)]
        keys.append((t, xyz(x, y, z), np.column_stack([jaw, np.cross(up, jaw), up]), gap*.001))

    # Lift the whole sleeve above the bar before crossing to it.
    move(0, 0, 130, 210, 60)
    move(.7, 0, 130, 108, 60)
    move(1, 0, 130, 108, 30)
    move(1.2, 0, 130, 108, 30)
    move(2.2, 0, 130, 266, 30)
    move(3.1, 0, 0, 266, 30)
    move(3.55, 0, 0, 246, 30)
    move(4.95, 0, 0, 118, 30)
    move(5.25, 0, 0, 118, 55)
    move(5.85, 0, 0, 199, 55)

    # Grasp the cable entry from an angle to keep the wrist clear of the grip.
    move(6.65, -132, 0, 185, 42, lean=-23)
    move(7.65, -132, 0, 15, 42, lean=-23)
    move(7.95, -132, 0, 15, 17, lean=-23)
    move(8.15, -132, 0, 15, 17, lean=-23)
    move(9.35, -48, 0, 15, 17, lean=-23)
    move(9.55, -48, 0, 15, 17, lean=-23)
    move(9.9, -48, 0, 15, 45, lean=-23)
    move(10.3, -94, 0, 46, 45, lean=-23)
    move(11.15, -94, 0, 198, 55, lean=-23)

    # Turn the slot past the barrel, then let the grip settle on the collar.
    move(11.8, 0, 0, 198, 55)
    move(12.4, 0, 0, 116, 55)
    move(12.7, 0, 0, 116, 30)
    move(13.55, 0, 0, 116, 30, 31)
    move(13.85, 0, 0, 116, 56, 31)
    move(14.5, 0, 0, 201, 56, 31)

    # Push the flat spine of the other half and back away.
    move(15.6, 150, 0, 175, 1, lean=40)
    move(16.6, 141, 0, 15, 1, lean=40)
    move(18, 44.4, 0, 15, 1, lean=40)
    move(18.2, 44.4, 0, 15, 1, lean=40)
    move(19, 151, 0, 80, 1, lean=40)
    return path(keys)


def success(r):
    # Both ends of the brass cylinder need to be in the curved part of the slot.
    b, t = r.frame('barrel')
    pin = r.local(t + np.outer([-.0045, .0045], b[:, 2]), 'grip')
    radius = np.linalg.norm(pin[:, :2], axis=1)
    angle = np.degrees(np.arctan2(pin[:, 1], -pin[:, 0]))
    axis = r.local(xyz(0, 0, 8), 'grip')

    # The unbolted housing can turn as a unit on the round bar. Check both
    # shell centres against the shaft and the two pairs of lugs against each other.
    ends = np.array([[0, -.031, .013], [0, .031, .013]])

    halves = [r.frame(name) for name in ('elbow', 'cover')]
    left, right = [ends @ R.T + p for R, p in halves]
    seam = np.linalg.norm(left-right, axis=1)
    offset = max(np.linalg.norm(p-xyz(0, 0, 0)) for _, p in halves)
    return dict(seated=np.linalg.norm(axis) < .0025 and r.tilt('grip') < 1.5,
                hooked=np.all((abs(radius-.0195) < .002) & (angle > 22) & (angle < 38))
                       and abs(pin[:, 2].mean()-.0065) < .0016 and r.tilt('barrel') < 12,
                closed=seam.max() < .003 and offset < .003,
                still=max(r.speed(n) for n in ('elbow', 'cover', 'grip', 'barrel')) < .01,
                released=r.released('grip', 'elbow', 'cover', 'barrel'),
                angle_deg=angle.mean(), seam_mm=seam.max()*1000)
