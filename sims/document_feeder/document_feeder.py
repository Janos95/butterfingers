"""Source: https://holoassist.github.io/ (dataset) | 39–49 s | Licence: CDLA-Permissive-2.0

HoloAssist R087-27July-SmallPrinter, Wang et al. Pick one printed page
from beside a desktop inkjet and slide it into the top document feeder.
Assume US Letter and 80 gsm. Estimated from the page: 422 mm printer,
226 mm between guides, 13 degree extension, 20 mm to stop under hood.
Approximate the partly hidden pickup by two loose pages with the top
one projecting 26 mm over the desk at its short edge. No motor feed.
The leading edge should be well under the hood (at least 11 mm),
and the page should follow the tray within 12 mm, less than the
guide height. A corner on a guide or an arch from a jam fails.
The saved calls simplify the pickup to 2.5 mm and use hand-tuned
waypoints for the descent. Start with the free edge hanging above
the bed, draw the page to the right as it lands, then slide it 48 mm
left and open the jaws before withdrawing the lower finger.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from sims.page_on_scanner.page_on_scanner import printed, BLANK


def form(table):
    return np.ascontiguousarray(np.rot90(printed(table), -1)), BLANK, .297


scene = dict(
    task='document_feeder',
    title='Take only the upper printed page from the desk. Slide its left short edge under the hood between the two grey guides on top of the printer until it reaches the stop. Leave it print side up on the feeder tray and the other page on the desk.',
    exposure=.75, start_over='path first',
    objects=[
        dict(name='printer', model='feeder_printer', at=[0, 0, 0]),
        dict(name='desk', model='scan_desk', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=1.6, y0=-2.6, y1=1.0, floor='grey', back='white', left='windows')), at=[0, 0, -.8]),
    ],
    sheets=[dict(name=name, stuff='paper', size=(.2794, .2159), grid=.016 if name == 'page' else .029,
                 at=(x, y, z), yaw=np.radians(angle), faces=form(name == 'page'))
            for name, x, y, z, angle in [('other', .209, -.046, .00007, 0), ('page', .237, -.063, .0002, 5)]],
    views=[dict(eye=(.38, -.91, .84), target=(0, -.02, .12), fov=49),
           dict(eye=(-.49, -.65, .74), target=(0, 0, .125), fov=55)],
)


def success(r):
    page = r.sheet('page')
    edge = page.edge('left')
    p = page.p
    a, b, c = p[page.tri].transpose(1, 0, 2)
    surface = .202 + np.maximum(0, p[:, 0]+.120)*np.tan(np.radians(13))
    return dict(at_stop=np.all(abs(edge[:, 0]+.240) < .009),
                between_guides=abs(p[p[:, 0] < -.133, 1]).max(initial=0) < .113,
                face_up=(np.cross(b-a, c-a)[:, 2] > 0).all(),
                on_tray=(abs(p[:, 2]-surface) < .012).all(),
                other_on_desk=r.sheet('other').p[:, 2].max() < .01,
                released=page.let_go(), settled=page.still() < .005,
                edge_mm=edge[:, 0].max()*1000, offset_mm=abs(p[:, 1]).max()*1000)


def demo():
    from tools.run import path

    def pose(t, xyz, tilt, yaw=0, gap=0):
        R = Rotation.from_euler('ZY', [yaw, 90-tilt], degrees=True).as_matrix()
        return t, xyz, R, gap

    return path([
        pose(0, [.37, -.14, .108], 28, 5, .036),
        pose(.7, [.439, -.045, .005], 4, 5, .022),
        pose(1.2, [.371, -.051, .0007], 4, 5, .022),
        pose(1.5, [.371, -.051, .0007], 4, 5),
        pose(1.8, [.371, -.051, .0007], 4, 5),
        pose(2.5, [.36, -.047, .125], 39, 5),
        pose(3.6, [.31, -.027, .355], 75, 3),
        pose(4.6, [.219, 0, .530], 82),
        pose(6.1, [-.173, 0, .530], 84),
        pose(6.5, [-.173, 0, .530], 84),
        pose(7.0, [-.120, 0, .464], 64),
        pose(7.6, [-.024, 0, .393], 49),
        pose(8.4, [.064, 0, .298], 25),
        pose(8.8, [.081, 0, .254], 10),
        pose(9.4, [.030, 0, .249], 12),
        pose(9.7, [.030, 0, .249], 12),
        pose(10.0, [.030, 0, .249], 12, 0, .009),
        pose(10.6, [.108, 0, .248], 12, 0, .009),
        pose(11.2, [.119, 0, .315], 12, 0, .009),
    ])
