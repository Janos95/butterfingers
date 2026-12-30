"""Original artwork for the DIMMs and workstation. Coordinates in mm, origin at lower left."""
from functools import lru_cache
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K


@lru_cache(None)
def _font(px, bold):
    return ImageFont.truetype('DejaVuSans' + ('-Bold' if bold else '') + '.ttf', px)


class Print:
    def __init__(self, w, h, colour, scale=8):
        self.s = scale
        self.im = Image.new('RGB', (round(w*scale), round(h*scale)), colour)
        self.d = ImageDraw.Draw(self.im)
        self.rng = Random(310)

    def p(self, x, y):
        return round(self.s*x), self.im.height-round(self.s*y)

    def line(self, pts, colour, width=.15):
        self.d.line([self.p(*q) for q in pts], colour, max(1, round(width*self.s)))

    def box(self, x, y, w, h, colour, edge=None, r=0):
        self.d.rounded_rectangle([self.p(x, y+h), self.p(x+w, y)], r*self.s, colour, edge, max(1, round(.16*self.s)))

    def dot(self, x, y, r, colour, edge=None):
        self.d.ellipse([self.p(x-r, y+r), self.p(x+r, y-r)], colour, edge, max(1, round(.15*self.s)))

    def text(self, x, y, size, string, colour='#272422', bold=False):
        self.d.text(self.p(x, y), string, colour, font=_font(round(size*self.s), bold), anchor='ls')

    def bars(self, x, y, w, h):
        while w > .6:
            k = self.rng.choice([.12, .24, .48])
            self.box(x, y, k, h, '#242221')
            k += self.rng.choice([.16, .2, .39])
            x, w = x+k, w-k

    def matrix(self, x, y, w):
        s = w/20
        for i in range(20):
            for j in range(20):
                if not i*j or self.rng.random() < .48:
                    self.box(x+i*s, y+j*s, s, s, '#332e29')

    def save(self, name):
        path = K.TEX/f'workstation_{name}.png'
        self.im.save(path)
        return path


def dimm():
    a = Print(134, 32, '#22834f', 16)
    gold = '#e7b14b'
    silk = '#dbdfc9'
    for start, count, length in [(3.8, 76, 65.3), (73, 68, 57.1)]:
        for i in range(count):
            u = start+(i+.5)*length/count
            z = a.rng.choice([4.4, 5.1, 6, 7.2])
            v = u+a.rng.choice([-.7, 0, .7])
            a.line([(u, 3), (u, z), (v, z+1), (v, 9)], '#438051', .14)
            a.dot(v, z+1, .18, '#194d39', '#c4b572')
            a.box(u-.32, .42, .64, 2.64, gold, r=.09)
            a.line([(u-.23, .65), (u-.23, 2.93)], '#ffe798', .06)
    for k in range(8):
        x = 9+k*13.2+(10.6 if k > 3 else 0)
        for j in range(14):
            u = x+j*.62
            b = 21+j*.32
            a.line([(u, 19), (u, b), (u+1, b+1), (u+6, b+1)], '#408155', .12)
            a.dot(u+1, b+1, .145, '#193e2a', '#b0a05b')
        for j in range(4):
            u = x+2.6*j
            a.box(u, 26.9, 1.85, .95, '#d3d7cc')
            a.box(u+.35, 26.83, 1.1, 1.1, '#a68a58' if j%3 else '#242528')
            a.dot(u+.35, 29, .21, '#123e29', '#d3b267')
        a.box(x-.22, 8.78, 9.94, 11.94, None, '#98bd93')
        a.text(x, 7.45, 1.06, f'U{k+1}', silk)
        a.box(x-.1, 8.9, 9.7, 11.7, '#242727')
        a.dot(x+1, 10, .42, '#414442')
        a.text(x+1.25, 16.9, 1.3, 'D9  1728', '#9a9c94')
        a.text(x+1.25, 15, 1.12, '8G   1G08', '#858781')
        a.text(x+1.25, 13, 1.15, f'4JA  0{k}B', '#80817c')
    for u in (4, 130):
        a.dot(u, 27.5, 1.45, gold)
        a.dot(u, 27.5, .93, '#326c45')
    a.text(46, 29.55, 1.45, '94V-0    E178231    PCB  B2    1719    RoHS', silk, True)
    a.text(63, 19, 1.9, 'DDR4', silk, True)
    for j in range(8):
        a.box(63+j, 12, .55, 5.5, '#c9c5ae')
    a.box(62.7, 12.9, 8.2, 3.8, '#262c2b')
    a.text(63.75, 14.3, 1.3, 'SPD', '#888b7e')
    a.line([(69.8, 7.1), (71.1, 5.15), (72.4, 7.1), (69.8, 7.1)], silk, .25)
    a.box(0, 31, 134, .5, '#87ae62')
    return a.save('dimm')


def sticker():
    a = Print(76, 8, '#f4f2e8', 20)
    a.text(1, 5.45, 2.0, '8GB  1Rx8  PC4-2400T-UA2-11', bold=True)
    a.text(1, 3.6, 1.45, 'M378A1K43CB2-CRC       1746     1.2V')
    a.bars(1, .8, 33, 2.1)
    a.bars(37, .8, 13.5, 2.1)
    a.matrix(52, .8, 6.4)
    a.text(60, 4.2, 2.7, 'CE', bold=True)
    a.text(60, 1.2, 1.52, 'Made in Korea')
    a.text(67, 4.3, 1.4, 'RoHS')
    return a.save('serial')


def pcb(card=False):
    # Silk, routing, solder pads, ceramic decouplers and test points under the parts.
    w, h = (153, 96) if card else (264, 244)
    a = Print(w, h, '#123c30' if card else '#071838')
    rng = a.rng
    silk, via = '#d6d5c5', '#bea771'
    for _ in range(50 if card else 165):
        x, y = rng.uniform(3, w-3), rng.uniform(3, h-3)
        dx, dy = rng.choice((-1, 1)), rng.choice((-1, 1))
        for i in range(rng.randint(4, 14)):
            u, v = x+i*.52, y+i*.26
            a.line([(u, v-dy*12), (u, v), (u+dx*8, v+dy*8), (u+dx*21, v+dy*8)],
                   rng.choice(['#215943', '#25604a'] if card else ['#335378', '#1e4163', '#273f5b']), .2)
            a.dot(u, v-dy*12, .24, '#122029', '#887e6f')
    for _ in range(82 if card else 450):
        x, y = rng.uniform(1, w-5), rng.uniform(2, h-4)
        n = rng.randint(2, 9)
        a.box(x-.5, y-.5, 3.8, n*1.52+.6, None, '#949e9d')
        for i in range(n):
            v = y+1.52*i
            a.box(x, v, 2.8, 1, '#bbbcb1')
            a.box(x+.6, v-.05, 1.6, 1.1, rng.choice(['#927456', '#463f3b', '#211f21', '#ccab80']))
            a.dot(x+4, v+.4, .3, '#3c4540', via)
        a.text(x, y-1.7, 1.18, f'{rng.choice("RCU")}{rng.randint(1, 968)}', silk)
    for _ in range(28 if card else 124):
        x, y = rng.uniform(5, w-12), rng.uniform(5, h-12)
        a.box(x-2, y-2, 10, 10, None, '#ccd2be')
        for j in range(9):
            a.box(x+.67*j, y-1.2, .36, 8.4, '#cec5ac')
            a.box(x-1.2, y+.67*j, 8.4, .36, '#cec5ac')
        a.box(x, y, 6, 6, '#23262b')
        a.dot(x+1, y+1, .43, '#757572')
        a.text(x+.4, y+3.2, 1.24, 'A242', '#848583')
    if not card:
        for x, y in [(231, 90), (177, 10), (28, 176), (115, 211), (51, 105), (149, 33), (60, 74)]:
            for i in range(10):
                for j in range(4):
                    u, v = x+i*2.27, y+4.1*j
                    a.box(u, v, 1.6, 3.4, None, '#92978f')
                    a.box(u+.3, v+.35, 1, 2.7, '#d2d3c8')
                    a.box(u+.2, v+1, 1.2, 1.4, '#95734f' if j%2 else '#37352e')
        for i in range(4):
            x = 222-9.5*i
            a.box(x-3.9, 92, 7.8, 151, None, silk)
            a.text(x-4.3, 89, 1.56, f'DIMM{i+1}', silk, True)
            for j in range(72):
                for s in (-1, 1):
                    a.dot(x+s*3.7, 102+1.85*j, .45, '#c1bcb3', '#716a61')
        for x, y in ((6, 8), (6, 238), (254, 238), (254, 8), (164, 89), (115, 87), (18, 107), (204, 31)):
            for r, c in ((6, silk), (5.65, '#203857'), (4.7, '#cfc6ae'), (3.2, '#444642')):
                a.dot(x, y, r, c)
        a.box(45, 85, 57, 7, '#f4f0df')
        a.bars(46, 88, 54, 3)
        a.text(46, 85.6, 1.7, 'SPS  838060-001     REV  0C     AS# 810571', bold=True)
        for x, y, label in ((169, 70, 'PCIe x16'), (169, 30, 'PCIe x4'), (229, 136, 'P1'), (132, 109, 'CPU FAN'),
                            (196, 78, 'Z240  REV 0C'), (48, 188, 'P11'), (215, 12, 'FRONT I/O')):
            a.text(x, y, 2.15, label, silk, True)
    return a.save('card' if card else 'board')


def power():
    a = Print(108, 64, '#f3f2e9', 10)
    a.text(3, 57, 4.4, 'SWITCHING POWER SUPPLY', bold=True)
    a.text(3, 52, 2.6, 'MODEL DPS-400AB-19 A      PART NO. 796346-001')
    a.matrix(94, 49, 11)
    a.bars(68, 56, 23, 4)
    a.text(68, 53, 1.8, 'S/N   5C8BD121F0')
    a.box(3, 34, 79, 15, None, 'black')
    for i, st in enumerate(['AC INPUT      100–240 V ~     6 A       50–60 Hz', 'DC OUTPUT     +12 V MAIN     +12 V CPU     +12 V SB',
                            'MAX CURRENT        18 A                18 A                2.5 A', 'TOTAL CONTINUOUS OUTPUT   400 W']):
        a.text(4, 46-i*3.6, 2.34, st, bold=True)
        a.line([(3, 45-i*3.6), (82, 45-i*3.6)], '#45403c')
    a.box(87, 30, 16, 16, '#272425', r=1)
    a.text(89, 36, 8, '80', '#f5f3e8', True)
    a.text(89, 32, 3, 'PLUS', '#f5f3e8', True)
    a.text(4, 24.5, 7, 'CE    FCC    TÜV    EAC    CCC', bold=True)
    a.text(4, 19, 2.9, 'CAUTION    Hazardous voltage inside. No serviceable parts.', bold=True)
    a.text(4, 15, 2.35, 'Disconnect power before removal. For use in information technology equipment.')
    a.bars(4, 5, 56, 7)
    a.text(4, 2, 2.05, 'CT  5EXCD0H3A5C1A4       REV 02')
    a.text(68, 7, 2.6, 'MADE IN CHINA')
    return a.save('power')


def card_edge():
    a = Print(86, 9, '#19191b', 10)
    a.d.polygon([a.p(*p) for p in [(3, 1), (6.5, 8), (10, 1)]], '#ffe446')
    a.text(5.65, 1.7, 5.2, '!', bold=True)
    a.text(25, 2.9, 3.55, 'QUADRO   K420', '#e2e2db', True)
    return a.save('edge')


def grain(kind):
    # Powder-coated enamel, zinc grain, knurled rubber, and plywood tray.
    y, x = np.mgrid[:512, :512]
    rng = np.random.default_rng(419)
    def field(w, h):
        a = Image.fromarray(rng.normal(size=(h, w)).astype('f'))
        return np.asarray(a.resize((512, 512), Image.Resampling.BICUBIC))
    v = field(512, 512)
    if kind == 'mat':
        dots = np.cos(x*np.pi/8)*np.cos(y*np.pi/8)
        colour = [19, 17, 15]
        g = 4*v + 8*dots + 13*np.maximum(0, np.sin((y-2)*np.pi/8)*np.cos(x*np.pi/8))**4 + 2*field(13, 13)
    elif kind == 'wood':
        colour = [178, 139, 87]
        g = 8*v + 12*field(6, 126) + 8*field(4, 36) + 5*np.sin(.6*y+.004*x+field(3, 5))
    elif kind == 'metal':
        colour = [168, 167, 158]
        g = 4*v + 3*field(10, 390) + 4*field(6, 7)
    else:
        colour = [38, 35, 32]
        g = 4*v + 3*field(5, 5) + 2*field(23, 23)
    a = Print(512, 512, 'black', 1)
    a.im = Image.fromarray(np.clip(np.array(colour)+g[:, :, None], 0, 255).astype('uint8'))
    return a.save(kind)


def fastener():
    a = Print(10, 10, '#c6c5bb', 16)
    a.dot(5, 5, 4.72, '#dddcd0', '#88867a')
    for j in (1, -1):
        a.line([(5+3*j, 8), (5-3*j, 2)], '#8e8b82', 1.45)
        a.line([(5+2.5*j, 7.5), (5-2.5*j, 2.5)], '#363636', 1.05)
    a.dot(5, 5, 1.25, '#212123')
    return a.save('fastener')


def cell():
    a = Print(20, 20, '#b6b6b1', 16)
    a.dot(10, 10, 9.5, '#d4d3c9', '#8f8c86')
    a.text(5, 10.8, 2.45, 'CR2032', '#747370', True)
    a.text(6, 8, 1.7, '3V   Li', '#77776c')
    a.text(8, 4, 4, '+', '#77776c', True)
    return a.save('cell')


def inventory():
    a = Print(62, 19, '#dbd8c7', 10)
    a.text(2, 14, 2.75, 'WORKSTATION    Z240', bold=True)
    a.bars(2, 6.5, 44, 5.8)
    a.text(2, 3.2, 2.37, 'S/N  2UA7294C8X       TOWER', bold=True)
    a.matrix(48, 5, 11)
    return a.save('inventory')
