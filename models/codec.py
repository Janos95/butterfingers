"""A .bf file is compressed glTF metadata, a newline, then tightly packed arrays.
Keep every geometry bit, including signed zero. Only image pixels can change.
"""
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import struct

import numpy as np
from PIL import Image

TEXTURES = Path(__file__).parent/'textures'


def store(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    draft = path.with_suffix(f'.{os.getpid()}.tmp')
    draft.write_bytes(data)
    draft.replace(path)


def texture_path(key):
    if len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
        raise ValueError('Expected a SHA-256 texture name')
    return TEXTURES/f'{key}.webp'


def texture(raw):
    with Image.open(io.BytesIO(raw)) as src:
        pic = src.convert('RGBA')
    alpha = pic.getextrema()[3] != (255, 255)
    if not alpha:
        pic = pic.convert('RGB')

    def webp(lossless):
        buf = io.BytesIO()
        pic.save(buf, 'WEBP', quality=90, method=4, lossless=lossless, exact=True)
        return buf.getvalue()

    data = webp(True)
    if not alpha:
        small = webp(False)
        if len(small) < len(data):
            with Image.open(io.BytesIO(small)) as decoded:
                error = np.abs(np.asarray(pic, np.int16)-np.asarray(decoded, np.int16)).max(axis=2)
            # Keep high-contrast printing and small coloured markings sharp.
            if error.max() < 65 and np.percentile(error, 99) < 20:
                data = small
    key = hashlib.sha256(data).hexdigest()
    store(TEXTURES/f'{key}.webp', data)
    return key


def layout(a):
    dtype = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']]
    width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
    return np.dtype(dtype), width


def write(glb, path):
    raw = glb.read_bytes()
    size, = struct.unpack_from('<I', raw, 12)
    doc = json.loads(raw[20:20+size])
    blob = memoryview(raw)[28+size:]
    views = doc.pop('bufferViews')
    doc.pop('buffers')

    def view(item):
        v = views[item.pop('bufferView')]
        offset = v.get('byteOffset', 0)
        return blob[offset:offset+v['byteLength']]

    for im in doc.get('images', []):
        im['webp'] = texture(view(im))
        im.pop('mimeType')
    chunks = []
    for a in doc['accessors']:
        dtype, width = layout(a)
        data = view(a)
        if a.get('byteOffset') or len(data) != dtype.itemsize*width*a['count']:
            raise ValueError('Expected tightly packed attributes from Blender')
        x = np.frombuffer(data, f'<u{dtype.itemsize}').reshape(-1, width)
        delta = np.diff(x, axis=0, prepend=np.zeros_like(x[:1]))
        zigzag = (delta << 1) ^ -(delta >> (8*dtype.itemsize-1))
        chunks.append(zigzag.view('u1').T.tobytes())
    header = json.dumps(doc, separators=(',', ':')).encode()
    store(path, lzma.compress(header+b'\n'+b''.join(chunks), preset=4))


def read(path):
    header, blob = lzma.decompress(path.read_bytes()).split(b'\n', 1)
    doc, arrays, at = json.loads(header), [], 0
    for a in doc['accessors']:
        dtype, width = layout(a)
        count = a['count']
        size = dtype.itemsize*width*count
        planes = np.frombuffer(blob, 'u1', size, at).reshape(-1, count)
        z = planes.T.copy().view(f'<u{dtype.itemsize}')
        delta = (z >> 1) ^ -(z & 1)
        np.cumsum(delta, axis=0, out=delta)
        arrays.append(delta.view(dtype))
        at += size
    return doc, arrays


def export(path, dest):
    """Rebuild a self-contained GLB with PNG images for standard viewers."""
    doc, arrays = read(path)
    views, blob = [], bytearray()

    def append(item, data):
        blob.extend(bytes(-len(blob) % 4))
        item['bufferView'] = len(views)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
        blob.extend(data)

    for a, x in zip(doc['accessors'], arrays):
        append(a, x.tobytes())
    for im in doc.get('images', []):
        buf = io.BytesIO()
        with Image.open(texture_path(im.pop('webp'))) as pic:
            pic.save(buf, 'PNG')
        im['mimeType'] = 'image/png'
        append(im, buf.getvalue())
    doc.update(bufferViews=views, buffers=[dict(byteLength=len(blob))])
    header = json.dumps(doc, separators=(',', ':')).encode()
    header += b' ' * (-len(header) % 4)
    blob.extend(bytes(-len(blob) % 4))
    start = struct.pack('<4sIII4s', b'glTF', 2, 28+len(header)+len(blob), len(header), b'JSON')
    dest.write_bytes(start+header+struct.pack('<I4s', len(blob), b'BIN\0')+blob)
