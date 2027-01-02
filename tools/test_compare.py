"""Run with python -m unittest tools.test_compare. No simulator or downloads."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from imageio_ffmpeg import get_ffmpeg_exe
from tools.compare import compare, frame


class Compare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.clip = Path(folder.name)/'uneven frames.mp4'
        # Keep the frames at 0, .1, .3, .6 and .9 s. Start the file clock at 2 s.
        subprocess.run([get_ffmpeg_exe(), '-loglevel', 'error', '-f', 'lavfi',
                        '-i', 'testsrc2=size=64x32:rate=10:duration=1',
                        '-vf', "select='eq(n,0)+eq(n,1)+eq(n,3)+eq(n,6)+eq(n,9)',setpts=PTS+2/TB",
                        '-fps_mode', 'vfr', '-c:v', 'libx264', str(cls.clip)], check=True)

    def test_labels_use_frame_times_relative_to_start(self):
        image, stamp = frame(self.clip, .12)
        self.assertAlmostEqual(stamp, .3)
        self.assertEqual(image.width, 2*image.height)
        marks = [0, .06, .16, .6]
        self.assertEqual(compare(self.clip, self.clip, marks, [0, .3, .5, .8]).mode, 'RGB')

    def test_no_fallback_to_last_or_duplicate_frame(self):
        with self.assertRaises(ValueError):
            frame(self.clip, 5)
        for times in ([0, .2, .21, .7], [0, .5, .3, .7], [0, .1, .3, float('nan')], [-1, 0, .3, .6]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                compare(self.clip, self.clip, times, [0, .1, .3, .6])
