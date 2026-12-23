#!/usr/bin/env python3
"""Builds and runs tests/ScreenTextTest.swift: which text of a window counts
as above the text field (ime/macos/ScreenText.swift). macOS with swiftc only."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "ime", "macos", "ScreenText.swift")


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("swiftc"), "needs swiftc")
class TestScreenText(unittest.TestCase):
    def test_made_up_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            # Only a file named main.swift may hold statements outside functions.
            main, program = os.path.join(folder, "main.swift"), os.path.join(folder, "test")
            shutil.copy(os.path.join(HERE, "ScreenTextTest.swift"), main)
            subprocess.run(["swiftc", "-swift-version", "5", SOURCE, main, "-o", program], check=True)
            done = subprocess.run([program], capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout.strip()), (0, "OK"))


if __name__ == "__main__":
    unittest.main()
