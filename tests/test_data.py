import tempfile
import unittest
from pathlib import Path

from src.data import build_split

class SplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder, n in (("train/good", 20), ("test/good", 10), ("test/crack", 10)):
            (self.root / folder).mkdir(parents=True)
            for i in range(n):
                (self.root / folder / f"{i:03}.png").write_bytes(f"{folder}{i}".encode())

    def test_reproductible_et_sans_fuite(self):
        rows = build_split(self.root)
        self.assertEqual(rows, build_split(self.root))
        self.assertEqual(len(rows), len({r["path"] for r in rows}))
        defects = [r["split"] for r in rows if r["label"] == 1]
        self.assertEqual([defects.count(s) for s in ("train", "val", "test")], [3, 2, 5])

    def test_doublon_ecarte(self):
        (self.root / "test/good/copie.png").write_bytes(b"train/good0")
        self.assertEqual(len(build_split(self.root)), 40)


if __name__ == "__main__":
    unittest.main()
