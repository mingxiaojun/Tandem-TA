from pathlib import Path
import importlib.util
import unittest

MODULE_PATH = Path(__file__).resolve().parents[1] / 'tools/research_plan.py'
spec = importlib.util.spec_from_file_location('research_plan_tested', MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class RelocationTests(unittest.TestCase):
    def test_path_literals_only(self):
        old = 'from pathlib import Path\nP = Path("H:/old/data")\nscale = 15\n# H:/old is retained in a comment\n'
        new, count = module.relocate(old, {'H:/old': '/external'})
        self.assertEqual(count, 1)
        self.assertIn('/external/data', new)
        self.assertIn('scale = 15', new)
        self.assertIn('# H:/old is retained in a comment', new)

    def test_longest_prefix(self):
        new, count = module.relocate('x = "H:/old/models/best.pt"\n',
                                    {'H:/old': '/data', 'H:/old/models': '/weights'})
        self.assertEqual(count, 1)
        self.assertIn('/weights/best.pt', new)

    def test_no_partial_prefix(self):
        old = 'x = "H:/older/file"\n'
        new, count = module.relocate(old, {'H:/old': '/data'})
        self.assertEqual(count, 0)
        self.assertEqual(old, new)

    def test_windows_separator(self):
        new, count = module.relocate('x = r"H:\\old\\data"\n', {'H:/old': '/external'})
        self.assertEqual(count, 1)
        self.assertIn('/external/data', new)

if __name__ == '__main__':
    unittest.main()
