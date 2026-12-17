"""annot.env: settings file read by webapp/config.py."""
import os
import tempfile
import unittest

from webapp import config


class EnvFileTest(unittest.TestCase):
    def setUp(self):
        self.keys = ('ANNOT_T_A', 'ANNOT_T_B', 'ANNOT_T_C', 'ANNOT_T_D', 'ANNOT_T_E')
        for k in self.keys:
            os.environ.pop(k, None)
        fd, self.path = tempfile.mkstemp(suffix='.env')
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write('# a comment\n'
                    'ANNOT_T_A=D:\\videos\\x  # where the videos are\n'
                    'ANNOT_T_B = "quoted value"\n'
                    '# ANNOT_T_C=commented out\n'
                    'ANNOT_T_D=from file\n'
                    'ANNOT_T_E=remote:/a#b\n'
                    'not a setting\n')

    def tearDown(self):
        os.remove(self.path)
        for k in self.keys:
            os.environ.pop(k, None)

    def test_values_comments_quotes(self):
        config._load_env_file(self.path)
        self.assertEqual(os.environ['ANNOT_T_A'], 'D:\\videos\\x')
        self.assertEqual(os.environ['ANNOT_T_B'], 'quoted value')
        self.assertNotIn('ANNOT_T_C', os.environ)
        self.assertEqual(os.environ['ANNOT_T_E'], 'remote:/a#b')

    def test_environment_wins(self):
        os.environ['ANNOT_T_D'] = 'from env'
        config._load_env_file(self.path)
        self.assertEqual(os.environ['ANNOT_T_D'], 'from env')

    def test_missing_file(self):
        config._load_env_file(self.path + '.missing')      # no error


if __name__ == '__main__':
    unittest.main()
