import unittest
from gpu_config import select_stack


class GPUConfigTest(unittest.TestCase):
    def test_legacy(self):
        for capability in ('7.0', '7.5', '8.0', '8.9', '9.0'):
            self.assertEqual(select_stack(capability)['stack'], 'cu118')

    def test_blackwell(self):
        for capability in ('10.0', '10.3', '12.0'):
            self.assertEqual(select_stack(capability)['stack'], 'cu128')

    def test_force(self):
        self.assertEqual(select_stack('7.5', 'cu128')['stack'], 'cu128')
        with self.assertRaises(ValueError):
            select_stack('12.0', 'cu118')

    def test_unsupported(self):
        for capability in ('6.0', '13.0'):
            with self.assertRaises(ValueError):
                select_stack(capability)


if __name__ == '__main__':
    unittest.main()
