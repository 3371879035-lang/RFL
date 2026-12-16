"""Targeted correction of unit1's fixture, not of the inference program.

unit1 retained: five checks passed, one synthetic fixture attempted an in-place
write to an inference tensor outside inference_mode. Run only that test with
the fixture in the correct torch context. No old test or log is overwritten.
"""
import sys
import unittest
import torch
from test_program import Tests

with torch.inference_mode():
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([
        Tests('test_conditional_errors_change_current_allocation')]))
sys.exit(0 if result.wasSuccessful() else 1)
