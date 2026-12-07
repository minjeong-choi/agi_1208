import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CLITests(unittest.TestCase):
    def test_help_and_synthetic_demo(self):
        help_run=subprocess.run([sys.executable,'-m','gemma_abstention','--help'],capture_output=True,text=True)
        self.assertEqual(help_run.returncode,0,help_run.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            run=subprocess.run([sys.executable,'-m','gemma_abstention','demo','--output',tmp,'--iterations','20'],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            self.assertTrue((Path(tmp)/'prediction_seal.json').is_file())
            self.assertIn('synthetic',run.stdout)

    def test_five_gpus_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=subprocess.run([sys.executable,'-m','gemma_abstention','smoke','--config','configs/experiment.json',
                                '--gpu','0,1,2,3,4','--output',tmp],capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn('maximum four',run.stderr)


if __name__ == '__main__': unittest.main()
