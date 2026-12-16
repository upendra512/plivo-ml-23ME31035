import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stderr

import torch
import train


class TrainerTests(unittest.TestCase):
    def test_batch_includes_last_target_token(self):
        ids = torch.tensor([1, 2, 3, 4])
        x, y = train.get_batch(ids, 3, 1, "cpu")
        self.assertEqual(x.tolist(), [[1, 2, 3]])
        self.assertEqual(y.tolist(), [[2, 3, 4]])
        with patch("torch.randint", return_value=torch.tensor([1])) as draw:
            x, y = train.get_batch(ids, 2, 1, "cpu")
            draw.assert_called_once_with(2, (1,))
            self.assertEqual(y.tolist(), [[3, 4]])
        with self.assertRaisesRegex(ValueError, "at least 5 tokens"):
            train.get_batch(ids, 4, 1, "cpu")

    def test_bad_training_arguments_fail_before_opening_corpus(self):
        for flag, value in [("--steps", "0"), ("--steps", "2001"), ("--batch", "0"),
                            ("--log_every", "0"), ("--lr", "nan"), ("--lr", "-1")]:
            with self.subTest(flag=flag, value=value), patch.object(sys, "argv", ["train.py", "--data", "unused", flag, value]), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                train.main()
            self.assertEqual(raised.exception.code, 2)

    def test_failed_save_preserves_checkpoint_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as work:
            destination = Path(work) / "ckpt.pt"
            train.save_checkpoint({"steps": 2}, destination)
            with patch.object(torch, "save", side_effect=OSError("simulated write failure")), self.assertRaises(OSError):
                train.save_checkpoint({"steps": 3}, destination)
            self.assertEqual(torch.load(destination, weights_only=True), {"steps": 2})
            self.assertEqual(list(destination.parent.iterdir()), [destination])
