import unittest

import numpy as np
import torch

import models.deepaudio_separator as separator_module


class _FakeModel(torch.nn.Module):
    def forward(self, x):
        return x


class _DummySeparator(separator_module.DeepAudioSeparatorBase):
    MODEL_TYPE = "dummy"


class DeepAudioSeparatorTests(unittest.TestCase):
    def setUp(self):
        self.original_get_model_utils = separator_module._get_model_utils

        def fake_demix(config, model, mix, device, model_type, pbar=False):
            arr = np.asarray(mix, dtype=np.float32)
            return {
                "vocals": arr * 0.5,
                "drums": arr * 0.25,
            }

        def fake_get_model_utils():
            def fake_load_start_checkpoint(args, model, checkpoint, type_="inference"):
                return None

            def fake_prefer_target_instrument(config):
                return list(config["training"]["instruments"])

            return fake_demix, fake_load_start_checkpoint, fake_prefer_target_instrument

        separator_module._get_model_utils = fake_get_model_utils

        self.config = {
            "audio": {
                "sample_rate": 44100,
                "num_channels": 2,
            },
            "inference": {
                "batch_size": 1,
                "num_overlap": 1,
            },
            "training": {
                "instruments": ["vocals", "drums"],
                "use_amp": False,
            },
        }

    def tearDown(self):
        separator_module._get_model_utils = self.original_get_model_utils

    def test_forward_accepts_single_mixture(self):
        wrapper = _DummySeparator(model=_FakeModel(), config=self.config)
        mixture = torch.ones(2, 16)

        named = wrapper.forward(mixture)

        self.assertEqual(set(named.keys()), {"vocals", "drums"})
        self.assertEqual(named["vocals"].shape, (2, 16))
        self.assertTrue(torch.allclose(named["vocals"], torch.full((2, 16), 0.5)))

    def test_forward_accepts_batched_mixtures(self):
        wrapper = _DummySeparator(model=_FakeModel(), config=self.config)
        mixture = torch.ones(3, 2, 8)

        named = wrapper.forward(mixture)

        self.assertEqual(named["vocals"].shape, (3, 2, 8))
        self.assertEqual(named["drums"].shape, (3, 2, 8))
        self.assertTrue(torch.allclose(named["drums"], torch.full((3, 2, 8), 0.25)))


if __name__ == "__main__":
    unittest.main()
