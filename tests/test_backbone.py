# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

import torch
import torch.nn as nn
from projectaria_eyetracking.inference.model.backbone import (
    build_social_eye,
    SocialEye,
    SplitAndConcat,
)
from projectaria_eyetracking.inference.model.model_archs import MODEL_ARCH
from projectaria_eyetracking.inference.model.model_utils import Bottleneck


def _small_stage_info(pool_stride: int = 1) -> dict:
    return {
        "first": [8, 3, 1, pool_stride],
        "stages": [[8, 1, 1], [16, 1, 2]],
    }


class SplitAndConcatTest(unittest.TestCase):
    def test_forward_with_two_chunks_preserves_block_order(self) -> None:
        # Setup: channel 0 holds 0..3, channel 1 holds 4..7
        module = SplitAndConcat()
        # Assert: defaults select channel-split / batch-concat with 2 chunks
        self.assertEqual((module.split_dim, module.concat_dim, module.chunk), (1, 0, 2))
        x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
        # Execute
        out = module(x)
        # Assert: split along channels becomes stacked along batch
        self.assertEqual(tuple(out.shape), (2, 1, 2, 2))
        torch.testing.assert_close(out[0, 0], torch.tensor([[0.0, 1.0], [2.0, 3.0]]))
        torch.testing.assert_close(out[1, 0], torch.tensor([[4.0, 5.0], [6.0, 7.0]]))

    def test_forward_with_three_chunks(self) -> None:
        # Setup
        module = SplitAndConcat(split_dim=1, concat_dim=0, chunk=3)
        x = torch.arange(6, dtype=torch.float32).reshape(1, 6)
        # Execute
        out = module(x)
        # Assert
        self.assertEqual(tuple(out.shape), (3, 2))
        torch.testing.assert_close(
            out, torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
        )

    def test_forward_with_custom_dims(self) -> None:
        # Setup: split rows, concatenate along columns
        module = SplitAndConcat(split_dim=0, concat_dim=1, chunk=2)
        x = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        # Execute
        out = module(x)
        # Assert
        self.assertEqual(tuple(out.shape), (2, 4))
        torch.testing.assert_close(
            out, torch.tensor([[0.0, 1.0, 4.0, 5.0], [2.0, 3.0, 6.0, 7.0]])
        )

    def test_forward_with_single_chunk_returns_same_values(self) -> None:
        # Setup
        module = SplitAndConcat(split_dim=1, concat_dim=0, chunk=1)
        x = torch.randn(2, 4, 3, 3)
        # Execute
        out = module(x)
        # Assert
        self.assertEqual(tuple(out.shape), tuple(x.shape))
        torch.testing.assert_close(out, x)

    def test_forward_propagates_gradients(self) -> None:
        # Setup
        module = SplitAndConcat(split_dim=1, concat_dim=0, chunk=2)
        x = torch.randn(1, 2, 2, 2, requires_grad=True)
        # Execute
        module(x).sum().backward()
        # Assert: every input element contributed exactly once
        self.assertIsNotNone(x.grad)
        assert x.grad is not None
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_extra_repr_reports_configuration(self) -> None:
        # Setup
        module = SplitAndConcat(split_dim=0, concat_dim=1, chunk=3)
        # Execute
        text = module.extra_repr()
        # Assert: verify essential content without brittle exact matching
        self.assertIn("split_dim=0", text)
        self.assertIn("concat_dim=1", text)
        self.assertIn("chunk=3", text)


class SocialEyeBackboneTest(unittest.TestCase):
    def test_conv1_matches_first_stage_spec(self) -> None:
        # Setup/Execute
        model = SocialEye(stage_info=MODEL_ARCH["resnet-18"])
        # Assert
        self.assertIsInstance(model.conv1, nn.Conv2d)
        self.assertEqual(model.conv1.in_channels, 1)
        self.assertEqual(model.conv1.out_channels, 64)
        self.assertEqual(model.conv1.kernel_size, (7, 7))
        self.assertEqual(model.conv1.stride, (2, 2))
        self.assertIsInstance(model.bn1, nn.BatchNorm2d)
        self.assertEqual(model.bn1.num_features, 64)

    def test_maxpool_enabled_when_first_stride_at_least_two(self) -> None:
        # Setup/Execute
        model = SocialEye(stage_info=MODEL_ARCH["resnet-18"])
        # Assert
        self.assertTrue(model.run_pool)
        self.assertIsInstance(model.maxpool, nn.MaxPool2d)
        self.assertEqual(model.maxpool.stride, 2)

    def test_maxpool_disabled_when_first_stride_is_one(self) -> None:
        # Setup/Execute
        model = SocialEye(stage_info=_small_stage_info(pool_stride=1))
        # Assert: pooling branch is skipped and the layer is absent
        self.assertFalse(model.run_pool)
        self.assertFalse(hasattr(model, "maxpool"))

    def test_out_channels_matches_last_stage_expansion(self) -> None:
        # Setup/Execute
        model = SocialEye(stage_info=MODEL_ARCH["resnet-18"])
        # Assert: last stage planes (128) * Bottleneck.expansion (4)
        self.assertEqual(model.out_channels, 512)

    def test_feature_extractor_has_one_layer_per_stage(self) -> None:
        # Setup/Execute
        model = SocialEye(stage_info=MODEL_ARCH["resnet-18"])
        # Assert
        self.assertIsInstance(model.feature_extractor, nn.Sequential)
        self.assertEqual(len(model.feature_extractor), 4)
        for i in range(4):
            self.assertIn(f"layer{i + 1}", model.feature_extractor._modules)

    def test_invalid_stages_type_raises_assertion(self) -> None:
        # Setup: stages[0] must be a list, not a tuple
        bad_stage_info = {"first": [8, 3, 1, 1], "stages": ((8, 1, 1),)}
        # Execute/Assert
        with self.assertRaises(AssertionError):
            SocialEye(stage_info=bad_stage_info)

    def test_invalid_nonlinearity_raises_key_error(self) -> None:
        # Setup/Execute/Assert
        with self.assertRaises(KeyError):
            SocialEye(stage_info=_small_stage_info(), nonlinearity="not_a_nonlinearity")

    def test_alternate_nonlinearity_is_used(self) -> None:
        # Setup/Execute
        model = SocialEye(stage_info=_small_stage_info(), nonlinearity="softplus")
        # Assert: forward works with the alternate nonlinearity
        self.assertIsInstance(model.relu, nn.Softplus)
        model.eval()
        out = model(torch.randn(1, 2, 16, 16))
        self.assertTrue(torch.isfinite(out).all())

    def test_weights_use_kaiming_fan_out_init(self) -> None:
        # Setup/Execute
        model = SocialEye(stage_info=MODEL_ARCH["resnet-18"])
        # Assert: conv1 has 64 7x7 filters, so kaiming_normal fan_out gives
        # std ~= sqrt(2 / (64 * 49)) ~= 0.025, well below the PyTorch default
        # kaiming-uniform std (~0.08). Deleting the init_weights call changes
        # the scale, so this distinguishes custom init from framework defaults.
        std = model.conv1.weight.std().item()
        self.assertGreater(model.conv1.weight.abs().sum().item(), 0.0)
        self.assertGreater(std, 0.01)
        self.assertLess(std, 0.05)

    def test_forward_output_shape_with_real_arch(self) -> None:
        # Setup: (B=1, C=2) input is split into (B=2, C=1) before conv1
        model = SocialEye(stage_info=MODEL_ARCH["resnet-18"])
        model.eval()
        # Execute
        with torch.no_grad():
            out = model(torch.randn(1, 2, 64, 64))
        # Assert: 64 -> conv(s2) 32 -> pool(s2) 16 -> stages(s1,s2,s2,s2) 2
        self.assertEqual(tuple(out.shape), (2, 512, 2, 2))
        self.assertTrue(torch.isfinite(out).all())

    def test_forward_without_pooling_keeps_higher_resolution(self) -> None:
        # Setup
        pooled = SocialEye(
            stage_info={"first": [8, 3, 1, 2], "stages": [[8, 1, 1], [16, 1, 2]]}
        )
        unpooled = SocialEye(stage_info=_small_stage_info(pool_stride=1))
        pooled.eval()
        unpooled.eval()
        x = torch.randn(1, 2, 16, 16)
        # Execute
        with torch.no_grad():
            pooled_out = pooled(x)
            unpooled_out = unpooled(x)
        # Assert: skipping maxpool doubles each spatial dim (16->8 vs 16->16
        # before the stride-2 stage, i.e. 4 vs 8)
        self.assertEqual(tuple(pooled_out.shape), (2, 64, 4, 4))
        self.assertEqual(tuple(unpooled_out.shape), (2, 64, 8, 8))

    def test_forward_backward_populates_gradients(self) -> None:
        # Setup
        model = SocialEye(stage_info=_small_stage_info())
        model.train()
        # Execute
        model(torch.randn(1, 2, 16, 16)).sum().backward()
        # Assert: the model is trainable end to end
        self.assertIsNotNone(model.conv1.weight.grad)
        assert model.conv1.weight.grad is not None
        self.assertTrue(torch.isfinite(model.conv1.weight.grad).all())

    def test_make_layer_without_downsample_for_matching_dims(self) -> None:
        # Setup: inplanes (8) != planes*expansion (32), so force a match by
        # patching inplanes to planes * expansion with stride 1
        model = SocialEye(stage_info=_small_stage_info())
        model.inplanes = 8 * Bottleneck.expansion
        # Execute
        layer = model._make_layer(Bottleneck, planes=8, blocks=1, stride=1)
        # Assert: no projection needed, single block returned
        self.assertEqual(len(layer), 1)
        self.assertIsNone(layer[0].downsample)

    def test_make_layer_with_stride_builds_downsample_and_downsamples(self) -> None:
        # Setup: reset inplanes to simulate the layer-1 boundary (8 channels)
        model = SocialEye(stage_info=_small_stage_info())
        model.inplanes = 8
        # Execute
        layer = model._make_layer(Bottleneck, planes=16, blocks=2, stride=2)
        # Assert: projection exists and halves spatial dims, 64 = 16 * expansion
        self.assertEqual(len(layer), 2)
        self.assertIsNotNone(layer[0].downsample)
        layer.eval()
        with torch.no_grad():
            out = layer(torch.randn(2, 8, 16, 16))
        self.assertEqual(tuple(out.shape), (2, 64, 8, 8))

    def test_extra_repr_describes_model(self) -> None:
        # Setup
        model = SocialEye(stage_info=_small_stage_info(), nonlinearity="relu")
        # Execute
        text = model.extra_repr()
        # Assert
        self.assertIn("nonlinearity=relu", text)
        self.assertIn("in_channels=1", text)


def _resnet_config(**backbone_kwargs: object) -> dict:
    backbone = {"type": "social_eye", "nonlinearity": "relu"}
    backbone.update(backbone_kwargs)
    return {"MODEL": {"arch": "resnet-18", "BACKBONE": backbone}}


class BuildSocialEyeTest(unittest.TestCase):
    def test_builds_social_eye_from_config(self) -> None:
        # Setup/Execute
        model = build_social_eye(_resnet_config())
        # Assert
        self.assertIsInstance(model, SocialEye)
        self.assertEqual(model.conv1.in_channels, 1)
        self.assertEqual(model.out_channels, 512)

    def test_type_key_is_ignored_and_in_channels_forced_to_one(self) -> None:
        # Setup: "type" selects the builder and must not reach SocialEye;
        # in_channels is always overridden to 1
        # Execute
        model = build_social_eye(_resnet_config(in_channels=3))
        # Assert
        self.assertIsInstance(model, SocialEye)
        self.assertEqual(model.conv1.in_channels, 1)

    def test_backbone_kwargs_are_forwarded_to_social_eye(self) -> None:
        # Setup/Execute: nonlinearity travels through the builder into SocialEye
        model = build_social_eye(_resnet_config(nonlinearity="softplus"))
        # Assert: the built model uses the forwarded nonlinearity end to end
        self.assertIsInstance(model.relu, nn.Softplus)
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(1, 2, 64, 64))
        self.assertEqual(tuple(out.shape), (2, 512, 2, 2))
        self.assertTrue(torch.isfinite(out).all())

    def test_unknown_arch_raises_key_error(self) -> None:
        # Setup
        config = {
            "MODEL": {
                "arch": "no-such-arch",
                "BACKBONE": {"type": "social_eye"},
            }
        }
        # Execute/Assert
        with self.assertRaises(KeyError):
            build_social_eye(config)


if __name__ == "__main__":
    unittest.main()
