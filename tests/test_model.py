import unittest

import torch

from lepa.model import GraphConvModel, freeze_backbone


class ModelTest(unittest.TestCase):
    def test_zero_initialized_fusion_is_an_identity_map(self):
        torch.manual_seed(7)
        model = GraphConvModel(8, 64, 64, fusion_mode="m2")
        features = torch.randn(5, 8)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
        projected = model.proj(features)
        preference = torch.randn(5, 2)
        actual = model.fusion(projected, preference, edge_index)
        self.assertTrue(torch.equal(actual, projected))

    def test_only_context_deviation_module_remains_trainable(self):
        model = GraphConvModel(768, 64, 64, fusion_mode="m2")
        count = freeze_backbone(model)
        self.assertEqual(count, 4481)
        self.assertTrue(
            all(
                parameter.requires_grad == name.startswith("fusion.")
                for name, parameter in model.named_parameters()
            )
        )
