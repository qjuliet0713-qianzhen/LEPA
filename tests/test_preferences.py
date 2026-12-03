from types import SimpleNamespace
import unittest

import numpy as np

from lepa.acquisition import build_pairs, select_seed_nodes
from lepa.preferences import PairSet, compute_pref_feature, confidence_weight


class PreferenceTest(unittest.TestCase):
    def test_power_confidence_calibration(self):
        args = SimpleNamespace(
            confidence_mode="power",
            confidence_baseline=0.5,
            confidence_gamma=2.0,
        )
        self.assertEqual(confidence_weight(0.5, args), 0.0)
        self.assertTrue(np.isclose(confidence_weight(0.7, args), 0.16))
        self.assertEqual(confidence_weight(1.0, args), 1.0)

    def test_preference_feature_is_signed_source_aggregation(self):
        direct = PairSet(np.array([[0, 1]]), np.array([1.0]), "direct")
        propagated = PairSet(np.array([[2, 1]]), np.array([0.5]), "propagated")
        anchors = PairSet(np.array([[0, 3]]), np.array([0.25]), "anchor")
        args = SimpleNamespace(
            llm_rank_lambda=0.2,
            prop_rank_lambda=0.1,
            anchor_rank_lambda=0.1,
            retain_absolute_scores=True,
            unary_score_clip=2.0,
        )
        feature = compute_pref_feature(
            direct, propagated, anchors, np.linspace(0, 1, 4), 4, args=args
        )
        self.assertEqual(feature.shape, (4, 2))
        self.assertTrue(
            feature[0, 0] > feature[2, 0] > feature[3, 0] > feature[1, 0]
        )

    def test_graded_endpoint_scores_enter_node_preference_feature(self):
        direct = PairSet(
            np.array([[0, 1]]),
            np.array([1.0]),
            "direct",
            np.array([0.1, 0.9, np.nan, np.nan]),
        )
        empty = PairSet(
            np.empty((0, 2), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
            "empty",
        )
        args = SimpleNamespace(
            llm_rank_lambda=0.2,
            prop_rank_lambda=0.1,
            anchor_rank_lambda=0.1,
            retain_absolute_scores=True,
            unary_score_clip=2.0,
        )
        with_unary = compute_pref_feature(
            direct, empty, empty, np.zeros(4), 4, args=args
        )[:, 0]
        args.retain_absolute_scores = False
        without_unary = compute_pref_feature(
            direct, empty, empty, np.zeros(4), 4, args=args
        )[:, 0]
        self.assertFalse(np.allclose(with_unary, without_unary))
        self.assertLess(with_unary[0], without_unary[0])

    def test_graph_aware_acquisition_has_exact_composition(self):
        rng = np.random.default_rng(3)
        num_nodes = 2708
        prior = np.linspace(1.0, 0.0, num_nodes)
        embedding = rng.normal(size=(num_nodes, 8))
        embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
        args = SimpleNamespace(
            seed_budget=240,
            seed_lambda_struct=0.25,
            seed_lambda_div=0.5,
            seed_strata=(0.0, 0.10, 0.35, 0.70, 1.0),
            seed_fractions=(0.35, 0.30, 0.20, 0.15),
            seed=1,
            query_budget=240,
            global_pair_fraction=0.30,
            boundary_pair_fraction=0.50,
        )
        seeds = select_seed_nodes(args, prior, embedding)
        pairs = build_pairs("Cora", seeds, prior, args, 1)
        counts = {
            kind: sum(pair["pair_type"] == kind for pair in pairs)
            for kind in ("global_contrast", "boundary", "audit_random")
        }
        self.assertEqual(len(seeds), 240)
        self.assertEqual(len(pairs), 240)
        self.assertEqual(
            counts,
            {"global_contrast": 72, "boundary": 120, "audit_random": 48},
        )
