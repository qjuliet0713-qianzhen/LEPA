import unittest

from lepa.config import load_config, query_budget


class ConfigTest(unittest.TestCase):
    def test_paper_query_budgets(self):
        for nodes, expected in (
            (2708, 240),
            (19717, 351),
            (41551, 510),
            (169343, 1000),
        ):
            with self.subTest(nodes=nodes):
                self.assertEqual(query_budget(nodes), expected)

    def test_release_configuration_is_locked(self):
        for dataset in ("Cora", "Pubmed", "History", "Arxiv"):
            with self.subTest(dataset=dataset):
                config = load_config(dataset)
                self.assertEqual(
                    config["alignment"]["fusion"], "context_deviation"
                )
                self.assertIs(config["alignment"]["freeze_backbone"], True)
                self.assertEqual(config["alignment"]["rounds"], 1)
                self.assertEqual(config["readout"]["mode"], "rank_agreement")
