from pathlib import Path
import unittest

import ast

from lepa.cli import _alignment_args, build_parser
from lepa.config import load_config
from lepa.prompts import OUTPUT_SCHEMA, render_system_prompt


class ReleaseIntegrityTest(unittest.TestCase):
    def test_public_cli_does_not_expose_development_variants(self):
        parser = build_parser()
        subparsers = next(
            action for action in parser._actions if action.dest == "command"
        )
        help_text = parser.format_help() + subparsers.choices["align"].format_help()
        for forbidden in (
            "residual_adapter",
            "bradley_terry",
            "fusion_mode",
            "score_teacher",
        ):
            self.assertNotIn(forbidden, help_text)

    def test_alignment_source_does_not_evaluate_labels(self):
        source = (Path(__file__).parents[1] / "lepa" / "alignment.py").read_text()
        self.assertNotIn("roc_auc_score", source)
        self.assertNotIn("average_precision_score", source)
        self.assertIn("include_labels=False", source)

    def test_cli_resolves_every_alignment_argument(self):
        root = Path(__file__).parents[1]
        referenced = set()
        for module in (
            "alignment.py",
            "acquisition.py",
            "llm_client.py",
            "preferences.py",
        ):
            tree = ast.parse((root / "lepa" / module).read_text())
            referenced.update(
                node.attr
                for node in ast.walk(tree)
                if isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "args"
            )
        cli_args = build_parser().parse_args(["align", "--dataset", "Cora"])
        resolved = vars(_alignment_args(cli_args, load_config("Cora")))
        self.assertEqual(referenced - resolved.keys(), set())

    def test_prompt_requests_structured_evidence_and_direction(self):
        prompt = render_system_prompt("Cora")
        self.assertIn("text-attributed graph anomaly detection", prompt)
        self.assertIn('"winner"', OUTPUT_SCHEMA)
        self.assertIn('"confidence"', OUTPUT_SCHEMA)
        self.assertIn('"node_a_anomaly_score"', OUTPUT_SCHEMA)
