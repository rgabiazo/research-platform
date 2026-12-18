from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from research_platform.core import config
from research_platform.core.runtime_plan import _runtime_plan_bytes, load_runtime_plan


_DUPLICATE_JSON = "Duplicate key at entry 2 of a JSON object. Define each key only once per object."
_NONFINITE = "Configuration number is outside the finite floating-point range."
_UNDERFLOW = "Configuration number is too small to represent without rounding to zero."
_PLAN_ERROR = "Invalid runtime plan. Rebuild the plan before running. "


class ConfigurationValuesTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "document"
        self.enterContext(mock.patch.dict(os.environ, {
            "VALUE": "  selected  ", "EMPTY": "", "SPACE": "  ",
            "NEXT": "${VALUE}", "NUMBER": "42",
        }, clear=True))

    def test_resolve_env_value_stringification_and_single_pass(self):
        for raw, expected in (
            (None, None), ("", None), ("  \t", None), (0, "0"), (False, "False"),
            (Path("example"), "example"), ("${MISSING}", None), ("${MISSING:-}", None),
            ("${MISSING:- fallback }", "fallback"), ("${EMPTY:-fallback}", None),
            ("${SPACE:-fallback}", None), ("${VALUE:-fallback}", "selected"),
            ("start:${VALUE}:${MISSING:-end}", "start:  selected  :end"),
            ("${NEXT}", "${VALUE}"), ("${MISSING:-${VALUE}}", "${VALUE}"),
            ("${MISSING-default} ${9BAD} ${VALUE", "${MISSING-default} ${9BAD} ${VALUE"),
            ("$VALUE $${VALUE}", "$VALUE $  selected"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(config.resolve_env_value(raw), expected)

    def test_model_templates_validate_authored_syntax_before_expanding(self):
        self.assertEqual(config.resolve_model_templates({"items": ["${NEXT}", "${MISSING}", 1]}),
                         {"items": ["${VALUE}", "", 1]})
        for raw in ("${VALUE", "${9BAD}", "${MISSING:-${VALUE}}"):
            with self.subTest(raw=raw), self.assertRaises(config.ConfigurationParseError) as caught:
                config.resolve_model_templates([raw])
            self.assertEqual(str(caught.exception), "Invalid model placeholder. Use ${NAME} or ${NAME:-default}.")
            self.assertIsNone(caught.exception.__cause__)

    def test_yaml_and_json_resolve_nested_values_only_without_trimming_or_reparsing(self):
        original = {"${VALUE}": ["${VALUE}", "${EMPTY:-fallback}", "${NUMBER}", "${NEXT}",
                                 "${MISSING:-  fallback  }", "${9BAD}", None, False, 0]}
        resolved = {"${VALUE}": ["  selected  ", "", "42", "${VALUE}",
                                 "  fallback  ", "${9BAD}", None, False, 0]}
        yaml = ('${VALUE}:\n  - "${VALUE}"\n  - \'${EMPTY:-fallback}\'\n  - ${NUMBER}\n'
                '  - ${NEXT}\n  - "${MISSING:-  fallback  }"\n  - ${9BAD}\n  - null\n  - false\n  - 0\n')
        for document in (yaml, json.dumps(original)):
            self.path.write_text(document, encoding="utf-8")
            for enabled, expected in ((True, resolved), (False, original)):
                with self.subTest(document=document, enabled=enabled):
                    self.assertEqual(config.parse_yaml(document, resolve_env=enabled), expected)
                    self.assertEqual(config.load_yaml(self.path, resolve_env=enabled), expected)

    def test_parse_errors_report_exact_messages_with_no_cause(self):
        cases = (
            ('{"a": 1, "a": 2}', _DUPLICATE_JSON),
            ('{"items": [{"a": 1, "\\u0061": 2}]}', _DUPLICATE_JSON),
            ("a: 1\na: 2", "Duplicate key at YAML line 2. Define each key only once per mapping."),
            ("items:\n  a: 1\n  a: 2", "Duplicate key at YAML line 3. Define each key only once per mapping."),
            *((f'{{"items": [{number}]}}', _NONFINITE) for number in ("NaN", "Infinity", "-Infinity", "1e309")),
            *((f'{{"items": [{number}]}}', _UNDERFLOW) for number in ("1e-400", "-1e-400")),
            ("items:\n  - 1" + "0" * 309 + ".0", _NONFINITE),
            ("items:\n  - 0." + "0" * 399 + "1", _UNDERFLOW),
        )
        for document, expected in cases:
            for enabled in (False, True):
                with self.subTest(document=document, enabled=enabled), self.assertRaises(config.ConfigurationParseError) as caught:
                    config.parse_yaml(document, resolve_env=enabled)
                self.assertIs(type(caught.exception), config.ConfigurationParseError)
                self.assertEqual(str(caught.exception), expected)
                self.assertIsNone(caught.exception.__cause__)

    def test_finite_numbers_zero_and_subnormal_at_any_depth(self):
        for document in (
            '{"items": [2.5, 0.0, -0.0, 5e-324, -5e-324, 0e-999]}',
            "items:\n  - 2.5\n  - 0.0\n  - -0.0\n  - 0." + "0" * 323 + "5\n  - -0." + "0" * 323 + "5\n  - 0.0",
        ):
            for enabled in (False, True):
                with self.subTest(document=document, enabled=enabled):
                    values = config.parse_yaml(document, resolve_env=enabled)["items"]
                    self.assertEqual(values, [2.5, 0.0, -0.0, 5e-324, -5e-324, 0.0])
                    self.assertTrue(all(type(value) is float for value in values))
                    self.assertEqual(math.copysign(1, values[2]), -1)
        self.assertEqual(config.parse_yaml("items:\n  - 1e309\n  - .nan"), {"items": ["1e309", ".nan"]})

    def test_malformed_documents_keep_parser_exception_types(self):
        for raw, kind, message in (
            ('{"x":}', json.JSONDecodeError, "Expecting value: line 1 column 6 (char 5)"),
            ("missing-colon", ValueError, "Expected mapping entry at line 1."),
        ):
            with self.subTest(raw=raw), self.assertRaises(kind) as caught:
                config.parse_yaml(raw)
            self.assertIs(type(caught.exception), kind)
            self.assertEqual(str(caught.exception), message)
            self.assertIsNone(caught.exception.__cause__)

    def test_runtime_plan_loader_wraps_original_parser_exception(self):
        for raw, kind, message in (
            (b'{"nested": {"a": 1, "a": 2}}', config.ConfigurationParseError, _DUPLICATE_JSON),
            (b'{"nested": [NaN]}', config.ConfigurationParseError, _NONFINITE),
            (b'{"nested": [1e309]}', config.ConfigurationParseError, _NONFINITE),
            (b'{"nested": [-1e-400]}', config.ConfigurationParseError, _UNDERFLOW),
            (b'{"x":}', json.JSONDecodeError, "Expecting value: line 1 column 6 (char 5)"),
            (b'\xff', UnicodeDecodeError, "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"),
            (b'{}', ValueError, "Runtime plan needs both steps and units."),
        ):
            self.path.write_bytes(raw)
            with self.subTest(raw=raw), self.assertRaises(ValueError) as caught:
                load_runtime_plan(self.path)
            self.assertIs(type(caught.exception), ValueError)
            self.assertEqual(str(caught.exception), _PLAN_ERROR + message)
            self.assertIs(type(caught.exception.__cause__), kind)
            self.assertEqual(str(caught.exception.__cause__), message)

    def test_canonical_plan_bytes_and_round_trip(self):
        self.assertEqual(_runtime_plan_bytes({"z": ["λ", "${VALUE}", -0.0, 5e-324], "a": False}),
                         b'{\n  "z": [\n    "\\u03bb",\n    "${VALUE}",\n    -0.0,\n    5e-324\n  ],\n  "a": false\n}\n')
        steps = [{"unit_id": "example", "command": ["example", "λ", "${VALUE}"],
                  "env": {"VALUE": " "}, "values": [-0.0, 5e-324]}]
        plan = {
            "tool": "example", "output_root": "/example/output", "command_script": "/example/run.sh",
            "plan_path": "/example/plan.json", "steps": steps,
            "units": [{"unit_id": "example", "step_count": 1, "steps": steps,
                       "marker_path": "/example/output/runtime-plan-markers/example/example.txt"}],
        }
        encoded = _runtime_plan_bytes(plan)
        self.path.write_bytes(encoded)
        self.assertEqual(load_runtime_plan(self.path), plan)
        self.assertEqual(_runtime_plan_bytes(load_runtime_plan(self.path)), encoded)
