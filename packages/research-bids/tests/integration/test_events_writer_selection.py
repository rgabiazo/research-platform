from __future__ import annotations

import builtins
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.bids.cli import main
from research_platform.bids.events import writers
from research_platform.bids.events.service import build_events, plan_events


PUBLISH_FIXTURE = PACKAGE_ROOT / "tests" / "data" / "events_publish"
FIXTURES = PACKAGE_ROOT / "tests" / "fixtures"
ROWS = [{"duration": "3.000", "response_time": "1.000000000000000020"}]
COLUMNS = ["duration", "response_time"]


class EventsWriterSelectionTests(unittest.TestCase):
    def _publish_inputs(self, artifact_root: Path) -> dict[str, Path]:
        return {
            "spec_path": PUBLISH_FIXTURE / "publish_memory.yaml",
            "source_path": PUBLISH_FIXTURE / "raw" / "publish_memory.csv",
            "artifact_root": artifact_root,
        }

    def _cli_args(self, command: str, artifact_root: Path, backend: str) -> list[str]:
        inputs = self._publish_inputs(artifact_root)
        args = [
            "events", command,
            "--spec", str(inputs["spec_path"]),
            "--source", str(inputs["source_path"]),
            "--artifact-root", str(artifact_root),
            "--backend", backend,
        ]
        if command == "build":
            args.extend(["--write-sidecars", "--copy-stimuli"])
        return args

    def test_invalid_python_backends_preserve_destination_and_create_no_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            artifact_root = root / "build"
            existing = root / "events.tsv"
            existing.write_bytes(b"existing")
            new_path = root / "new" / "events.tsv"
            for backend in ("unknown", "Pandas", "polars ", "", None, 42, ["polars"]):
                with self.subTest(backend=backend):
                    with self.assertRaisesRegex(ValueError, "Unknown events backend"):
                        plan_events(**self._publish_inputs(artifact_root), backend=backend)
                    with self.assertRaisesRegex(ValueError, "Unknown events backend"):
                        build_events(
                            **self._publish_inputs(artifact_root),
                            backend=backend,
                            copy_stimuli=True,
                            write_sidecars=True,
                        )
                    for path in (existing, new_path):
                        with self.assertRaisesRegex(ValueError, "Unknown events backend"):
                            writers.write_events_tsv(path, ROWS, COLUMNS, backend=backend)
                    self.assertFalse(artifact_root.exists())
                    self.assertFalse(new_path.parent.exists())
                    self.assertEqual(existing.read_bytes(), b"existing")

    def test_cli_rejects_invalid_backends_during_argument_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_root = Path(tmpdir) / "build"
            for command in ("plan", "build"):
                for backend in ("unknown", "Pandas", "polars "):
                    with self.subTest(command=command, backend=backend):
                        error = io.StringIO()
                        with redirect_stderr(error), self.assertRaises(SystemExit) as exc:
                            main(self._cli_args(command, artifact_root, backend))
                        self.assertEqual(exc.exception.code, 2)
                        self.assertIn("invalid choice", error.getvalue())
                        self.assertFalse(artifact_root.exists())

    def test_plan_is_writer_independent_without_pandas(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(sys.modules, {"pandas": None}):
            artifact_root = Path(tmpdir) / "build"
            inputs = self._publish_inputs(artifact_root)
            expected = plan_events(**inputs)
            self.assertEqual(plan_events(**inputs, backend="pandas"), expected)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(self._cli_args("plan", artifact_root, "pandas")), 0)
            self.assertEqual(json.loads(stdout.getvalue()), expected)
            self.assertFalse(artifact_root.exists())

    def test_missing_pandas_prevents_staging_and_preserves_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(sys.modules, {"pandas": None}):
            root = Path(tmpdir)
            artifact_root = root / "build"
            existing = root / "events.tsv"
            existing.write_bytes(b"existing")
            new_path = root / "new" / "events.tsv"
            for path in (existing, new_path):
                with self.assertRaisesRegex(RuntimeError, "pandas backend requires pandas"):
                    writers.write_events_tsv(path, ROWS, COLUMNS, backend="pandas")
            with self.assertRaisesRegex(RuntimeError, "pandas backend requires pandas"):
                build_events(
                    **self._publish_inputs(artifact_root),
                    backend="pandas",
                    copy_stimuli=True,
                    write_sidecars=True,
                )
            with self.assertRaisesRegex(RuntimeError, "pandas backend requires pandas"):
                main(self._cli_args("build", artifact_root, "pandas"))
            self.assertFalse(artifact_root.exists())
            self.assertFalse(new_path.parent.exists())
            self.assertEqual(existing.read_bytes(), b"existing")

            staged_path = artifact_root / "staged" / "sub-001" / "func" / "sub-001_task-memory_run-01_events.tsv"
            staged_path.parent.mkdir(parents=True)
            staged_path.write_bytes(b"existing staged TSV")
            with self.assertRaisesRegex(RuntimeError, "pandas backend requires pandas"):
                main(self._cli_args("build", artifact_root, "pandas"))
            self.assertEqual(staged_path.read_bytes(), b"existing staged TSV")
            self.assertEqual([path for path in artifact_root.rglob("*") if path.is_file()], [staged_path])

    def test_broken_pandas_import_preserves_the_underlying_error(self) -> None:
        original_import = builtins.__import__
        failures = (
            ModuleNotFoundError("No module named 'numpy'", name="numpy"),
            ImportError("pandas binary dependency failed to load"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "build"
            for failure in failures:
                with self.subTest(failure=failure):
                    def broken_import(name, *args, **kwargs):
                        if name == "pandas":
                            raise failure
                        return original_import(name, *args, **kwargs)

                    with patch("builtins.__import__", side_effect=broken_import):
                        with self.assertRaises(type(failure)) as exc:
                            build_events(
                                **self._publish_inputs(root),
                                backend="pandas",
                                copy_stimuli=True,
                                write_sidecars=True,
                            )
                        self.assertIs(exc.exception, failure)
                        with self.assertRaises(type(failure)) as exc:
                            writers.write_events_tsv(root / "events.tsv", ROWS, COLUMNS, backend="pandas")
                        self.assertIs(exc.exception, failure)
                    self.assertFalse(root.exists())

    def test_default_and_explicit_polars_preserve_csv_writer_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(sys.modules, {"polars": None, "pandas": None}):
            root = Path(tmpdir)
            expected = b"duration\tresponse_time\n3.000\t1.000000000000000020\n"
            writers.write_events_tsv(root / "default.tsv", ROWS, COLUMNS)
            writers.write_events_tsv(root / "explicit.tsv", ROWS, COLUMNS, backend="polars")
            self.assertEqual((root / "default.tsv").read_bytes(), expected)
            self.assertEqual((root / "explicit.tsv").read_bytes(), expected)
            for selection, options in (("default", {}), ("explicit", {"backend": "polars"})):
                with self.subTest(options=options):
                    self._assert_build_writer(root / selection, "polars", **options)

    def test_default_writer_formatting_errors_preserve_destination(self) -> None:
        class UnserializableValue:
            def __str__(self) -> str:
                raise ValueError("cannot serialize event value")

        failures = (
            ({"duration": "3.000"}, KeyError),
            ({"duration": "3.000", "response_time": UnserializableValue()}, ValueError),
            ({"duration": "3.000", "response_time": "\ud800"}, UnicodeEncodeError),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            existing = root / "events.tsv"
            for options in ({}, {"backend": "polars"}):
                for malformed_row, exception_type in failures:
                    with self.subTest(options=options, exception_type=exception_type, destination="existing"):
                        existing.write_bytes(b"existing\n")
                        with self.assertRaises(exception_type):
                            writers.write_events_tsv(existing, [*ROWS, malformed_row], COLUMNS, **options)
                        self.assertEqual(existing.read_bytes(), b"existing\n")
                    with self.subTest(options=options, exception_type=exception_type, destination="new"):
                        new_path = root / f"new-{exception_type.__name__}-{len(options)}" / "events.tsv"
                        with self.assertRaises(exception_type):
                            writers.write_events_tsv(new_path, [*ROWS, malformed_row], COLUMNS, **options)
                        self.assertFalse(new_path.parent.exists())

    def test_default_writer_preserves_utf8_quoting_and_newline_bytes(self) -> None:
        columns = ["duration", "response_time", "label", "notes"]
        rows = [
            {"duration": -0.0, "response_time": 1e-5, "label": 'café\t"cue"', "notes": "first\r\nsecond\nthird"},
            {"duration": 2.5, "response_time": 1.0, "label": "plain", "notes": "last"},
        ]
        expected = (
            b"duration\tresponse_time\tlabel\tnotes\n"
            b'-0.0\t1e-05\t"caf\xc3\xa9\t""cue"""\t"first\r\nsecond\nthird"\n'
            b"2.5\t1.0\tplain\tlast\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            existing = root / "default.tsv"
            existing.write_bytes(b"old content")
            new_path = root / "new" / "explicit.tsv"
            writers.write_events_tsv(existing, rows, columns)
            writers.write_events_tsv(new_path, rows, columns, backend="polars")
            self.assertEqual(existing.read_bytes(), expected)
            self.assertEqual(new_path.read_bytes(), expected)

    @unittest.skipUnless(importlib.util.find_spec("pandas") is not None, "pandas backend extra is not installed")
    def test_pandas_preserves_compatibility_writer_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = root / "pandas.tsv"
            writers.write_events_tsv(path, ROWS, COLUMNS, backend="pandas")
            self.assertEqual(path.read_bytes(), b"duration\tresponse_time\n3.0\t1.00000000000000002\n")
            self._assert_build_writer(root / "build", "pandas", backend="pandas")

    def _assert_build_writer(self, root: Path, selected: str, **options) -> None:
        with (
            patch.object(writers, "_write_events_tsv_polars", wraps=writers._write_events_tsv_polars) as polars_writer,
            patch.object(writers, "_write_events_tsv_pandas", wraps=writers._write_events_tsv_pandas) as pandas_writer,
        ):
            manifest_path = build_events(
                spec_path=FIXTURES / "specs" / "events" / "simplecues.v2.yaml",
                source_path=FIXTURES / "nonrecognition" / "raw" / "simple_cues.csv",
                artifact_root=root,
                **options,
            )
        self.assertEqual(polars_writer.call_count, int(selected == "polars"))
        self.assertEqual(pandas_writer.call_count, int(selected == "pandas"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["options"]["backend"], selected)
        output_path = Path(manifest["outputs"][0]["staged_path"])
        expected_path = FIXTURES / "nonrecognition" / "expected" / output_path.name
        self.assertEqual(output_path.read_bytes(), expected_path.read_bytes())


if __name__ == "__main__":
    unittest.main()
