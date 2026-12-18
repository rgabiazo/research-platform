from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from threading import Barrier
from typing import Any, TextIO

import pytest

from research_platform.analysis import _tabular
from research_platform.analysis._identity import model_sha256
from research_platform.analysis.cli import main
from research_platform.analysis.prep import fit_standardization_plan
from research_platform.analysis.splits import create_split_manifest, write_split_manifest


BAD_DIGEST = "0" * 64
SPLIT_CREATE = ["split", "create", "--objective", "independent_rows", "--unit-column", "id"]


@pytest.mark.parametrize("extra,flag", [
    (["--unit-column=school"], "--unit-column"),
    (["--unit-column=id"], "--unit-column"),
    (["--objective=independent_rows"], "--objective"),
    (["--target-column=target"], "--target-column"),
    (["--seed=0", "--seed", "23"], "--seed"),
    (["--strategy=random", "--strategy=random"], "--strategy"),
    (["--test-fraction=0.5", "--test-fraction=0.5"], "--test-fraction"),
    (["--stratify-bin-count=2"], "--stratify-bin-count"),
    (["--strategy=random", "--stratify-bin-count=5"], "--stratify-bin-count"),
    (["--strategy=stratified_binned", "--stratify-bin-count=2", "--stratify-bin-count=2"], "--stratify-bin-count"),
])
def test_split_cli_rejects_ambiguous_or_unused_options(
    tmp_path: Path, extra: list[str], flag: str, capsys: pytest.CaptureFixture[str],
) -> None:
    table = tmp_path / "data.tsv"
    table.write_text("id\tschool\ttarget\na\tA\t0\nb\tA\t1\nc\tB\t0\nd\tB\t1\n")
    output = tmp_path / "split.json"
    design = SPLIT_CREATE
    if flag == "--unit-column":
        design = ["split", "create", "--objective", "new_groups", "--unit-column", "school"]
    args = [*design, "--table", str(table), "--target-column", "target", *extra, "--output", str(output)]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert flag in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "text",
    [
        "a,a\n1,2\n", "a, \n1,2\n", "a,b\n1\n", "a,b\n1,2,3\n", "a,b\n\n",
        'a,b\n"unfinished,2\n', 'a,b\n"invalid"junk,2\n', "a,b\n ,\n",
    ],
)
def test_table_reader_rejects_ambiguous_input(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        _tabular.read_rows(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize(
    "text",
    [
        "[]", "null", '{"v":1,"v":1}', '{"nested":[{"v":1,"v":2}]}',
        '{"v":NaN}', '{"v":Infinity}', '{"v":-1e999}', '{"v":1e-999}',
    ],
)
def test_document_reader_requires_unique_keys_and_representable_numbers(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        _tabular.read_json(path)
    assert str(path) in str(error.value)


def test_stale_raw_table_is_rejected_by_model_train_and_evaluate(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path)
    inputs["table"].write_text("x\ttarget\tid\n-1\t0\t0\n-2\t0\t1\n1\t1\t2\n2\t1\t3\n", encoding="utf-8")
    for action in ("train", "evaluate"):
        output = tmp_path / f"{action}.json"
        extra = ["--model", str(inputs["model"])] if action == "evaluate" else ["--feature-columns", "x"]
        assert main([
            "model", action, "--table", str(inputs["table"]), "--target-column", "target",
            "--split", str(inputs["split"]), *extra, "--output", str(output),
        ]) == 1
        assert not output.exists()


def test_logical_digest_uses_ordered_text_across_table_encodings(tmp_path: Path) -> None:
    rows = [
        {"id": f"00000{2**70 + i}", "note": 'é\t"line"\r\n二' if i else "", "target": value}
        for i, value in enumerate("0011")
    ]
    records = [list(rows[0]), *(list(row.values()) for row in rows)]
    lines = "".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records)
    expected = hashlib.sha256(b"research-platform:tabular-table:v1\n" + lines.encode()).hexdigest()
    digests = set()
    for suffix in ("csv", "tsv", "txt"):
        path = tmp_path / f"source.{suffix}"
        _tabular.write_rows(path, fieldnames=list(rows[0]), rows=rows)
        names, parsed = _tabular.read_rows(path, expected_sha256=_sha256(path))
        assert names == list(rows[0]) and parsed == rows
        split = create_split_manifest(
            objective="independent_rows", unit_column="id",
            rows=parsed, target_column="target", table_path=path, test_fraction=0.5, seed=23,
        )
        assert split["table_sha256"] == expected
        digests.add(split["split_sha256"])
    assert len(digests) == 1


def test_standalone_apply_accepts_new_rows_without_labels_or_split_digest(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path)
    inputs["table"].write_text("x\n8\n", encoding="utf-8")
    output = tmp_path / "new.tsv"
    args = ["prep", "apply", "--table", str(inputs["table"]), "--plan", str(inputs["plan"]), "--output", str(output)]
    assert main([*args, "--expected-split-sha256", _sha256(inputs["split"])]) == 1
    assert not output.exists()
    assert main(args) == 0
    assert _tabular.read_rows(output)[0] == ["x"]


def _prepare_table(tmp_path: Path, inputs: dict[str, Path]) -> Path:
    features = tmp_path / "prepared.tsv"
    assert main([
        "prep", "apply", "--table", str(inputs["table"]), "--plan", str(inputs["plan"]),
        "--split", str(inputs["split"]), "--output", str(features),
    ]) == 0
    return features


def test_model_training_checks_each_generated_label(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path)
    features = _prepare_table(tmp_path, inputs)
    output = tmp_path / "trained.json"
    args = [
        "model", "train", "--table", str(features), "--split", str(inputs["split"]),
        "--plan", str(inputs["plan"]), "--expected-plan-sha256", _sha256(inputs["plan"]),
        "--target-column", "target", "--feature-columns", "x", "--iterations", "2",
    ]
    assert main([*args, "--output", str(output)]) == 0
    features.write_bytes(features.read_bytes().replace(b"test", b"train", 1))
    rejected = tmp_path / "rejected.json"
    assert main([*args, "--output", str(rejected)]) == 1
    assert not rejected.exists()


@pytest.mark.parametrize("command", ["model", "regression"])
@pytest.mark.parametrize("action", ["train", "evaluate"])
def test_matching_labels_do_not_authorize_altered_raw_table(tmp_path: Path, command: str, action: str) -> None:
    inputs = _write_inputs(tmp_path, regression=command == "regression" and action == "evaluate")
    features = _prepare_table(tmp_path, inputs)
    names, rows = _tabular.read_rows(features)
    rows[0]["x"] = "999"
    altered = tmp_path / "altered.tsv"
    _tabular.write_rows(altered, fieldnames=names, rows=rows)
    output = tmp_path / "result.json"
    extra = ["--model", str(inputs["model"])] if action == "evaluate" else ["--feature-columns", "x"]
    assert main([
        command, action, "--table", str(altered), "--split", str(inputs["split"]),
        "--target-column", "target", *extra, "--output", str(output),
    ]) == 1
    assert not output.exists()


@pytest.mark.parametrize("command", ["model", "regression"])
@pytest.mark.parametrize("issue", ["missing", "extra_digest", "wrong_digest", "kind", "columns", "target", "split"])
def test_prepared_training_requires_matching_plan(tmp_path: Path, command: str, issue: str) -> None:
    inputs = _write_inputs(tmp_path)
    features = _prepare_table(tmp_path, inputs)
    output = tmp_path / "result.json"
    extra = [] if issue in {"missing", "extra_digest"} else ["--plan", str(inputs["plan"])]
    if issue in {"extra_digest", "wrong_digest"}:
        extra.extend(["--expected-plan-sha256", BAD_DIGEST])
    change = {
        "kind": {"kind": "wrong"}, "columns": {"feature_columns": ["other"]},
        "target": {"target_column": "other"}, "split": {"split_sha256": BAD_DIGEST},
    }.get(issue)
    if change:
        plan = {**_tabular.read_json(inputs["plan"]), **change}
        inputs["plan"].write_text(json.dumps(plan), encoding="utf-8")
    assert main([
        command, "train", "--table", str(features), "--split", str(inputs["split"]),
        "--target-column", "target", "--feature-columns", "x", *extra, "--output", str(output),
    ]) == 1
    assert not output.exists()


@pytest.mark.parametrize("command", ["model", "regression"])
def test_evaluation_requires_exact_prepared_input_and_training_split(tmp_path: Path, command: str) -> None:
    inputs = _write_inputs(tmp_path)
    features = _prepare_table(tmp_path, inputs)
    model = tmp_path / "trained.json"
    split = inputs["split"]
    assert main([
        command, "train", "--table", str(features), "--plan", str(inputs["plan"]),
        "--split", str(split), "--target-column", "target", "--output", str(model),
    ]) == 0
    trained = _tabular.read_json(model)
    assert trained["plan_sha256"] == _tabular.read_json(inputs["plan"])["plan_sha256"]
    assert trained["split_sha256"] == _tabular.read_json(split)["split_sha256"]
    assert trained["input_table_sha256"] != _tabular.read_json(split)["table_sha256"]

    def evaluate(table: Path, output: Path) -> int:
        return main([
            command, "evaluate", "--table", str(table), "--split", str(split),
            "--target-column", "target", "--model", str(model), "--output", str(output),
        ])

    assert evaluate(features, tmp_path / "ok.json") == 0
    report = _tabular.read_json(tmp_path / "ok.json")
    for field in ("model_sha256", "plan_sha256", "input_table_sha256", "split_sha256"):
        assert report[field] == trained[field]
    rejected = tmp_path / "failed.json"
    assert evaluate(inputs["table"], rejected) == 1
    original = features.read_bytes()
    features.write_bytes(original.replace(b"\n", b"\n8", 1))
    assert evaluate(features, rejected) == 1
    features.write_bytes(original)
    _, rows = _tabular.read_rows(inputs["table"])
    other = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path="table.tsv", seed=7, test_fraction=0.5,
    )
    assert other["train_rows"] == _tabular.read_json(split)["train_rows"]
    split.write_text(json.dumps(other), encoding="utf-8")
    assert evaluate(features, rejected) == 1
    assert not rejected.exists()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_inputs(tmp_path: Path, *, regression: bool = False) -> dict[str, Path]:
    table = tmp_path / "features.tsv"
    table.write_text("x\ttarget\tid\n-2\t0\t0\n-1\t0\t1\n1\t1\t2\n2\t1\t3\n", encoding="utf-8")
    split = tmp_path / "split.json"
    _, rows = _tabular.read_rows(table)
    manifest = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path="inputs/features.tsv", test_fraction=0.5, seed=23,
    )
    write_split_manifest(split, manifest)
    plan = tmp_path / "prep.json"
    fitted = fit_standardization_plan(
        rows=rows, feature_columns=["x"], target_column="target", split_manifest=manifest, table_path="inputs/features.tsv",
    )
    _tabular.write_json(plan, fitted)
    model = tmp_path / "model.json"
    with redirect_stdout(io.StringIO()):
        assert main([
            "regression" if regression else "model", "train", "--table", str(table), "--split", str(split),
            "--target-column", "target", "--feature-columns", "x", "--output", str(model),
            *([] if regression else ["--iterations", "2"]),
        ]) == 0
    return {"table": table, "split": split, "plan": plan, "model": model}


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
@pytest.mark.parametrize("command", ["split", "prep", "stats"])
def test_cli_preserves_input_when_output_aliases_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, alias: str
) -> None:
    inputs = _write_inputs(tmp_path)
    table = inputs["table"]
    original = table.read_bytes()
    arguments = {
        "split": [*SPLIT_CREATE, "--target-column", "target"],
        "prep": ["prep", "apply", "--plan", str(inputs["plan"])],
        "stats": ["stats", "summary_table", "--column", "x"],
    }[command]
    output = table if alias == "same" else tmp_path / "result.tsv"
    if alias == "symlink":
        output.symlink_to(table)
    elif alias == "hardlink":
        output.hardlink_to(table)
    before = output.lstat()

    result = main([*arguments, "--table", str(table), "--output", str(output)])

    assert table.read_bytes() == original
    assert output.lstat().st_ino == before.st_ino
    assert result == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert str(output) in captured.err and "new path" in captured.err


@pytest.mark.parametrize("kind", ["file", "directory", "dangling", "fifo"])
def test_split_writer_requires_unused_name(tmp_path: Path, kind: str) -> None:
    source = tmp_path / "inputs"
    source.mkdir()
    split = _tabular.read_json(_write_inputs(source)["split"])
    output = tmp_path / "split.json"
    if kind == "directory":
        output.mkdir()
    elif kind == "dangling":
        output.symlink_to(tmp_path / "missing")
    elif kind == "fifo":
        os.mkfifo(output)
    else:
        output.write_bytes(b"keep")
    before = output.lstat()
    # A reader keeps a regressed writer from blocking indefinitely on the pipe.
    reader = os.open(output, os.O_RDONLY | os.O_NONBLOCK) if kind == "fifo" else None
    try:
        with pytest.raises(FileExistsError, match="new path"):
            write_split_manifest(output, split)
    finally:
        if reader is not None:
            os.close(reader)
    assert output.lstat().st_ino == before.st_ino
    assert set(tmp_path.iterdir()) == {source, output}
    if kind == "file":
        assert output.read_bytes() == b"keep"


@pytest.mark.parametrize(
    "command", ["prep fit", "prep apply", "model train", "model evaluate", "regression train", "regression evaluate"]
)
@pytest.mark.parametrize(
    "change",
    [
        {"train_rows": [-1, 3]}, {"test_rows": [1, 4]}, {"train_rows": [False, 3]},
        {"test_rows": [1.5, 2]}, {"train_rows": ["0", 3]}, {"test_rows": [1, 1]},
        {"train_rows": [1, 3]}, {"train_rows": [0]}, {"test_rows": []},
        {"row_count": 5, "test_rows": [1, 2, 4]}, {"row_count": 3, "train_rows": [0]},
        {"target_column": "x"}, {"row_count": "4"}, {"split_strategy": "other"}, {"seed": False},
        {"train_rows": [0, 1], "test_rows": [2, 3]},
        {"train_rows": [0, 1], "test_rows": [2, 3], "split_strategy": "stratified_binned", "stratify_bin_count": 2},
    ],
)
def test_cli_rejects_bad_splits_before_preprocessing_or_modeling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, change: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_inputs(tmp_path, regression=command == "regression evaluate")
    split = {**_tabular.read_json(inputs["split"]), **change}
    inputs["split"].write_text(json.dumps(split), encoding="utf-8")
    output = tmp_path / "out" / "result.tsv"
    arguments = ["--table", str(inputs["table"]), "--split", str(inputs["split"]), "--output", str(output)]
    if command == "prep apply":
        arguments += ["--plan", str(inputs["plan"])]
    else:
        arguments += ["--target-column", "target"]
        if command.endswith("evaluate"):
            arguments += ["--model", str(inputs["model"])]
        else:
            arguments += ["--feature-columns", "x"]

    def unexpected_processing(*args: Any, **kwargs: Any) -> None:
        pytest.fail("invalid split reached feature inference or model code")

    for function in (
        "fit_regression_model", "evaluate_regression_model", "fit_logistic_regression",
        "evaluate_logistic_regression", "_numeric_rows",
    ):
        monkeypatch.setattr(f"research_platform.analysis.prediction.{function}", unexpected_processing)

    assert main([*command.split(), *arguments]) == 1
    captured = capsys.readouterr()
    assert not captured.out and "split" in captured.err.lower()
    assert not output.parent.exists()


def test_cli_rejects_singleton_bins_without_writing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    table = tmp_path / "input.csv"
    table.write_text("id,target\na,1\nb,2\nc,3\nd,4\ne,5\n", encoding="utf-8")
    output = tmp_path / "out" / "split.json"
    result = main([
        *SPLIT_CREATE, "--table", str(table), "--target-column", "target",
        "--strategy", "stratified_binned", "--output", str(output),
    ])
    assert result == 1
    assert "bin" in capsys.readouterr().err
    assert not output.parent.exists()


@pytest.mark.parametrize("command", ["model", "regression"])
def test_evaluation_requires_matching_model_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    inputs = _write_inputs(tmp_path, regression=command == "regression")
    model = {**_tabular.read_json(inputs["model"]), "target_column": "alternate"}
    inputs["model"].write_text(json.dumps(model), encoding="utf-8")
    output = tmp_path / "result.json"
    result = main([
        command, "evaluate", "--table", str(inputs["table"]), "--target-column", "target",
        "--model", str(inputs["model"]), "--split", str(inputs["split"]), "--output", str(output),
    ])
    assert result == 1
    assert "target" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("value", ["", "private-cell"])
def test_cli_rejects_invalid_target_without_echoing_cell(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    inputs = _write_inputs(tmp_path)
    inputs["table"].write_text(f"x\ttarget\tid\n-2\t0\t0\n-1\t{value}\t1\n1\t1\t2\n2\t1\t3\n", encoding="utf-8")
    if value:
        _, rows = _tabular.read_rows(inputs["table"])
        split = create_split_manifest(
            objective="independent_rows", unit_column="id",
            rows=rows, target_column="target", table_path=inputs["table"], test_fraction=0.5, seed=2,
            split_strategy="random",
        )
        inputs["split"].write_text(json.dumps(split), encoding="utf-8")
        # Rebind the original model to exercise evaluation independently of training validation.
        model = _tabular.read_json(inputs["model"])
        model.update(split_sha256=split["split_sha256"], input_table_sha256=split["table_sha256"])
        model["model_sha256"] = model_sha256(model)
        inputs["model"].write_text(json.dumps(model), encoding="utf-8")
    output = tmp_path / "result.json"
    result = main([
        "model", "evaluate", "--table", str(inputs["table"]), "--target-column", "target",
        "--model", str(inputs["model"]), "--split", str(inputs["split"]), "--output", str(output),
    ])
    assert result == 1
    error = capsys.readouterr().err
    assert "row 2" in error and "private-cell" not in error
    assert not output.exists()


def test_contending_writers_publish_one_complete_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "result.json"
    link = os.link
    ready = Barrier(2, timeout=5)

    def compete(source: Path, destination: Path) -> None:
        assert Path(source).parent == output.parent
        ready.wait()
        link(source, destination)

    def publish(value: int) -> int | None:
        try:
            _tabular.write_json(output, {"value": value})
        except FileExistsError:
            return None
        return value

    monkeypatch.setattr(os, "link", compete)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, [1, 2]))
    assert results.count(None) == 1
    results.remove(None)
    assert _tabular.read_json(output) == {"value": results[0]}
    assert list(tmp_path.iterdir()) == [output]
    assert output.stat().st_nlink == 1
    assert output.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_json_leaves_no_output(tmp_path: Path, value: float) -> None:
    with pytest.raises(ValueError):
        _tabular.write_json(tmp_path / "result.json", {"values": [1, value]})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["bad.dat", "result.tsv"])
def test_invalid_suffix_or_encoding_leaves_no_partial_table(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        _tabular.write_rows(tmp_path / name, fieldnames=["x"], rows=[{"x": "first"}, {"x": "\ud800"}])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("suffix,delimiter", [(".csv", ","), (".TSV", "\t"), (".txt", "\t")])
def test_table_format_uses_requested_name(tmp_path: Path, suffix: str, delimiter: str) -> None:
    output = tmp_path / "new" / f"table{suffix}"
    assert _tabular.write_rows(output, fieldnames=["a", "b"], rows=[{"a": 1, "b": 2}]) == output
    assert output.read_bytes() == f"a{delimiter}b\r\n1{delimiter}2\r\n".encode()
    assert list(output.parent.iterdir()) == [output]


def test_cli_reports_unsupported_links_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    table = _write_inputs(tmp_path)["table"]
    output = tmp_path / "out" / "report.json"

    def unsupported(*args: object) -> None:
        raise OSError("operation unsupported")

    monkeypatch.setattr(os, "link", unsupported)
    result = main(["stats", "summary_table", "--table", str(table), "--column", "x", "--output", str(output)])
    assert result == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert str(output) in captured.err and "hard links" in captured.err
    assert not list(output.parent.iterdir())


def test_close_error_prevents_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "result.json"
    temporary_file = tempfile.NamedTemporaryFile

    @contextmanager
    def fail_on_close(**kwargs: Any) -> Iterator[TextIO]:
        with temporary_file(**kwargs) as handle:
            yield handle
        raise OSError("close failed")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", fail_on_close)
    with pytest.raises(OSError, match="close failed") as error:
        _tabular.write_json(output, {"result": 3})
    assert str(output) in str(error.value)
    assert not list(tmp_path.iterdir())


def test_cleanup_failure_identifies_published_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "result.json"

    def denied(path: Path, **kwargs: object) -> None:
        raise PermissionError("cleanup denied")

    monkeypatch.setattr(Path, "unlink", denied)
    with pytest.raises(OSError, match="Published") as error:
        _tabular.write_json(output, {"result": 3})
    assert str(output) in str(error.value)
    assert _tabular.read_json(output) == {"result": 3}


def test_verified_table_is_parsed_from_the_exact_hashed_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = tmp_path / "table.tsv"
    table.write_text("value\noriginal\n", encoding="utf-8")
    expected_sha256 = _sha256(table)
    original_parser = _tabular._rows_from_bytes

    def mutate_after_read(payload: bytes, *, path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
        table.write_text("value\nchanged\n", encoding="utf-8")
        return original_parser(payload, path=path)

    monkeypatch.setattr(_tabular, "_rows_from_bytes", mutate_after_read)

    fieldnames, rows = _tabular.read_rows(table, expected_sha256=expected_sha256)

    assert fieldnames == ["value"]
    assert rows == [{"value": "original"}]
    assert table.read_text(encoding="utf-8") == "value\nchanged\n"


def test_verified_json_is_parsed_from_the_exact_hashed_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = tmp_path / "document.json"
    document.write_text('{"value": "original"}\n', encoding="utf-8")
    expected_sha256 = _sha256(document)
    original_reader = _tabular.read_input_bytes

    def mutate_after_read(path: str | Path, *, expected_sha256: str | None = None) -> bytes:
        payload = original_reader(path, expected_sha256=expected_sha256)
        document.write_text('{"value": "changed"}\n', encoding="utf-8")
        return payload

    monkeypatch.setattr(_tabular, "read_input_bytes", mutate_after_read)

    payload = _tabular.read_json(document, expected_sha256=expected_sha256)

    assert payload == {"value": "original"}
    assert json.loads(document.read_text(encoding="utf-8")) == {"value": "changed"}


def test_digest_verified_reads_reject_symlinks_without_changing_legacy_default(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.tsv"
    target.write_text("value\n1\n", encoding="utf-8")
    link = tmp_path / "link.tsv"
    link.symlink_to(target)

    assert _tabular.read_input_bytes(link) == target.read_bytes()
    with pytest.raises(ValueError, match="regular nonsymlink"):
        _tabular.read_input_bytes(link, expected_sha256=_sha256(target))


def test_digest_verified_read_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "input.tsv"
    os.mkfifo(fifo)

    with pytest.raises(ValueError, match="not a regular file"):
        _tabular.read_input_bytes(fifo, expected_sha256="0" * 64)


@pytest.mark.parametrize("expected_sha256", ["", "not-a-digest", "f" * 63, "g" * 64])
def test_verified_input_rejects_malformed_digest(tmp_path: Path, expected_sha256: str) -> None:
    table = tmp_path / "table.tsv"
    table.write_text("value\n1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="exactly 64 hexadecimal"):
        _tabular.read_rows(table, expected_sha256=expected_sha256)


@pytest.mark.parametrize(
    "arguments",
    [
        [*SPLIT_CREATE, "--target-column", "target"],
        ["prep", "fit", "--split", "{split}", "--target-column", "target", "--feature-columns", "x"],
        ["prep", "apply", "--plan", "{plan}", "--split", "{split}"],
        ["model", "train", "--split", "{split}", "--target-column", "target", "--feature-columns", "x"],
        ["model", "evaluate", "--split", "{split}", "--target-column", "target", "--model", "{model}"],
        [
            "regression",
            "train",
            "--split",
            "{split}",
            "--target-column",
            "target",
            "--feature-columns",
            "x",
        ],
        ["regression", "evaluate", "--split", "{split}", "--target-column", "target", "--model", "{model}"],
        ["stats", "correlation", "--x", "x", "--y", "target"],
        ["stats", "summary_table", "--column", "x"],
        ["stats", "linear_model", "--outcome", "target", "--predictor", "x"],
        ["stats", "anova", "--outcome", "x", "--group", "target"],
        ["stats", "grouped_summary", "--outcome", "target", "--group", "x"],
    ],
)
def test_every_scoped_table_reader_rejects_digest_mismatch_before_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    inputs = _write_inputs(tmp_path)
    output = tmp_path / "outputs" / "result.json"
    expanded = [str(inputs[item[1:-1]]) if item.startswith("{") else item for item in arguments]

    result = main(
        [
            *expanded[:2],
            "--table",
            str(inputs["table"]),
            "--expected-table-sha256",
            BAD_DIGEST,
            *expanded[2:],
            "--output",
            str(output),
        ]
    )

    assert result == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not output.parent.exists()


@pytest.mark.parametrize(
    ("digest_option", "input_name"),
    [
        ("--expected-table-sha256", "table"),
        ("--expected-split-sha256", "split"),
        ("--expected-model-sha256", "model"),
    ],
)
def test_evaluation_rejects_each_input_digest_mismatch_without_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    digest_option: str,
    input_name: str,
) -> None:
    inputs = _write_inputs(tmp_path)
    output = tmp_path / "outputs" / "evaluation.json"
    digest_arguments = [
        "--expected-table-sha256",
        _sha256(inputs["table"]),
        "--expected-split-sha256",
        _sha256(inputs["split"]),
        "--expected-model-sha256",
        _sha256(inputs["model"]),
    ]
    digest_arguments[digest_arguments.index(digest_option) + 1] = BAD_DIGEST

    result = main(
        [
            "model",
            "evaluate",
            "--table",
            str(inputs["table"]),
            "--split",
            str(inputs["split"]),
            "--target-column",
            "target",
            "--model",
            str(inputs["model"]),
            *digest_arguments,
            "--output",
            str(output),
        ]
    )

    assert result == 1
    error = capsys.readouterr().err
    assert "SHA-256 mismatch" in error
    assert str(inputs[input_name]) in error
    assert not output.parent.exists()


def test_evaluation_accepts_matching_digests_and_preserves_optional_default(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = _write_inputs(tmp_path)
    verified_output = tmp_path / "verified.json"
    default_output = tmp_path / "default.json"
    base_arguments = [
        "model",
        "evaluate",
        "--table",
        str(inputs["table"]),
        "--split",
        str(inputs["split"]),
        "--target-column",
        "target",
        "--model",
        str(inputs["model"]),
    ]

    assert (
        main(
            [
                *base_arguments,
                "--expected-table-sha256",
                _sha256(inputs["table"]),
                "--expected-split-sha256",
                _sha256(inputs["split"]),
                "--expected-model-sha256",
                _sha256(inputs["model"]),
                "--output",
                str(verified_output),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main([*base_arguments, "--output", str(default_output)]) == 0

    assert json.loads(verified_output.read_text(encoding="utf-8")) == json.loads(
        default_output.read_text(encoding="utf-8")
    )


def test_evaluation_detects_source_mutation_before_same_byte_read(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = _write_inputs(tmp_path)
    planned_table_sha256 = _sha256(inputs["table"])
    inputs["table"].write_text("x\ttarget\tid\n-3\t0\t0\n-1\t0\t1\n1\t1\t2\n2\t1\t3\n", encoding="utf-8")
    output = tmp_path / "evaluation.json"

    result = main(
        [
            "model",
            "evaluate",
            "--table",
            str(inputs["table"]),
            "--expected-table-sha256",
            planned_table_sha256,
            "--split",
            str(inputs["split"]),
            "--target-column",
            "target",
            "--model",
            str(inputs["model"]),
            "--output",
            str(output),
        ]
    )

    assert result == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not output.exists()


def test_training_reads_staged_table_but_records_portable_table_reference(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = _write_inputs(tmp_path)
    output = tmp_path / "trained.json"

    result = main(
        [
            "model",
            "train",
            "--table",
            str(inputs["table"]),
            "--table-reference",
            "outputs/features.tsv",
            "--split",
            str(inputs["split"]),
            "--target-column",
            "target",
            "--feature-columns",
            "x",
            "--iterations",
            "2",
            "--output",
            str(output),
        ]
    )

    assert result == 0, capsys.readouterr().err
    assert json.loads(output.read_text(encoding="utf-8"))["table_path"] == "outputs/features.tsv"


def test_training_without_table_reference_preserves_existing_provenance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = _write_inputs(tmp_path)
    output = tmp_path / "trained.json"

    result = main(
        [
            "model",
            "train",
            "--table",
            str(inputs["table"]),
            "--split",
            str(inputs["split"]),
            "--target-column",
            "target",
            "--feature-columns",
            "x",
            "--iterations",
            "2",
            "--output",
            str(output),
        ]
    )

    assert result == 0, capsys.readouterr().err
    assert json.loads(output.read_text(encoding="utf-8"))["table_path"] == str(inputs["table"])


def test_regression_training_table_reference_is_metadata_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = _write_inputs(tmp_path)
    output = tmp_path / "regression-model.json"

    result = main(
        [
            "regression",
            "train",
            "--table",
            str(inputs["table"]),
            "--table-reference",
            "outputs/features.tsv",
            "--split",
            str(inputs["split"]),
            "--target-column",
            "target",
            "--feature-columns",
            "x",
            "--output",
            str(output),
        ]
    )

    assert result == 0, capsys.readouterr().err
    assert json.loads(output.read_text(encoding="utf-8"))["table_path"] == "outputs/features.tsv"
