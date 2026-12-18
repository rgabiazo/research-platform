"""Exercise public export operations using synthetic distances and renderers."""

from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from research_platform.analysis.mvpa import figure_export, rdm_export, table_export


@pytest.fixture(params=["figure", "rdm", "table"])
def export(request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    kind = request.param
    source = tmp_path / "input.tsv"
    source.write_text(
        "subject_id\tparticipant_id\tsession_id\troi_label\tcondition_pair_id\tcontrast_id\tdistance\t"
        "crossnobis\tmetric\tengine_name\tnormalization_method\tcv_unit_count\tfeature_count\tobservation_count\n"
        + "".join(f"{i}\t{i}\t01\tA\tab\tab\t1\t1\tcrossnobis\tnative_reference\tidentity\t2\t1\t4\n" for i in (1, 2))
    )
    config = {"name": "test", "outputs": {"path": "results"}}
    if kind == "table":
        config["sources"] = [{"path": "input.tsv", "mvpa_set": "x", "phase_id": "p",
                              "analysis_variant": "main", "family_id": "f"}]
        return table_export.plan_or_execute_mvpa_table_export, config, None
    config["input"] = {"path": "input.tsv"}
    if kind == "figure":
        module, draw = figure_export, "_draw_matplotlib_figure"
        config["figures"] = [{"kind": "strip_mean_ci", "figure_id": "plot", "x": "roi_label",
                              "y": "crossnobis", "output_basename": "plot"}]
    else:
        module, draw = rdm_export, "_draw_rdm_heatmap"
        config["rdms"] = [{"kind": "rdm_heatmap", "rdm_id": "plot", "output_basename": "plot",
                           "conditions": [{"id": "a"}, {"id": "b"}],
                           "pairs": [{"condition_a": "a", "condition_b": "b", "contrast_id": "ab"}]}]
    plot = MagicMock()
    plot.savefig.side_effect = lambda path, **kw: Path(path).write_bytes(b"synthetic")
    monkeypatch.setattr(module, "_load_matplotlib_pyplot", MagicMock())
    monkeypatch.setattr(module, draw, lambda *args, **kw: (plot, None, []))
    monkeypatch.setattr(module, "_layout_warnings", lambda *args, **kw: ["layout warning"])
    return getattr(module, f"plan_or_execute_mvpa_{kind}_export"), config, plot


def _run(export, root, execute=True):
    function, config, _ = export
    return function(config, workspace_root=root, root_refs={"artifact_root": root}, execute=execute)


def _files(root: Path) -> set[Path]:
    return {path for path in (root / "results").rglob("*") if not path.is_dir()}


def test_bundle_has_matching_manifest_and_hashes(tmp_path: Path, export) -> None:
    result = _run(export, tmp_path)
    assert result["valid"] and result["executed"], result["errors"]
    item = (result.get("figures") or result.get("rdms") or [result])[0]
    outputs = item["outputs"]
    paths = {key: Path(target["path"]) for key, target in outputs.items()}
    assert set(paths.values()) == _files(tmp_path)
    manifest = json.loads((paths.get("manifest") or paths["manifest_json"]).read_text())
    assert manifest == item["manifest"] and manifest["executed"]
    if "output_hashes" in manifest:
        assert manifest["output_hashes"] == {
            key: sha256(path.read_bytes()).hexdigest() for key, path in paths.items() if key != "manifest_json"
        }
    if "rdms" in result:
        assert item["status"] == manifest["status"] == "written"


@pytest.mark.parametrize("problem", ["execute", "blank", "nul", "alias", "loop", "escape", "parent", "output_link", "file_parent"])
def test_invalid_export_never_writes(tmp_path: Path, export, problem: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fn, config, plot = export
    source = config.get("input") or config["sources"][0]
    if problem in ("blank", "nul"):
        config["outputs"]["path"] = " " if problem == "blank" else "a\0b"
    elif problem == "alias":
        source["relative_path"] = "other.tsv"
    elif problem in ("escape", "parent", "loop"):
        root = tmp_path / "inside"
        root.mkdir()
        if problem == "parent":
            (root / "data").symlink_to(tmp_path)
            source["path"] = "data/input.tsv"
        else:
            (root / "input.tsv").symlink_to((root if problem == "loop" else tmp_path) / "input.tsv")
        tmp_path = root
        monkeypatch.setattr(fn.__module__ + ".read_table", lambda *a, **kw: pytest.fail("read escaped input"))
    elif problem == "output_link":
        (tmp_path / "other").mkdir()
        (tmp_path / "results").symlink_to(tmp_path / "other")
    elif problem == "file_parent":
        (tmp_path / "results").write_text("keep")
    result = _run(export, tmp_path, "false" if problem == "execute" else True)
    assert not result["valid"] and not result["executed"] and result["errors"]
    assert not _files(tmp_path)
    if plot is not None:
        plot.savefig.assert_not_called()


@pytest.mark.parametrize("race", ["collision", "failure", "replacement", "cleanup"])
def test_exclusive_publish_and_rollback(tmp_path: Path, export, monkeypatch: pytest.MonkeyPatch, race: str) -> None:
    linked = []
    link = os.link
    unlink = Path.unlink

    def publish(src, dst, **kwargs):
        path = Path(dst)
        if linked:
            if race == "collision":
                path.write_bytes(b"competing")
                return link(src, dst, **kwargs)
            if race == "replacement":
                linked[0].unlink()
                linked[0].write_bytes(b"replacement")
            raise OSError("failed to link")
        link(src, dst, **kwargs)
        linked.append(path)

    def remove(path, **kwargs):
        if race == "cleanup" and path in linked:
            raise OSError("cannot remove")
        unlink(path, **kwargs)

    monkeypatch.setattr(os, "link", publish)
    monkeypatch.setattr(Path, "unlink", remove)
    result = _run(export, tmp_path)
    assert linked and not result["valid"] and not result["executed"]
    remaining = _files(tmp_path)
    if race == "cleanup":
        assert remaining == set(linked) and linked[0].name in str(result["errors"])
    elif race == "failure":
        assert not remaining
    else:
        assert [path.read_bytes() for path in remaining] == [b"competing" if race == "collision" else b"replacement"]
    assert not list((tmp_path / "results").glob(".*"))


@pytest.mark.parametrize("export", ["figure", "rdm"], indirect=True)
@pytest.mark.parametrize("problem", ["missing", "empty", "crash", "layout", "input_alias"])
def test_renderer_failure_discards_every_item(tmp_path: Path, export, problem: str) -> None:
    _, config, plot = export
    items = config.get("figures") or config["rdms"]
    key = "figure_id" if "figures" in config else "rdm_id"
    items.append({**items[0], key: "second", "output_basename": "second", "fail_on_layout_warning": problem == "layout"})
    if problem == "input_alias":
        config["input_table"] = {"path": "other.tsv"}

    def save(path, **kwargs):
        if Path(path).name == "second.png":
            if problem == "crash":
                raise RuntimeError("render failed")
            if problem == "missing":
                return
            if problem == "empty":
                return Path(path).touch()
        Path(path).write_bytes(b"synthetic")

    plot.savefig.side_effect = save
    result = _run(export, tmp_path)
    assert not result["valid"] and not result["executed"] and result["errors"]
    assert not _files(tmp_path)
    if problem == "input_alias":
        plot.savefig.assert_not_called()
    else:
        assert plot.savefig.call_count >= 4


@pytest.mark.parametrize("export", ["table"], indirect=True)
@pytest.mark.parametrize("settings", [
    {"source": {"path": "input.tsv", "distances_path": "other.tsv"}},
    {"source": {"root_ref": "unknown"}}, {"source": {"path": ""}},
    {"outputs": {"filename_prefix": "../rogue/test"}}, {"outputs": {"path": "example/{tabl_set}"}},
    {"outputs": {"relative_path": "other"}},
])
def test_table_rejects_unresolved_settings(tmp_path: Path, export, settings: dict) -> None:
    config = export[1]
    config["sources"][0].update(settings.get("source", {}))
    config["outputs"].update(settings.get("outputs", {}))
    for execute in (False, True):
        result = _run(export, tmp_path, execute)
        assert not result["valid"] and result["errors"]
        assert list(tmp_path.iterdir()) == [tmp_path / "input.tsv"]


def test_matching_aliases_and_internal_source_link(tmp_path: Path, export) -> None:
    _, config, _ = export
    (tmp_path / "alias.tsv").symlink_to(tmp_path / "input.tsv")
    config["outputs"]["relative_path"] = "results"
    if "sources" in config:
        source = config["sources"][0]
        del source["path"]
        source.update(relative_path="alias.tsv", root_ref="artifact_root")
    else:
        config["input"] = {"path": "alias.tsv"}
        config["input_table"] = {"relative_path": "alias.tsv"}
    result = _run(export, tmp_path)
    assert result["valid"] and result["executed"], result["errors"]


@pytest.mark.parametrize("export", ["figure", "rdm"], indirect=True)
def test_disabled_item_never_uses_renderer_or_claims_a_file(tmp_path: Path, export) -> None:
    _, config, plot = export
    items = config.get("figures") or config["rdms"]
    key = "figure_id" if "figures" in config else "rdm_id"
    items.append({**items[0], key: "omit", "enabled": False, "output_basename": "omit"})
    result = _run(export, tmp_path)
    assert result["valid"], result["errors"]
    assert plot.savefig.call_count == 3
    assert not any(p.name.startswith("omit") for p in _files(tmp_path))
    disabled = (result.get("figures") or result["rdms"])[1]
    assert not disabled["manifest"]["executed"]
    assert all(output["status"] == "disabled" for output in disabled["outputs"].values())


@pytest.mark.parametrize("level", ["set", "item"])
def test_disabled_selection_never_reports_execution(tmp_path: Path, export, level: str) -> None:
    _, config, plot = export
    if level == "set":
        config["enabled"] = False
    else:
        items = config.get("figures") or config.get("rdms") or config["sources"]
        items[0]["enabled"] = False
    result = _run(export, tmp_path)
    assert not result["executed"] and not _files(tmp_path)
    if plot is not None:
        plot.savefig.assert_not_called()


@pytest.mark.parametrize("problem", ["encoding", "large", "permission", "header", "quoted_header", "quoted_field"])
def test_unreadable_or_malformed_source_stops_export(tmp_path: Path, export, problem: str, monkeypatch) -> None:
    source = tmp_path / "input.tsv"
    if problem == "permission":
        original = Path.open

        def guarded_open(path, *args, **kwargs):
            if path == source:
                raise PermissionError("sensitive location")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", guarded_open)
    elif problem == "encoding":
        source.write_bytes(b"\xff")
    else:
        name = {"header": "", "quoted_header": '"bad"x'}.get(problem, "extra")
        value = {"large": "x" * 200_000, "quoted_field": '"bad"x'}.get(problem, "ok")
        rows = source.read_text().splitlines()
        source.write_text("".join(row + "\t" + (value if i else name) + "\n" for i, row in enumerate(rows)))
    result = _run(export, tmp_path)
    assert not result["valid"] and not result["executed"] and not _files(tmp_path)
    assert "input.tsv" in str(result["errors"]) and "sensitive location" not in str(result["errors"])


@pytest.mark.parametrize("complete", [True, False])
def test_cleanup_error_preserves_publication_outcome(tmp_path: Path, export, monkeypatch, complete: bool) -> None:
    import tempfile

    cleanup = tempfile.TemporaryDirectory.cleanup

    def fail_cleanup(directory):
        cleanup(directory)
        if Path(directory.name).name.startswith(".mvpa-"):
            raise OSError("cleanup failed")

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", fail_cleanup)
    if not complete:
        monkeypatch.setattr(os, "link", MagicMock(side_effect=OSError("cannot link")))
    result = _run(export, tmp_path)
    if not complete:
        assert not result["valid"] and not result["executed"] and not _files(tmp_path)
        assert "cleanup" in str(result["errors"])
        return
    assert result["valid"] and result["executed"] and not result["errors"]
    assert "cleanup" in str(result["warnings"])
    item = (result.get("figures") or result.get("rdms") or [result])[0]
    manifest = next(path for path in _files(tmp_path) if path.suffix == ".json")
    assert json.loads(manifest.read_text()) == item["manifest"]
    assert item["manifest"]["executed"]
