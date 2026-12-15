import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

from research_platform.neuro.mvpa import manual_smoke


def _write(path, values, *, unit="mm", slope=1.):
    data = np.asarray(values)
    image = nib.Nifti1Image(data[:, None, None], np.eye(4), dtype=data.dtype)
    image.header.set_xyzt_units(unit)
    image.header.set_slope_inter(slope, 0.)
    nib.save(image, path)


class ManualMappingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.mask = self.root / "mask.nii.gz"
        _write(self.mask, [1., 1., 0., 1.])
        self.runs = {"01": self.root / "first.feat", "02": self.root / "second.feat"}
        for run, difference, variance in [
            ("01", [3., 2., 50., -3.], [.25, 1., 5., 2.]),
            ("02", [-2., 0., 70., 6.], [1.75, 7., 1., 16.]),
        ]:
            feat = self.runs[run]
            (feat / "stats").mkdir(parents=True)
            (feat / "design.fsf").write_text(
                "set fmri(evtitle1) B\nset fmri(evtitle2) Bright\nset fmri(evtitle3) Dark\n"
            )
            _write(feat / "stats/pe2.nii.gz", difference)
            _write(feat / "stats/pe3.nii.gz", np.zeros(4))
            _write(feat / "stats/sigmasquareds.nii.gz", variance)
        self.event = self.root / "common.txt"
        self.event.write_text("-1 0 -2\n\n0 1 0\n")

    def smoke(self, **changes):
        args = dict(subject="synthetic", roi_mask_path=self.mask, feat_runs=self.runs,
                    condition_a="Bright", condition_b="Dark", event_pattern=str(self.event))
        return manual_smoke.compute_manual_crossnobis_smoke(**{**args, **changes})

    def test_smoke_resolves_condition_id_and_aliases_together(self):
        def compute(aliases, name="light"):
            return self.smoke(condition_a=name, condition_a_aliases=aliases)

        for aliases in (["B", "Bright"], ["Bright", "B"], ["Bright", False], ["Bright", None],
                        ["Bright", ""], {"Bright": "B"}, False, None):
            with self.subTest(aliases=aliases), self.assertRaises(ValueError):
                compute(aliases)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            compute("Bright", "B")
        for aliases in ("Bright", ("BRIGHT", "bright")):
            self.assertEqual(compute(aliases)["pe_mapping_summary"][0]["condition_a"]["pe_number"], 2)

    def test_explicit_events_and_design_can_be_shared(self):
        result = self.smoke(
            design_files={"run-02": self.runs["01"] / "design.fsf"},
            event_files={(f"run-{run}", name): self.event for run in self.runs for name in ("Bright", "Dark")},
            event_pattern="absent.txt", min_events=2,
        )
        self.assertEqual(result["n_voxels_used"], 3)
        self.assertAlmostEqual(result["crossnobis"], -8 / 3)
        self.assertEqual(result["pe_mapping_summary"][1]["design_fsf"], str(self.runs["01"] / "design.fsf"))

    def test_invalid_or_ignored_arguments(self):
        for change in (
            dict(subject=""), dict(subject="sub-"), dict(tolerance=float("nan")), dict(tolerance=-1),
            dict(feat_runs={}), dict(feat_runs={"sess:01": self.runs["01"]}),
            dict(feat_runs={**self.runs, "run-01": self.root}),
            dict(condition_a="dark"), dict(condition_b="not:an:id"),
            dict(event_files={("02", "light"): self.event}),
            dict(event_files={("01", "Dark"): self.event, ("run-01", "Dark"): self.event}),
            dict(design_files={"03": self.event}), dict(design_files={"run-01": self.root / "missing"}),
            dict(excluded_runs=["03"]), dict(excluded_runs=["01", "run-01"]),
            dict(event_pattern="{typo}"), dict(event_pattern="{phase}"), dict(event_pattern="{run.upper}"),
        ):
            with self.subTest(change=change), self.assertRaises((ValueError, FileNotFoundError)):
                self.smoke(**change)

    def test_reused_estimates_or_directories(self):
        alias = self.root / "third.feat"
        alias.symlink_to(self.runs["02"])
        with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "directory"):
            self.smoke(feat_runs={**self.runs, "03": alias})
        first = self.runs["01"] / "stats/pe2.nii.gz"
        for run, name in (("02", "pe2"), ("01", "pe3"), ("02", "sigmasquareds")):
            path = self.runs[run] / f"stats/{name}.nii.gz"
            original = path.read_bytes()
            for link in (path.hardlink_to, path.symlink_to):
                with self.subTest(run=run, name=name, link=link):
                    path.unlink()
                    link(first)
                    with self.assertRaisesRegex(ValueError, "pe2"):
                        self.smoke()
            path.unlink()
            path.write_bytes(original)

    def test_run_prefix_must_be_single_and_lowercase(self):
        for first, second in (("run-01", "RUN-01"), ("01", "Run-01"), ("run-RuN-01", "02")):
            with self.subTest(first=first, second=second), self.assertRaisesRegex(ValueError, "run-"):
                self.smoke(feat_runs={first: self.runs["01"], second: self.runs["02"]})
        for first, second in (("01", "1"), ("run-RunA", "B")):
            result = self.smoke(feat_runs={first: self.runs["01"], second: self.runs["02"]})
            self.assertEqual(result["valid_runs"], [first.removeprefix("run-"), second])

    def test_reports_effective_voxel_minimum(self):
        self.assertEqual(self.smoke()["min_valid_voxels"], 2)
        result = self.smoke(min_valid_voxels=4)
        self.assertEqual(result["status"], "insufficient_valid_voxels")
        self.assertEqual(result["min_valid_voxels"], 4)

    def test_geometry_mask_and_storage(self):
        pe = self.runs["01"] / "stats/pe2.nii.gz"
        for path, values, unit in (
            (pe, np.ones(4), "meter"), (pe, np.ones((4, 1)), "mm"), (pe, np.ones(4, complex), "mm"),
            (pe, np.full(4, 2**60, np.uint64), "mm"),
            (self.mask, np.full(4, 0.5), "mm"), (self.mask, np.full(4, np.nan), "mm"),
        ):
            original = path.read_bytes()
            with self.subTest(path=path, values=values, unit=unit):
                _write(path, values, unit=unit)
                with self.assertRaises(ValueError):
                    self.smoke()
            path.write_bytes(original)

    def test_scaled_codes_checked_on_selected_voxels(self):
        pe = self.runs["01"] / "stats/pe2.nii.gz"
        _write(pe, np.array([6, 4, 2**60, -6]), slope=.5)
        self.assertAlmostEqual(self.smoke()["crossnobis"], -8 / 3)
        _write(pe, np.full(4, np.finfo(float).max), slope=2.)
        with self.assertRaisesRegex(ValueError, "scaling"):
            self.smoke()

    def test_malformed_events(self):
        for text in ("a b c", "0 -1 1", "0 1 1 1", "0 1 1e-900", "# note"):
            self.event.write_text(text)
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, self.event.name):
                self.smoke()

    def test_zero_threshold_still_requires_known_counts(self):
        self.event.write_text("")
        self.assertAlmostEqual(self.smoke(min_events=0)["crossnobis"], -8 / 3)
        self.event.unlink()
        self.assertEqual(self.smoke(min_events=0)["status"], "insufficient_valid_runs")

    def test_output_keeps_missing_inputs_unoccupied(self):
        missing = self.root / "missing"
        design = self.root / "unwritten"
        for path in (missing, missing / "summary", design, design / "summary", self.root / "UNWRITTEN",
                     self.runs["01"] / "stats/qc"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.smoke(feat_runs={**self.runs, "03": missing}, excluded_runs=["03"],
                           design_files={"03": design}, output_path=path)
        self.assertFalse(missing.exists())
        self.assertFalse(design.exists())

    def test_output_must_be_new_and_separate(self):
        out = self.root / "results/qc.json"
        self.smoke(output_path=out, excluded_runs=["run-02"])
        original = out.read_bytes()
        self.assertEqual(json.loads(original)["status"], "insufficient_valid_runs")
        parent = self.root / "linked"
        parent.symlink_to(out.parent)
        missing = self.root / "missing.json"
        alias = self.root / "alias"
        alias.symlink_to(missing)
        for target in (out, self.event, self.mask, parent / "new", missing, alias):
            with self.subTest(target=target), self.assertRaises((ValueError, FileExistsError)):
                self.smoke(output_path=target, event_files={("02", "Dark"): alias}, excluded_runs=["02"])
        self.assertEqual(original, out.read_bytes())
        self.assertFalse(missing.exists())
        with self.assertRaises(ValueError):
            self.smoke(output_path=self.root / "02.json", event_pattern=str(self.root / "{run}.json"),
                       excluded_runs=["run-02"], event_files={("02", c): self.event for c in ("Bright", "Dark")})
        self.assertFalse((self.root / "02.json").exists())
        _write(self.mask, np.zeros(4))
        self.assertEqual(self.smoke()["status"], "empty_roi_mask")

    def test_output_reserves_dangling_estimate_links_even_on_unused_runs(self):
        third = self.root / "third.feat"
        stats = third / "stats"
        stats.mkdir(parents=True)
        args = dict(feat_runs={**self.runs, "03": third}, event_files={("03", "Dark"): third / "missing"})
        for name, outcome in (("sigmasquareds.nii.gz", "missing"), ("pe2.nii.gz", "exclude"),
                              ("PE42.NII", "parent"), ("SigmaSquareds.NII", "empty")):
            reserved = self.root / outcome
            alias = self.root / f"alias-{outcome}"
            alias.symlink_to(reserved)
            (stats / name).symlink_to(alias)
            if outcome == "empty":
                _write(self.mask, np.zeros(4))
            target = reserved / "qc.json" if outcome == "parent" else reserved
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "separate"):
                    self.smoke(**args, output_path=target, excluded_runs=["03"] if outcome == "exclude" else [])
                self.assertFalse(reserved.exists())
        out = self.root / "summary.json"
        self.smoke(**args, output_path=out)
        self.assertEqual(json.loads(out.read_text())["status"], "empty_roi_mask")

    def test_output_rechecks_parent_before_publication(self):
        parent = self.root / "qc"

        def move_parent(path):
            if not parent.is_symlink():
                parent.symlink_to(self.runs["01"] / "stats")
            return 2

        with patch.object(manual_smoke, "count_feat_events", side_effect=move_parent):
            with self.assertRaises(ValueError):
                self.smoke(output_path=parent / "summary")
        self.assertFalse((parent / "summary").exists())

    def test_concurrent_output_wins_and_temporary_file_is_removed(self):
        out = self.root / "qc"
        link = manual_smoke.os.link
        before = set(self.root.iterdir())

        def competing_writer(source, target):
            out.write_text("another result")
            link(source, target)

        with patch.object(manual_smoke.os, "link", side_effect=competing_writer):
            with self.assertRaises(FileExistsError):
                self.smoke(output_path=out)
        self.assertEqual(out.read_text(), "another result")
        self.assertEqual(set(self.root.iterdir()), before | {out})
