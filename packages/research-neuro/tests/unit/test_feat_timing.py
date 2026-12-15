"""Synthetic constant-interval FEAT input checks."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from research_platform.neuro.fsl import infer_nvols_and_tr


class FeatTimingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch("shutil.which", return_value=None))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.derivative = self.root / "derivatives" / "processed"
        self.func = self.derivative / "sub-01" / "ses-01" / "func"
        self.func.mkdir(parents=True)
        self.base = "sub-01_ses-01_task-test_rec-a_dir-AP_run-1_echo-2"
        self.image = self.func / f"{self.base}_space-MNI_desc-clean_bold.nii"
        self.exact = self.image.with_suffix(".json")

    def write_image(self, interval=1.5, units=8, shape=(2, 3, 4, 5), kind=nib.Nifti1Header, endian="<"):
        # Header only. No voxel data should be read during planning.
        header = kind(endianness=endian)
        header.set_data_shape(shape)
        header["pixdim"][4] = interval
        header["xyzt_units"] = units | 2
        self.image.write_bytes(header.binaryblock)

    def infer(self, **options):
        return infer_nvols_and_tr(self.image, metadata_search_roots=[self.root, self.derivative], **options)

    def test_units_and_header_precision(self):
        for kind, epsilon in ((nib.Nifti1Header, 2**-23), (nib.Nifti2Header, 2**-52)):
            for endian in ("<", ">"):
                for unit, scale in ((8, 1), (16, 1000), (24, 1000000)):
                    with self.subTest(kind=kind, endian=endian, unit=unit):
                        self.write_image(0.857 * scale, unit, kind=kind, endian=endian)
                        self.assertAlmostEqual(self.infer()[1], 0.857, delta=epsilon * 0.857)
                        self.exact.write_text('{"RepetitionTime": 0.857}')
                        self.assertEqual(self.infer(), (5, 0.857))
                        self.exact.unlink()
            self.write_image(1, kind=kind)
            self.exact.write_text(f'{{"RepetitionTime": {1 + epsilon}}}')
            self.assertEqual(self.infer(), (5, 1 + epsilon))
            self.exact.write_text(f'{{"RepetitionTime": {1 + 2 * epsilon}}}')
            with self.assertRaises(ValueError):
                self.infer()
            self.exact.unlink()

    def test_missing_library_preserves_nifti1_timing_only(self):
        self.write_image(857, 16, endian=">")
        with mock.patch.dict(sys.modules, {"nibabel": None}):
            self.assertEqual(self.infer(), (5, 0.857))
        self.write_image(kind=nib.Nifti2Header)
        with mock.patch.dict(sys.modules, {"nibabel": None}), self.assertRaisesRegex(ValueError, "NiBabel"):
            self.infer(override_tr=1.5)

    def test_requires_scalar_time_series_even_with_override(self):
        for shape in ((2, 3, 4), (2, 3, 4, 1), (2, 3, 4, 0), (0, 3, 4, 5), (2, 3, 4, 5, 2)):
            self.write_image(shape=shape)
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.infer(override_tr=1)
        self.write_image(shape=(2, 3, 4, 5, 1, 1))
        self.assertEqual(self.infer(), (5, 1.5))

    def test_requires_real_scalar_datatype_and_matching_bit_depth(self):
        for kind in (nib.Nifti1Header, nib.Nifti2Header):
            for code, bits in ((128, 24), (2304, 32), (32, 64), (0, 0), (16, 64), (4, 8)):
                header = kind(endianness=">")
                header.set_data_shape((2, 3, 4, 5))
                header["datatype"], header["bitpix"] = code, bits
                self.image.write_bytes(header.binaryblock)
                with self.subTest(kind=kind, code=code), self.assertRaisesRegex(ValueError, "datatype"):
                    self.infer(override_tr=1)
                if kind == nib.Nifti1Header:
                    with mock.patch.dict(sys.modules, {"nibabel": None}), self.assertRaisesRegex(ValueError, "datatype"):
                        self.infer(override_tr=1)

    def test_invalid_header_or_clock_is_not_missing(self):
        for kind in (nib.Nifti1Header, nib.Nifti2Header):
            for interval, clock in ((-1, 8), (float("nan"), 8), (float("inf"), 8),
                                    (1, 32), (1, 40), (1, 48), (1, 56), (1, 72)):
                self.write_image(interval, clock, kind=kind)
                with self.subTest(kind=kind, interval=interval, clock=clock), self.assertRaises(ValueError):
                    self.infer(override_tr=1.5)
            self.write_image(kind=kind)
            data = self.image.read_bytes()
            for damaged in (data[:123], data.replace(b"n+", b"xx")):
                self.image.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    self.infer(override_tr=1.5)

    def test_missing_interval_or_units_needs_seconds(self):
        for interval, clock in ((0, 8), (1500, 0)):
            self.write_image(interval, clock)
            with self.assertRaises(ValueError):
                self.infer()
            self.assertEqual(self.infer(override_tr=2.5), (5, 2.5))
            self.exact.write_text('{"RepetitionTime": 1.5}')
            self.assertEqual(self.infer(), (5, 1.5))
            self.exact.unlink()

    def test_invalid_numbers_and_ambiguous_metadata(self):
        self.write_image()
        for val in ("1.5", True, False, -1, 0, float("nan"), float("inf"), {}, []):
            with self.subTest(val=val), self.assertRaises(ValueError):
                self.infer(override_tr=val)
        for text in (
            '{', '[]', '{"VolumeTiming": [0,1,3,4,5]}',
            '{"RepetitionTime": 1.5, "RepetitionTime": 1.5}',
            *(f'{{"RepetitionTime": {val}}}' for val in ('"1.5"', 'true', 'null', '0', '-2', 'NaN', '1e999')),
        ):
            self.exact.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.infer(override_tr=2.0)

    def test_inheritance_checks_same_level_and_retains_volume_timing(self):
        self.write_image()
        (self.derivative / "task-test_bold.json").write_text('{"RepetitionTime": 2}')
        (self.func.parent / "bold.json").write_text('{"RepetitionTime": 1.5}')
        self.exact.write_text('{}')
        self.assertEqual(self.infer(), (5, 1.5))
        other = self.func / "task-test_bold.json"
        other.write_text('{"RepetitionTime": 1.5}')
        with self.assertRaisesRegex(ValueError, "mbiguous"):
            self.infer(override_tr=1.5)
        other.unlink()
        (self.derivative / "task-test_bold.json").write_text('{"VolumeTiming": [0,1,2,3,4]}')
        with self.assertRaisesRegex(ValueError, "VolumeTiming"):
            self.infer(override_tr=1.5)

    def test_raw_run_and_derivative_have_separate_inheritance(self):
        self.write_image(0)
        (self.root / "task-test_bold.json").write_text('{"RepetitionTime": 2}')
        raw = self.root / "sub-01" / "ses-01" / "func"
        raw.mkdir(parents=True)
        (raw / f"{self.base}_bold.json").write_text('{"RepetitionTime": 1.5}')
        self.assertEqual(self.infer(), (5, 1.5))
        self.exact.write_text('{"RepetitionTime": 1}')
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.infer(override_tr=1)

    def test_disallow_mislabeled_alias_and_unreadable_explicit_metadata(self):
        self.write_image()
        other = self.func / "run-10_bold.json"
        with self.assertRaises(ValueError):
            self.infer(metadata_paths=[other])
        other.write_text('{"RepetitionTime": 1.5}')
        self.exact.symlink_to(other)
        with self.assertRaises(ValueError):
            self.infer()

    def test_redirected_metadata_cannot_borrow_another_runs_interval(self):
        self.write_image(0)
        other = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        directory = other / "sub-02" / "ses-87" / "func"
        directory.mkdir(parents=True)
        target = directory / "task-test_bold.json"
        target.write_text('{"RepetitionTime": 9}')
        with self.assertRaises(ValueError):
            self.infer(metadata_paths=[target])
        alias = self.root / "explicit.json"
        alias.symlink_to(target)
        with self.assertRaises(ValueError):
            self.infer(metadata_paths=[alias])
        for alias, destination in (
            (self.exact, target),
            (self.root / "sub-01", directory.parent.parent),
            (self.root / "derivatives" / "sibling", other),
        ):
            alias.symlink_to(destination)
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "redirect|alias|link"):
                self.infer()
            alias.unlink()
        opaque = other / "interval.json"
        opaque.write_text('{"RepetitionTime": 2}')
        self.assertEqual(self.infer(metadata_paths=[opaque]), (5, 2))

    def test_ambiguous_labels_are_distinct_from_other_acquisitions(self):
        self.write_image()
        for label in ("run-01", "echo-02", "task-Test", "run-1_run-1", "run-01_run-1"):
            path = self.func / f"{label}_bold.json"
            path.write_text('{"VolumeTiming": [0,1,2,3,4]}')
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "label"):
                self.infer()
            path.unlink()
        for label in ("run-10", "run-10_echo-02", "task-study", "ses-1", "desc-other", "task-study_run-01"):
            (self.func / f"{label}_bold.json").write_text('{"VolumeTiming": [0,1,2,3,4]}')
        self.assertEqual(self.infer(), (5, 1.5))

    def test_nested_derivatives_do_not_expand_fallback_scope(self):
        self.write_image(0)
        nested = self.derivative / "derivatives" / "nested"
        nested.mkdir(parents=True)
        (nested / f"{self.base}_bold.json").write_text('{"RepetitionTime": 9}')
        with self.assertRaisesRegex(ValueError, "Missing TR"):
            self.infer()

    def test_nonstandard_derivative_root_is_not_another_raw_dataset(self):
        self.write_image(0, kind=nib.Nifti2Header)
        derivative = self.derivative.rename(self.root / "processed")
        image = derivative / self.image.relative_to(self.derivative)
        name = f"{self.base}_desc-other_bold.json"
        nested = derivative / "derivatives" / "nested"
        nested.mkdir(parents=True)
        (nested / name).write_text('{"RepetitionTime": 9}')
        sibling = self.root / "derivatives" / "upstream"
        sibling.mkdir()
        for roots in ([self.root, derivative], [derivative, self.root]):
            with self.subTest(roots=roots), self.assertRaisesRegex(ValueError, "Missing TR"):
                infer_nvols_and_tr(image, metadata_search_roots=roots)
        (sibling / name).write_text('{"RepetitionTime": 0.857}')
        self.assertEqual(infer_nvols_and_tr(image, metadata_search_roots=[derivative, self.root]), (5, 0.857))
        with self.assertRaisesRegex(ValueError, "Missing TR"):
            infer_nvols_and_tr(image, metadata_search_roots=[self.root, derivative, self.root / "extra"])

    def test_related_sidecar_inherits_only_within_its_own_pipeline(self):
        self.write_image(0)
        pipeline = self.root / "derivatives" / "upstream"
        subject = pipeline / "sub-01"
        directory = subject / "ses-01" / "func"
        directory.mkdir(parents=True)
        source = directory / f"{self.base}_desc-other_bold.json"
        source.write_text('{"TaskName": "test"}')
        parent = subject / "task-test_bold.json"
        parent.write_text('{"RepetitionTime": 2}')
        self.assertEqual(self.infer(), (5, 2))
        source.write_text('{"RepetitionTime": 1.375}')
        self.assertEqual(self.infer(), (5, 1.375))
        for bad in ('{', '{"VolumeTiming": [0,1,2,3,4]}'):
            parent.write_text(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.infer()
        parent.write_text('{}')
        (subject / "bold.json").write_text('{}')
        with self.assertRaisesRegex(ValueError, "mbiguous"):
            self.infer()

    def test_explicit_and_exact_metadata_must_agree(self):
        self.write_image()
        self.exact.write_text('{"RepetitionTime": 2.5}')
        with self.assertRaises(ValueError):
            self.infer()
        self.assertEqual(self.infer(override_tr=2), (5, 2.0))
        explicit = self.root / "interval.json"
        explicit.write_text('{"RepetitionTime": 1.5}')
        with self.assertRaises(ValueError):
            self.infer(metadata_paths=[explicit], override_tr=2)

    def test_related_derivatives_require_exact_acquisition_and_agreement(self):
        self.write_image(0)
        for pipeline in ("upstream", "alternative"):
            directory = self.root / "derivatives" / pipeline / "sub-01" / "ses-01" / "func"
            directory.mkdir(parents=True)
            for token in ("run-1", "dir-AP", "echo-2", "ses-01", "rec-a"):
                other = self.base.replace(token, token + "0")
                (directory / f"{other}_bold.json").write_text('{"RepetitionTime": 9}')
            match = directory / f"{self.base}_desc-other_bold.json"
            match.write_text('{"RepetitionTime": 1.5}')
        self.assertEqual(self.infer(), (5, 1.5))
        match.write_text('{"RepetitionTime": 2}')
        with self.assertRaises(ValueError):
            self.infer()
