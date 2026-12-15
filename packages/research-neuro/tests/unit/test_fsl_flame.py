from pathlib import Path
import tempfile
import unittest

from research_platform.neuro.fsl.flame import build_fixed_effects_command_plan, write_fixed_effects_design


class FixedEffectsDesignTests(unittest.TestCase):
    def test_plan_binds_all_three_design_files_and_direct_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve() / "work"
            plan = build_fixed_effects_command_plan(
                cope_inputs=["one", "two"], varcope_inputs=["a", "b"], mask_path="mask",
                work_dir=work, output_dir=work.parent / "out", design_file=work / "design.mat",
            )
            self.assertFalse(work.exists())
            design = write_fixed_effects_design(work, n_inputs=2)
            self.assertIn(f"--dm={design.design_mat}", plan.commands[2])
            self.assertIn(f"--tc={design.design_con}", plan.commands[2])
            self.assertIn(f"--cs={design.design_grp}", plan.commands[2])
            self.assertIn(f"--ld={work.parent / 'out' / 'stats'}", plan.commands[2])
            for path in (design.design_mat, design.design_grp):
                self.assertIn("/NumPoints 2", path.read_text())
                self.assertEqual(path.read_text().split("/Matrix")[1].split(), ["1", "1"])

    def test_invalid_count_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            for count in (True, 2.5, 1.0, "2", 0, -1):
                with self.subTest(count=count), self.assertRaises(ValueError):
                    write_fixed_effects_design(work, n_inputs=count)
            self.assertFalse(work.exists())

    def test_writer_never_replaces_existing_designs_or_follows_links(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        source = root / "source"
        source.write_text("untouched")
        for case in ("file", "symlink", "hardlink", "directory", "dangling"):
            with self.subTest(case=case):
                folder = root / case
                folder.mkdir()
                group = folder / "design.grp"
                if case == "file":
                    group.write_text("prior")
                elif case == "symlink":
                    group.symlink_to(source)
                elif case == "hardlink":
                    group.hardlink_to(source)
                elif case == "directory":
                    group.mkdir()
                else:
                    group.symlink_to(root / "new")
                with self.assertRaises((OSError, ValueError, RuntimeError)):
                    write_fixed_effects_design(folder, n_inputs=2)
                self.assertEqual(list(folder.iterdir()), [group])
                self.assertEqual(source.read_text(), "untouched")
                self.assertFalse((root / "new").exists())
                if case == "file":
                    self.assertEqual(group.read_text(), "prior")

    def test_derived_and_explicit_paths_cannot_reuse_input_files(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        source = root / "input"
        source.write_text("input")
        (root / "stats").mkdir()
        args = dict(
            cope_inputs=[source], varcope_inputs=[root / "v"], mask_path=root / "mask",
            work_dir=root, output_dir=root, design_file=root / "design.mat",
        )
        for name in ("v", "mask", "design.mat", "design.con", "design.grp", "merged_cope.nii.gz",
                     "merged_varcope.nii.gz", "stats/cope1.nii.gz", "stats/varcope1.nii.gz"):
            path = root / name
            for link in (path.symlink_to, path.hardlink_to):
                with self.subTest(name=name, link=link):
                    link(source)
                    try:
                        with self.assertRaises(ValueError):
                            build_fixed_effects_command_plan(**args)
                    finally:
                        path.unlink()
        self.assertEqual(build_fixed_effects_command_plan(**args).work_dir, root)

    def test_plan_requires_distinct_nonblank_paths_and_paired_sequences(self):
        args = dict(
            cope_inputs=["one", "two"], varcope_inputs=["a", "b"], mask_path="mask",
            work_dir="work", output_dir="out", design_file="work/design.mat",
        )
        for update in (
            dict(cope_inputs="ab"), dict(varcope_inputs="ab"), dict(mask_path=" "),
            dict(cope_inputs=["one", "one"]), dict(varcope_inputs=["b", "b"]),
            dict(cope_inputs=["a", "two"]), dict(varcope_inputs=["b", ""]),
            dict(merged_cope_path="one"), dict(merged_varcope_path="work/merged_cope.nii.gz"),
            dict(t_contrast_file="work/design.mat"), dict(design_file="work/design.grp"),
            dict(merged_varcope_path="out/stats/cope1.nii.gz"),
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                build_fixed_effects_command_plan(**{**args, **update})
