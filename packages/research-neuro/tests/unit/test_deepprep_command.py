from __future__ import annotations

import os
import shlex
from pathlib import Path
import sys
import tempfile
import unittest

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
CORE_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-core"
NEURO_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-neuro"
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(NEURO_PACKAGE_ROOT / "src"))

from research_platform.neuro.deepprep.command import build_runtime_plan, verify_runtime_inputs


def _write_images(raw, subject="sub-synthetic02", task="exampletask"):
    for folder, name in (("anat", "T1w"), ("func", f"task-{task}_bold")):
        path = raw / subject / folder / f"{subject}_{name}.nii.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"image")


class DeepPrepScopeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.raw = self.root / "raw"
        _write_images(self.raw, "sub-001", "A+B")
        self.manifest = {
            "batch": {"path": "batch.tsv"},
            "dataset": {"root": "raw"},
            "execution": {"mode": "local", "output_dir": "out", "work_dir": "work"},
            "tool": {"inputs": {"fs_license_file": "example"}, "options": {}},
        }

    def plan(self, rows="001\t\tA+B\t\n", *, controls="", managed=False):
        (self.root / "batch.tsv").write_text("subject_id\tsession_id\ttask_id\trun_id\n" + rows)
        directory = self.root / controls
        return build_runtime_plan(
            manifest=self.manifest, workspace_root=self.root, plan_path=directory / "plan.json",
            command_script_path=directory / "commands.sh", managed=managed,
        )

    def test_managed_images_and_inherited_sidecars_match_selected_transfer(self):
        from research_platform.neuro.deepprep.selection import expected_remote_input_files

        subject = self.raw / "sub-001"
        fmap = subject / "ses-02/fmap"
        fmap.mkdir(parents=True)
        (subject / "func/sub-001_task-A+B_bold.nii.gz").rename(subject / "func/sub-001_task-A+B_run-01_bold.nii.gz")
        images = list(subject.rglob("*.nii.gz"))
        for suffix in ("dir-AP_epi", "fieldmap", "phase1", "phase2", "phasediff", "magnitude", "magnitude1", "magnitude2"):
            images.append(fmap / f"sub-001_ses-02_{suffix}.nii")
        images.append(subject / "func/sub-001_task-A+B_run-02_bold.nii.gz")
        selected = set(images)
        for image in images:
            stem = image.name.split(".")[0]
            selected.add(image.with_name(stem + ".json"))
            selected.add(self.raw / (stem.split("_")[-1] + ".json"))
        for path in selected:
            path.write_bytes(b"{}")
        shared = [self.raw / "dataset_description.json", self.raw / "participants.tsv"]
        for path in shared:
            path.write_bytes(b"shared")
        plan = self.plan(managed=True)
        step, = plan["steps"]
        paths = [Path(p) for values in step["inputs"].values() for p in values]
        remote = expected_remote_input_files(
            self.raw, remote_bids_root="/remote", row={"subject_id": "001", "task_id": "A+B"},
        )
        self.assertCountEqual(paths, selected)
        self.assertEqual(remote[:3], ["/remote/dataset_description.json", "/remote/participants.tsv", "/remote/sub-001"])
        self.assertCountEqual(remote[3:], [f"/remote/{p.relative_to(self.raw)}" for p in paths])

        args = dict(manifest=self.manifest, workspace_root=self.root, plan=plan)
        for path in [*shared, self.raw / "task-y_bold.json", fmap / "unselected.json"]:
            path.write_bytes(b"changed")
        _write_images(self.raw, "sub-002", "A+B")
        verify_runtime_inputs(**args, unit=None)
        path = fmap / "sub-001_ses-02_phase2.nii"
        moved = path.with_suffix(".saved")
        path.rename(moved)
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_runtime_inputs(**args, unit=plan["units"][0])
        path.write_bytes(b"{}")
        original = moved.stat()
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_runtime_inputs(**args, unit=None)

    def test_managed_membership_rejects_new_selected_metadata_links_and_ambiguity(self):
        subject = self.raw / "sub-001"
        fmap = subject / "fmap"
        fmap.mkdir()
        inherited = self.raw / "task-A+B_bold.json"
        inherited.write_text("{}")
        plan = self.plan(managed=True)
        args = dict(manifest=self.manifest, workspace_root=self.root, plan=plan, unit=None)
        for path, reason in (
            (fmap / "sub-001_dir-AP_epi.nii.gz", "changed"),
            (subject / "anat/sub-001_T1w.json", "changed"),
            (self.raw / "bold.json", "Ambiguous"),
        ):
            path.write_bytes(b"new")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                verify_runtime_inputs(**args)
            path.unlink()
        direct = subject / "func/sub-001_task-A+B_bold.json"
        direct.symlink_to(inherited)
        with self.assertRaisesRegex(ValueError, "link"):
            verify_runtime_inputs(**args)
        direct.unlink()
        verify_runtime_inputs(**args)
        prior = inherited.stat()
        inherited.write_text("[]")
        os.utime(inherited, ns=(prior.st_atime_ns, prior.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_runtime_inputs(**args)

    def test_managed_plan_checks_field_maps_and_metadata_before_publication(self):
        fmap = self.raw / "sub-001/fmap"
        fmap.mkdir()
        image = fmap / "sub-001_fieldmap.nii"
        image.touch()
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.plan(managed=True)
        image.write_bytes(b"image")
        (fmap / "fieldmap.json").write_text("{}")
        (fmap / "sub-001_fieldmap.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.plan(managed=True)
        for name in ("out", "work", "plan.json", "commands.sh"):
            self.assertFalse((self.root / name).exists())

    def test_managed_bold_only_checks_recon_and_field_maps_but_skips_t1w(self):
        self.manifest["tool"]["options"] = {"bold_only": True}
        self._stage_recon()
        fmap = self.raw / "sub-001/fmap"
        fmap.mkdir()
        (fmap / "sub-001_dir-AP_epi.nii.gz").write_bytes(b"image")
        metadata = self.raw / "epi.json"
        metadata.write_text("{}")
        plan = self.plan(managed=True)
        inputs = plan["steps"][0]["inputs"]
        self.assertEqual(set(inputs), {"bold", "fmap", "sidecars", "recon"})
        args = dict(manifest=self.manifest, workspace_root=self.root, plan=plan, unit=None)
        (self.raw / "T1w.json").write_text("{}")
        verify_runtime_inputs(**args)
        metadata.unlink()
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_runtime_inputs(**args)

    def test_managed_inputs_reject_empty_anatomy_and_functional_files(self):
        from research_platform.neuro.deepprep.adapter import DeepPrepAdapter

        (self.root / "batch.tsv").write_text("subject_id\ttask_id\n001\tA+B\n")
        for path in self.raw.rglob("*.nii.gz"):
            path.write_bytes(b"")
            self.manifest["execution"]["output_dir"] = f"out-{path.parent.name}"
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "nonempty"):
                DeepPrepAdapter().build_runtime_plan(
                    manifest=self.manifest, workspace_root=self.root, plan_path=self.root / f"{path.stem}.json",
                    command_script_path=self.root / f"{path.stem}.sh", managed=True,
                )
            path.write_bytes(b"image")

    def test_managed_input_replay_selects_all_sessions_for_each_requested_task(self):
        from research_platform.neuro.deepprep.adapter import DeepPrepAdapter

        adapter = DeepPrepAdapter()
        (self.root / "batch.tsv").write_text("subject_id\ttask_id\n001\tA+B\n001\tother\n")
        func = self.raw / "sub-001/func"
        (func / "sub-001_task-other_bold.nii.gz").write_bytes(b"image")
        plan = adapter.build_runtime_plan(
            manifest=self.manifest, workspace_root=self.root, plan_path=self.root / "plan.json",
            command_script_path=self.root / "commands.sh", managed=True,
        )
        kwargs = dict(manifest=self.manifest, workspace_root=self.root, plan=plan)
        (func / "sub-001_task-ignored_bold.nii.gz").touch()
        adapter.verify_runtime_inputs(**kwargs, unit=None)
        session = self.raw / "sub-001/ses-later/func"
        session.mkdir(parents=True)
        extra = session / "sub-001_ses-later_task-other_bold.nii.gz"
        extra.write_bytes(b"image")
        adapter.verify_runtime_inputs(**kwargs, unit=plan["units"][0])
        with self.assertRaisesRegex(ValueError, "changed"):
            adapter.verify_runtime_inputs(**kwargs, unit=None)
        extra.unlink()
        next(self.raw.rglob("*T1w.nii.gz")).write_bytes(b"changed")
        for unit in plan["units"]:
            with self.subTest(unit=unit["unit_id"]), self.assertRaisesRegex(ValueError, "changed"):
                adapter.verify_runtime_inputs(**kwargs, unit=unit)

    def test_managed_anatomy_requires_fresh_outputs_and_ignores_functional_changes(self):
        from research_platform.neuro.deepprep.adapter import DeepPrepAdapter

        adapter = DeepPrepAdapter()
        self.manifest["tool"]["options"] = {"anat_only": True}
        (self.root / "batch.tsv").write_text("subject_id\n001\n")
        args = dict(
            manifest=self.manifest, workspace_root=self.root, plan_path=self.root / "plan.json",
            command_script_path=self.root / "commands.sh", managed=True,
        )
        old = self.root / "out/old"
        old.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "empty outputs"):
            adapter.build_runtime_plan(**args)
        old.rmdir()
        (self.raw / "T1w.json").write_text("{}")
        plan = adapter.build_runtime_plan(**args)
        next(self.raw.rglob("*bold.nii.gz")).unlink()
        (self.raw / "bold.json").touch()
        (self.raw / "sub-001/fmap").symlink_to(self.raw / "absent")
        adapter.verify_runtime_inputs(manifest=self.manifest, workspace_root=self.root, plan=plan, unit=None)
        (self.raw / "T1w.json").unlink()
        with self.assertRaisesRegex(ValueError, "changed"):
            adapter.verify_runtime_inputs(manifest=self.manifest, workspace_root=self.root, plan=plan, unit=None)

    def test_control_conflict_precedes_work_directories_and_plan(self):
        script = self.root / "commands.sh"
        script.write_text("previous")
        with self.assertRaises(ValueError):
            self.plan()
        self.assertEqual(script.read_text(), "previous")
        for name in ("out", "work", "plan.json"):
            self.assertFalse((self.root / name).exists())

    def test_control_exact_repeat_preserves_both_files_and_refuses_orphan(self):
        plan = self.plan()
        files = [Path(plan[name]) for name in ("plan_path", "command_script")]
        revision = [path.stat().st_ctime_ns for path in files]
        self.assertEqual(self.plan(), plan)
        self.assertEqual([path.stat().st_ctime_ns for path in files], revision)
        files[1].unlink()
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.plan()
        self.assertEqual(files[0].stat().st_ctime_ns, revision[0])
        self.assertFalse(files[1].exists())

    def test_control_interruption_after_plan_link_removes_both_new_controls(self):
        import os
        from unittest.mock import patch

        link = os.link
        plan = self.root / "plan.json"
        script = self.root / "commands.sh"

        def interrupt(source, target):
            link(source, target)
            if target == plan:
                self.assertTrue(script.is_file())
                raise KeyboardInterrupt

        with patch("os.link", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.plan()
        self.assertFalse(script.exists())
        self.assertFalse(plan.exists())

    def test_minimum_products_follow_selected_space_and_mode(self):
        stem = "BOLD/sub-001/func/sub-001_task-A+B"
        coreg = stem + "_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt"
        anatomy = ["Recon/sub-001/" + name for name in ("mri/T1.mgz", "mri/aparc+aseg.mgz", "surf/lh.white", "surf/rh.white")]
        for options, suffix in (
            ({}, "_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"),
            ({"bold_volume_space": "None"}, "_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt"),
            ({"bold_cifti": True, "bold_volume_res": 2}, "_space-MNI152NLin6Asym_res-02_desc-preproc_bold.nii.gz"),
        ):
            self.manifest["tool"]["options"] = options
            plan = self.plan(controls=suffix)
            self.assertEqual(plan["steps"], plan["units"][0]["steps"])
            self.assertCountEqual(plan["steps"][0]["expected_products"], anatomy + [coreg, stem + suffix])
            argv = plan["steps"][0]["command"]
            self.assertEqual(argv[argv.index("--bold_volume_res") + 1], "02" if options.get("bold_cifti") else "2")
        self.manifest["tool"]["options"] = {"anat_only": True}
        self.assertCountEqual(self.plan("001\t\t\t\n")["steps"][0]["expected_products"], anatomy)

    def test_minimum_products_reject_unsupported_resolution_and_cifti_overrides(self):
        for options in (
            *({"bold_volume_res": val} for val in (True, 0, "1e2", 2.0, "1.5", 2**63)),
            {"bold_cifti": True, "bold_surface_spaces": "fsnative"},
            {"bold_cifti": True, "bold_volume_space": "None"},
            {"bold_cifti": True, "bold_volume_res": "01"},
        ):
            self.manifest["tool"]["options"] = options
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan()
        self.assertFalse((self.root / "out").exists())

    def test_minimum_products_reject_existing_recon_and_linked_bold(self):
        out = self.root / "out/deepprep_units/sub-001-A+B"
        existing = out / "Recon/sub-001/mri/T1.mgz"
        existing.parent.mkdir(parents=True)
        existing.touch()
        with self.assertRaisesRegex(ValueError, "T1.mgz"):
            self.plan()
        existing.unlink()
        (out / "BOLD").symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "BOLD"):
            self.plan()
        self.assertFalse((self.root / "plan.json").exists())

    def test_mounts_home_and_nextflow_keep_literal_paths(self):
        output = "out # $trial 'a' \"b\""
        self.manifest["execution"]["output_dir"] = output
        self.manifest["tool"]["inputs"]["fs_license_file"] = "license $trial"
        for backend in ("docker", "apptainer", "singularity"):
            with self.subTest(backend=backend):
                profile = {"execution_backend": backend}
                self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
                plan = self.plan(controls=backend)
                step, = plan["steps"]
                argv = step["command"]
                flag = "-v"
                if backend != "docker":
                    shell = argv[-1]
                    work = Path(step["output_dir"]) / "WorkDir"
                    self.assertIn(f"DEEPPREP_HOME_HOST={shlex.quote(str(work / 'home'))}", shell)
                    target = work / "nextflow/framework/24.10.3/nextflow-24.10.3-one.jar"
                    self.assertIn(f"NEXTFLOW_JAR_TARGET={shlex.quote(str(target))}", shell)
                    self.assertIn("os.link(", shell)
                    self.assertNotIn('cp "$NEXTFLOW_JAR_SOURCE" "$NEXTFLOW_JAR_TARGET"', shell)
                    self.assertIn("os.link(", plan["container_prep"]["command"][-1])
                    argv, flag = shlex.split(shell.splitlines()[-1]), "--bind"
                self.assertEqual([argv[i + 1] for i, arg in enumerate(argv) if arg == flag], [
                    f"{self.raw}:/input:ro", f"{step['output_dir']}:/output",
                    f"{self.root}/license $trial:/fs_license.txt:ro",
                ])

    def test_rejects_unsafe_paths_before_plan_writes(self):
        self.manifest["execution"]["mode"] = "slurm"
        for block, key, value in (
            ("container", "image_name", "../outside"), ("container", "image_root", "$SCRATCH/../x"),
            ("nextflow", "version", ".."), ("nextflow", "jar_name", "/other.jar"),
            ("nextflow", "jar_name", "x\n"), ("nextflow", "host_home", "$(touch x)"),
        ):
            with self.subTest(key=key, value=value):
                profile = {block: {key: value}}
                self.manifest["tool"]["runtime_profile"] = {"config": {"slurm": profile}}
                with self.assertRaises(ValueError):
                    self.plan()
                self.assertFalse((self.root / "plan.json").exists())
                self.assertFalse((self.root / "out").exists())

    def test_site_paths_remain_explicit_and_jar_directory_cannot_redirect_writes(self):
        profile = {
            "execution_backend": "singularity", "container": {"image": "$IMAGE", "pull_mode": "never"},
            "nextflow": {"host_home": "${HOME_DIR:-$SCRATCH/site}"},
        }
        self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
        plan = self.plan()
        self.assertIsNone(plan["container_prep"])
        step, = plan["steps"]
        self.assertIn('RUNTIME_IMAGE="$IMAGE"', step["command"][-1])
        self.assertIn('NEXTFLOW_JAR_SOURCE="${HOME_DIR:-$SCRATCH/site}/framework/', step["command"][-1])
        framework = Path(step["output_dir"]) / "WorkDir/nextflow/framework"
        framework.symlink_to(self.raw, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.plan()

    def test_writable_output_cannot_expose_license(self):
        license_file = self.root / "out/deepprep_units/sub-001-A+B/license"
        alias = self.root / "link"
        alias.symlink_to(license_file)
        for backend in ("docker", "apptainer", "singularity"):
            profile = {"execution_backend": backend}
            self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
            for path in (license_file, alias):
                self.manifest["tool"]["inputs"]["fs_license_file"] = str(path)
                with self.subTest(backend=backend, path=path), self.assertRaisesRegex(ValueError, "mount"):
                    self.plan()
        self.assertFalse((self.root / "out").exists())

    def test_job_paths_checked_before_image_pull_and_jar_copy(self):
        profile = {
            "execution_backend": "singularity",
            "container": {"image_root": "$IMG/framework/v", "image_name": "cached.sif"},
            "nextflow": {"host_home": "$JARS", "version": "v", "jar_name": "cached.sif"},
        }
        self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
        plan = self.plan()
        prep = plan["container_prep"]["command"][-1]
        self.assertIn("$JARS/framework/v/cached.sif", prep)
        self.assertIn(plan["output_data_root"], prep)
        self.assertLess(prep.index("os.path.commonpath"), prep.index("singularity pull"))
        self.assertLess(prep.index("Choose distinct cache files"), prep.index("singularity pull"))
        run = plan["steps"][0]["command"][-1]
        self.assertLess(run.index("os.path.abspath"), run.index("cp --"))
        profile["nextflow"]["host_home"] = "$IMG"
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.plan()
        profile["nextflow"]["host_home"] = plan["output_data_root"]
        with self.assertRaisesRegex(ValueError, "unit output tree"):
            self.plan()

    def test_prestaged_files_stay_outside_writable_units(self):
        managed = self.root / "out/deepprep_units/sub-001-A+B"
        for mode in ("never", "if_missing"):
            for enabled in (False, True):
                profile = {
                    "execution_backend": "apptainer",
                    "container": {"image": str(managed / "image.sif"), "pull_mode": mode},
                    "nextflow": {"enabled": enabled, "host_home": "$JARS"},
                }
                self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
                with self.subTest(mode=mode, enabled=enabled), self.assertRaisesRegex(ValueError, "unit output tree"):
                    self.plan()
                if enabled:
                    profile["container"]["image"] = "$SITE/image.sif"
                    profile["nextflow"]["host_home"] = str(managed / "other-cache")
                    with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "unit output tree"):
                        self.plan()
        self.assertFalse((self.root / "out").exists())

    def test_prestaged_path_recheck_with_and_without_nextflow(self):
        for enabled in (False, True):
            profile = {
                "execution_backend": "singularity",
                "container": {"image": "$IMAGE", "pull_mode": "never"},
                "nextflow": {"enabled": enabled, "host_home": "$JARS"},
            }
            self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
            with self.subTest(enabled=enabled):
                plan = self.plan(controls=f"nextflow-{enabled}")
                self.assertIsNone(plan["container_prep"])
                shell = plan["steps"][0]["command"][-1]
                self.assertIn(plan["output_data_root"], shell)
                self.assertLess(shell.index("os.path.commonpath"), shell.index("exec singularity"))
                self.assertLess(shell.index('"$RUNTIME_IMAGE" == *://*'), shell.index("exec singularity"))
                if enabled:
                    self.assertLess(shell.index("os.path.commonpath"), shell.index("cp --"))
                    self.assertIn('"$RUNTIME_IMAGE" "$NEXTFLOW_JAR_SOURCE" "$NEXTFLOW_JAR_TARGET"', shell)
                else:
                    self.assertNotIn("NEXTFLOW_JAR", shell)

    def test_registry_never_requires_a_prestaged_apptainer_image(self):
        for backend in ("apptainer", "singularity"):
            for uri in ("oras://demo:1", "docker://demo:1"):
                profile = {"execution_backend": backend, "container": {"image": uri, "pull_mode": "never"}}
                self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
                with self.subTest(backend=backend, uri=uri), self.assertRaisesRegex(ValueError, "sif"):
                    self.plan()
        profile["execution_backend"] = "docker"
        self.assertIn("demo:1", self.plan()["steps"][0]["command"])

    def test_deepprep_refuses_conflicting_cache_settings_before_planning(self):
        self.manifest["execution"]["mode"] = "slurm"
        for profile in (
            {"execution_backend": "singularity", "container": {"backend": "apptainer"}},
            {"container": {"image": "docker://demo:2", "source_image": "docker://demo:1"}},
            {"nextflow": {"container_home": "/output/other"}},
            {"environment": {"NXF_HOME": "/output/other"}},
            {"nextflow": {"enabled": "maybe"}},
        ):
            self.manifest["tool"]["runtime_profile"] = {"config": {"slurm": profile}}
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                self.plan()
        self.assertFalse((self.root / "out").exists())

    def test_nextflow_requires_a_mapping_when_supplied(self):
        from research_platform.neuro.deepprep.command import resolve_container_profile

        with self.assertRaisesRegex(ValueError, "nextflow"):
            resolve_container_profile({"nextflow": None}, mode="slurm")
        self.assertEqual(resolve_container_profile({}, mode="slurm")["nextflow"]["enabled"], "true")
        disabled = resolve_container_profile({"nextflow": {"enabled": False}}, mode="slurm")
        self.assertEqual(disabled["nextflow"]["enabled"], "false")

    def test_invalid_runtime_profiles_never_fall_back_to_a_different_backend(self):
        for mode in ("local", "slurm", "plan", "slrum"):
            self.manifest["execution"]["mode"] = mode
            key = "slurm" if mode == "slurm" else "local"
            profiles = ({},) if mode == "slrum" else ([], {"config": []}, {"config": {key: []}})
            for index, profile in enumerate(profiles):
                self.manifest["tool"]["runtime_profile"] = profile
                with self.subTest(mode=mode, profile=profile), self.assertRaisesRegex(ValueError, "profile|mode"):
                    self.plan(controls=f"{mode}-{index}")
        self.assertFalse((self.root / "out").exists())

    def test_preparation_validates_resolved_environment_without_returning_it(self):
        from unittest.mock import patch
        from research_platform.neuro.deepprep.command import resolve_container_profile, validate_runtime_profile

        with patch("research_platform.core.config_values.os") as config_os:
            settings = {"environment": {"NXF_HOME": "${HOME_IN_IMAGE}", "LABEL": "inside"}}
            config_os.environ = {"HOME_IN_IMAGE": "/other", "EXTRA": "x,NXF_HOME=/other"}
            validate_runtime_profile(settings, mode="slurm")
            with self.assertRaisesRegex(ValueError, "NXF_HOME"):
                resolve_container_profile(settings, mode="slurm")
            for env in ([], None, {"A": "1", " A ": "2"}, {"BAD KEY": "x"},
                        {"K": "${EXTRA}"}, {"K": "one,two"}, {"NXF_HOME": "/other"}):
                with self.subTest(env=env), self.assertRaises(ValueError):
                    resolve_container_profile({"environment": env}, mode="slurm")
            config_os.environ["HOME_IN_IMAGE"] = "/output/WorkDir/nextflow"
            profile = resolve_container_profile(settings, mode="slurm")
            self.assertNotIn("environment", profile)
            self.assertNotIn("inside", str(profile))
            self.manifest["execution"]["mode"] = "slurm"
            self.manifest["tool"]["runtime_profile"] = {"config": {"slurm": settings}}
            step, = self.plan()["steps"]
            self.assertEqual(step["container_env"]["NXF_HOME"], profile["nextflow"]["container_home"])
        with self.assertRaisesRegex(ValueError, "mode"):
            resolve_container_profile({}, mode="slrum")
        with self.assertRaisesRegex(ValueError, "environment"):
            resolve_container_profile({"nextflow": {"enabled": False, "container_home": "/tmp,OTHER=x"}}, mode="slurm")
        docker = resolve_container_profile({"environment": {"NXF_HOME": "one,two"}}, mode="plan")
        self.assertEqual(docker["backend"], "docker")

    def test_deepprep_profile_switch_cannot_disable_its_container(self):
        from research_platform.neuro.deepprep.command import resolve_container_profile

        for backend in ("docker", "apptainer", "singularity"):
            for empty in ("", " ", None):
                block = {"execution_backend": backend, "container": {"backend": empty}}
                with self.subTest(backend=backend, empty=empty), self.assertRaisesRegex(ValueError, "container.backend"):
                    resolve_container_profile(block, mode="local")
            for value in (False, None, "true", "off", 1, 0, []):
                block = {"execution_backend": backend, "container": {"enabled": value}}
                with self.subTest(backend=backend, value=value), self.assertRaisesRegex(ValueError, "enabled"):
                    resolve_container_profile(block, mode="local")

    def test_managed_container_settings_leave_launcher_environment_alone(self):
        from subprocess import CompletedProcess
        from unittest.mock import patch
        from research_platform.core.runtime_plan import execute_runtime_plan

        for backend in ("docker", "apptainer", "singularity"):
            values = {"LAB_CACHE": "container dir=x", "SCRATCH": "/inside"}
            if backend == "docker":
                values["NXF_HOME"] = "/some,dir"
            profile = {
                "execution_backend": backend, "environment": values,
                "container": {"image_root": "$TMPDIR/images"},
                "nextflow": {"enabled": True, "host_home": "$NXF_HOME/jars"},
            }
            self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
            with self.subTest(backend=backend), patch("subprocess.run") as run, patch("subprocess.Popen"):
                run.side_effect = lambda args, **kw: CompletedProcess(args, 0)
                plan = self.plan(controls=backend)
                self.assertEqual(execute_runtime_plan(plan, cwd=self.root), 0)
                self.assertEqual(run.call_count, 1 if backend == "docker" else 2)
                self.assertTrue(all(call.kwargs["env"] is None for call in run.call_args_list))
                step, = plan["steps"]
                self.assertNotIn("env", step)
                self.assertNotIn("\nenv ", Path(plan["command_script"]).read_text())
                self.assertEqual(step["container_env"]["TMPDIR"], "/output/WorkDir/tmp")
                if backend == "docker":
                    self.assertIn("NXF_HOME=/some,dir", step["command"])
                    self.assertEqual(step["container_env"]["HOME"], "/output/WorkDir/home")
                else:
                    for call in run.call_args_list:
                        self.assertIn("$TMPDIR/images", call.args[0][-1])
                        self.assertIn("$NXF_HOME/jars", call.args[0][-1])
                self.assertIn("LAB_CACHE=container dir=x", " ".join(step["command"]))

    def test_ambiguous_container_environment_prevents_planning(self):
        for backend in ("docker", "apptainer", "singularity"):
            invalid = [
                None, [], "X=yes", {1: "y"}, {"": "x"}, {"a=b": "x"}, {"EX": "1", " EX ": "2"},
                {"A B": "x"}, {"1A": "x"}, {"K": "x\0"}, {"K": []}, {"K": None}, {"K": " "},
            ]
            if backend != "docker":
                invalid.append({"K": "x,NXF_HOME=/other"})
            for index, env in enumerate(invalid):
                profile = {"execution_backend": backend, "environment": env}
                self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
                with self.subTest(backend=backend, env=env), self.assertRaises(ValueError):
                    self.plan(controls=f"{backend}-{index}")
        self.assertFalse((self.root / "out").exists())

    def test_container_environment_checks_expanded_values_and_unstaged_home(self):
        from unittest.mock import patch

        profile = {"execution_backend": "apptainer", "nextflow": {"enabled": False}}
        self.manifest["tool"]["runtime_profile"] = {"config": {"local": profile}}
        with patch("research_platform.core.config_values.os") as config_os:
            config_os.environ = {"SETTING": "two words=ok", "MULTIPLE": "x,NXF_HOME=/other"}
            for index, value in enumerate(("${MULTIPLE}", "${UNSET}")):
                profile["environment"] = {"LABEL": value}
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "environment"):
                    self.plan(controls=f"invalid-{index}")
            profile["environment"] = {"LABEL": "${SETTING}", "NXF_HOME": "/unstaged", "COUNT": 3}
            step, = self.plan()["steps"]
            self.assertEqual(step["container_env"]["LABEL"], "two words=ok")
            self.assertEqual(step["container_env"]["NXF_HOME"], "/unstaged")
            self.assertEqual(step["container_env"]["COUNT"], "3")

    def test_adapter_resolves_remote_auxiliary_path_with_import_fallback(self):
        from unittest.mock import patch
        from research_platform.neuro.deepprep.adapter import DeepPrepAdapter

        adapter = DeepPrepAdapter()
        inputs = {"remote_fs_license_file": "${LICENSE_FILE:-fallback.txt}"}
        context = {"preprocessing": {"inputs": inputs}}
        with patch.dict(os.environ, {"LICENSE_FILE": "  example.txt  "}):
            self.assertEqual(adapter.expected_remote_auxiliary_files(context=context), ["example.txt"])
            os.environ["LICENSE_FILE"] = ""
            self.assertEqual(adapter.expected_remote_auxiliary_files(context=context), [])
            del os.environ["LICENSE_FILE"]
            self.assertEqual(adapter.expected_remote_auxiliary_files(context=context), ["fallback.txt"])
        with patch.dict(sys.modules, {"research_platform.core.config_values": None}):
            self.assertEqual(adapter.expected_remote_auxiliary_files(context=context), [inputs["remote_fs_license_file"]])

    def test_command_labels_survive_both_backends(self):
        for mode in ("local", "slurm"):
            self.manifest["execution"]["mode"] = mode
            step, = self.plan(controls=mode)["steps"]
            argv = step["command"]
            if mode == "slurm":
                argv = shlex.split(argv[-1])
            self.assertEqual(argv[argv.index("--participant_label") + 1], "sub-001")
            self.assertEqual(argv[argv.index("--bold_task_type") + 1], "A+B")
            self.assertEqual(step["unit_id"], "sub-001-A+B")
            self.assertEqual(len(step["inputs"]["bold"]), 1)

    def test_disabled_default_options_and_frame_count_are_explicit(self):
        for mode in ("local", "slurm"):
            self.manifest["execution"]["mode"] = mode
            self.manifest["tool"]["options"] = {"bold_confounds": "0", "bold_skip_frame": 0}
            command = self.plan(controls=mode)["steps"][0]["command"]
            argv = shlex.split(command[-1]) if mode == "slurm" else command
            self.assertIn("--bold_sdc", argv)
            for option, value in (("--bold_confounds", "false"), ("--bold_skip_frame", "0")):
                with self.subTest(mode=mode, option=option):
                    self.assertEqual(argv[argv.index(option) + 1], value)
        for options in ({"bold_sdc": "off"}, {"unknown": True}, {"bold_only": "maybe"}, {"bold_skip_frame": 0, "bold_skip_frames": 2},
                        {"device": ["cpu"]}, {"device": "cpu --participant_label sub-002"}, {"bold_volume_res": True},
                        *({"bold_skip_frames": n} for n in (-1, 0.5, False, "1.0", " 1"))):
            self.manifest["tool"]["options"] = options
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan()

    def test_scope_rejected_before_writes(self):
        for row in ("001\t01\tA+B\t", "001\t\tA+B\t01", "001\t\t\t", "001\t\tother\t", "002\t\tA+B\t",
                    "001\t\tA+B\t\nsub-001\t\ttask-A+B\t"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.plan(row + "\n")
        for key, value in (
            ("selection", {"subject_id": "002"}), ("selection", {"session_id": "01"}),
            ("selection", {"task_id": "other"}), ("selection", {"echo": "1"}),
            ("batch", {"path": "batch.tsv", "filters": {"run_id": ["run-01"]}}),
            ("batch", {"path": "batch.tsv", "filters": {"subject_id": ["sub-001", "sub-002"]}}),
        ):
            old = self.manifest.get(key, {})
            self.manifest[key] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.plan()
            self.manifest[key] = old
        for options in ({"ignore_error": True}, {"anat_only": True}, {"bold_task_type": "other"}, {"bold_only": True}):
            self.manifest["tool"]["options"] = options
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan()
        self.assertFalse((self.root / "out").exists())

    def test_no_early_work_directories_on_missing_second_task_or_linked_workdir(self):
        with self.assertRaisesRegex(ValueError, "BOLD"):
            self.plan("001\t\tA+B\t\n001\t\tother\t\n")
        self.assertFalse((self.root / "out").exists())
        unit = self.root / "out/deepprep_units/sub-001-A+B"
        unit.mkdir(parents=True)
        (unit / "WorkDir").symlink_to(self.raw)
        with self.assertRaisesRegex(ValueError, "link"):
            self.plan()
        self.assertFalse((self.raw / "nextflow").exists())

    def test_output_paths_do_not_alias(self):
        _write_images(self.raw, "sub-001", "study")
        tool = self.manifest["tool"]
        for template in ("..", "{session}", "{subject_id}", "../x", "_container-ready", "{task_id:.1}"):
            tool["output"] = {"unit_dir_template": template}
            with self.subTest(template=template), self.assertRaises(ValueError):
                self.plan("001\t\tA+B\t\n001\t\tstudy\t\n")
        tool["output"] = {}
        for name in ("../raw", str(self.raw), "runtime-plan-markers", "."):
            tool["runtime_metadata"] = {"output_data_dirname": name}
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.plan()
        self.assertFalse((self.root / "out").exists())
        tool["runtime_metadata"] = {}
        (self.root / "out").symlink_to(self.raw, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "link"):
            self.plan()
        self.assertFalse((self.raw / "deepprep_units").exists())

    def test_anatomy_and_preexisting_recon(self):
        tool = self.manifest["tool"]
        tool["options"] = {"anat_only": True, "bold_sdc": "off"}
        tool["output"] = {"unit_dir_template": "{subject_id}-{task_id}"}
        step, = self.plan("001\t\t\t\n", controls="anatomy")["steps"]
        self.assertEqual(step["unit_id"], "sub-001")
        self.assertEqual(step["command"][step["command"].index("--bold_sdc") + 1], "false")
        self.assertNotIn("--bold_task_type", step["command"])
        tool["options"] = {"bold_only": True}
        (self.raw / "sub-001/anat/sub-001_T1w.nii.gz").unlink()
        path = self._stage_recon()
        step, = self.plan()["steps"]
        self.assertEqual(len(step["inputs"]["recon"]), 14)
        self.assertTrue(all(p.startswith("BOLD/") for p in step["expected_products"]))
        path.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Recon"):
            self.plan()

    def _stage_recon(self):
        recon = self.root / "out/deepprep_units/sub-001-A+B/Recon/sub-001"
        for folder, names in {
            "mri": "T1 brainmask norm aseg.presurf aseg aparc+aseg".split(),
            "surf": ["lh.pial", "rh.pial", "lh.white", "rh.white"],
            "label": ["lh.cortex.label", "rh.cortex.label", "lh.aparc.annot", "rh.aparc.annot"],
        }.items():
            (recon / folder).mkdir(parents=True)
            for name in names:
                path = recon / folder / (name + ".mgz" if folder == "mri" else name)
                path.write_bytes(b"x")
        return recon / "label/rh.aparc.annot"


class DeepPrepCommandTests(unittest.TestCase):
    def test_build_runtime_plan_renders_apptainer_command_with_pinned_image_and_resources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            batch_path = workspace_root / "project" / "manifests" / "batches" / "deepprep.tsv"
            batch_path.parent.mkdir(parents=True)
            batch_path.write_text("subject_id\ttask_id\nsub-synthetic02\ttask-exampletask\n", encoding="utf-8")
            _write_images(workspace_root / "datasets" / "example-bids")
            output_root = workspace_root / "artifacts" / "runs" / "deepprep-synthetic02" / "outputs"
            work_root = workspace_root / "artifacts" / "runs" / "deepprep-synthetic02" / "work"
            manifest = {
                "batch": {"path": "project/manifests/batches/deepprep.tsv"},
                "dataset": {"root": "datasets/example-bids"},
                "execution": {
                    "mode": "slurm",
                    "output_dir": "artifacts/runs/deepprep-synthetic02/outputs",
                    "work_dir": "artifacts/runs/deepprep-synthetic02/work",
                },
                "resources": {"cpus": 4},
                "selection": {"subject_id": "synthetic02", "task_id": "exampletask"},
                "tool": {
                    "inputs": {"fs_license_file": "secrets/freesurfer/license.txt", "remote_fs_license_file": "/scratch/licenses/license.txt"},
                    "output": {"unit_dir_template": "{subject_id}-{task_id}"},
                    "options": {
                        "bold_task_type": "exampletask",
                        "bold_surface_spaces": "fsnative",
                        "bold_volume_space": "MNI152NLin6Asym",
                        "bold_volume_res": "02",
                        "bold_sdc": True,
                        "bold_confounds": True,
                        "bold_skip_frame": 0,
                        "device": "cpu",
                    },
                    "runtime_metadata": {"output_data_dirname": "deepprep_units"},
                    "runtime_profile": {
                        "name": "deepprep",
                        "config": {
                            "slurm": {
                                "execution_backend": "apptainer",
                                "container": {
                                    "image": "docker://pbfslab/deepprep:25.1.0",
                                    "pull_mode": "if_missing",
                                    "image_root": "/scratch/containers/deepprep",
                                    "image_name": "deepprep_25.1.0.sif",
                                },
                            }
                        },
                    },
                },
            }

            plan = build_runtime_plan(
                manifest=manifest,
                workspace_root=workspace_root,
                plan_path=output_root / "deepprep-plan.json",
                command_script_path=output_root / "run-deepprep.sh",
            )

        self.assertEqual(plan["image"]["reference"], "docker://pbfslab/deepprep:25.1.0")
        self.assertEqual(plan["image"]["runtime_image"], "/scratch/containers/deepprep/deepprep_25.1.0.sif")
        self.assertEqual(plan["resources"], {"cpus": 4, "memory_gb": 32})
        self.assertEqual(plan["steps"][0]["unit_id"], "sub-synthetic02-exampletask")
        self.assertEqual(plan["steps"][0]["output_dir"], str((output_root / "deepprep_units" / "sub-synthetic02-exampletask").resolve()))
        self.assertIsNotNone(plan["container_prep"])
        command_shell = plan["steps"][0]["command"][2]
        self.assertIn("apptainer run", command_shell)
        self.assertIn("/scratch/containers/deepprep/deepprep_25.1.0.sif", command_shell)
        self.assertIn("--home \"$DEEPPREP_HOME_HOST:$DEEPPREP_HOME_DEST\"", command_shell)
        self.assertIn("NEXTFLOW_JAR_SOURCE", command_shell)
        self.assertIn("nextflow-24.10.3-one.jar", command_shell)
        self.assertNotIn("APPTAINERENV_HOME", command_shell)
        self.assertIn("--fs_license_file /fs_license.txt", command_shell)
        quoted_label = shlex.quote("sub-synthetic02")
        self.assertIn(f"--participant_label {quoted_label}", command_shell)
        self.assertIn("--bold_task_type exampletask", command_shell)
        self.assertIn("--bold_surface_spaces fsnative", command_shell)
        self.assertIn("--cpus 4", command_shell)
        self.assertIn("--memory 32", command_shell)

    def test_build_runtime_plan_uses_prestaged_apptainer_sif_without_container_pull(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            batch_path = workspace_root / "project" / "manifests" / "batches" / "deepprep.tsv"
            batch_path.parent.mkdir(parents=True)
            batch_path.write_text("subject_id\ttask_id\nsub-synthetic02\ttask-exampletask\n", encoding="utf-8")
            _write_images(workspace_root / "datasets" / "example-bids")
            output_root = workspace_root / "artifacts" / "runs" / "deepprep-synthetic02" / "outputs"
            manifest = {
                "batch": {"path": "project/manifests/batches/deepprep.tsv"},
                "dataset": {"root": "datasets/example-bids"},
                "execution": {
                    "mode": "slurm",
                    "output_dir": "artifacts/runs/deepprep-synthetic02/outputs",
                    "work_dir": "artifacts/runs/deepprep-synthetic02/work",
                },
                "resources": {"cpus": 4},
                "selection": {"subject_id": "synthetic02", "task_id": "exampletask"},
                "tool": {
                    "inputs": {"remote_fs_license_file": "/scratch/licenses/license.txt"},
                    "options": {"bold_task_type": "exampletask", "device": "cpu"},
                    "runtime_metadata": {"output_data_dirname": "deepprep_units"},
                    "runtime_profile": {
                        "name": "deepprep",
                        "config": {
                            "slurm": {
                                "execution_backend": "apptainer",
                                "container": {
                                    "image": "$SCRATCH/containers/deepprep/deepprep_25.1.0.sif",
                                    "pull_mode": "never",
                                },
                            }
                        },
                    },
                },
            }

            plan = build_runtime_plan(
                manifest=manifest,
                workspace_root=workspace_root,
                plan_path=output_root / "deepprep-plan.json",
                command_script_path=output_root / "run-deepprep.sh",
            )

        self.assertIsNone(plan["container_prep"])
        self.assertEqual(plan["image"]["runtime_image"], "$SCRATCH/containers/deepprep/deepprep_25.1.0.sif")
        self.assertEqual(plan["nextflow"]["version"], "24.10.3")
        self.assertIn("$SCRATCH/containers/deepprep/deepprep_25.1.0.sif", plan["steps"][0]["command"][2])
        self.assertIn("Missing pre-staged Nextflow jar", plan["steps"][0]["command"][2])


if __name__ == "__main__":
    unittest.main()
