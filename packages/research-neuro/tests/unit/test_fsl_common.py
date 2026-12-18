from __future__ import annotations

from pathlib import Path
import gzip
import struct
import sys
import tempfile
import unittest
from unittest import mock

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.neuro.fsl.common import (
    FslContainerSpec,
    build_fsl_container_prepare_shell,
    build_fsl_container_prepare_and_exec_shell,
    build_fsl_headless_env,
    collect_fsl_bind_roots,
    infer_nvols_and_tr,
    resolve_fsl_container_runtime_image,
    resolve_fsl_runtime_backend,
)


class FslCommonTests(unittest.TestCase):
    def test_resolve_fsl_runtime_backend_supports_native_and_apptainer(self) -> None:
        native = resolve_fsl_runtime_backend(
            {"local": {"execution_backend": "native", "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"}}},
            mode="local",
        )
        apptainer = resolve_fsl_runtime_backend(
            {
                "slurm": {
                    "execution_backend": "apptainer",
                    "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"},
                    "container": {
                        "enabled": True,
                        "backend": "apptainer",
                        "image": "docker://lab/fsl:6.0.7",
                        "pull_mode": "if_missing",
                        "image_root": "$SCRATCH/containers/fsl",
                    },
                }
            },
            mode="slurm",
        )

        self.assertEqual(native.execution_backend, "native")
        self.assertEqual(native.environment["FSLOUTPUTTYPE"], "NIFTI_GZ")
        self.assertEqual(apptainer.execution_backend, "apptainer")
        self.assertIsNotNone(apptainer.container)
        self.assertEqual(apptainer.container.pull_mode, "if_missing")
        self.assertTrue(apptainer.container.image_name.endswith(".sif"))

    def test_runtime_profile_mode_and_mapping_are_explicit(self):
        for mode, config in (("local", []), ("local", {"local": None}), ("slurm", {"slurm": []}), ("slrum", {})):
            with self.subTest(mode=mode, config=config), self.assertRaisesRegex(ValueError, "profile|mode"):
                resolve_fsl_runtime_backend(config, mode=mode)
        native = resolve_fsl_runtime_backend({"local": {"environment": {"ITEM": "x,y"}}}, mode="plan")
        self.assertEqual(native.environment, {"ITEM": "x,y"})

    def test_container_environment_checked_in_resolver_and_both_command_forms(self):
        from research_platform.neuro.fsl.common import build_fsl_container_exec_command

        container = FslContainerSpec(enabled=True, backend="apptainer", image="/images/fsl.sif", pull_mode="never")
        profile = {"execution_backend": "apptainer", "container": {"enabled": True, "image": container.image}}
        kwargs = {"backend": "apptainer", "bind_roots": [], "command": ["feat", "example.fsf"]}
        for env in ([], {"A": "1", " A": "2"}, {"K,OTHER": "1"}, {"K": []}, {"K": None},
                    {"K": " "}, {"K": "x\0"}, {"K": "x,FSLOUTPUTTYPE=NIFTI"}):
            with self.subTest(env=env, entry="profile"), self.assertRaisesRegex(ValueError, "environment"):
                resolve_fsl_runtime_backend({"local": profile | {"environment": env}}, mode="local")
            with self.subTest(env=env, entry="argv"), self.assertRaisesRegex(ValueError, "environment"):
                build_fsl_container_exec_command(**kwargs, image_reference=container.image, env=env)
            with self.subTest(env=env, entry="shell"), self.assertRaisesRegex(ValueError, "environment"):
                build_fsl_container_prepare_and_exec_shell(**kwargs, container=container, env=env)
        with self.assertRaisesRegex(ValueError, "environment"):
            resolve_fsl_runtime_backend({"local": profile | {"environment": None}}, mode="local")
        with (
            mock.patch("research_platform.neuro.fsl.common._current_process_env", return_value="user,OTHER=x"),
            self.assertRaisesRegex(ValueError, "environment"),
        ):
            build_fsl_container_exec_command(**kwargs, image_reference=container.image, env=None)
        argv = build_fsl_container_exec_command(**kwargs, image_reference=container.image, env=None)
        self.assertIn("FSL_FEAT_WATCH=0", argv[argv.index("--env") + 1])
        shell = build_fsl_container_prepare_and_exec_shell(**kwargs, container=container, env={"K": "a b=c"})
        self.assertIn("K=a b=c", shell)

    def test_native_profile_switch_cannot_enable_a_container(self):
        for backend in ({}, {"execution_backend": "native"}):
            for value in (True, "false", None, 0, 1, []):
                block = backend | {"container": {"enabled": value}}
                with self.subTest(backend=backend, value=value), self.assertRaisesRegex(ValueError, "enabled"):
                    resolve_fsl_runtime_backend({"local": block}, mode="local")
            block = backend | {"container": {"enabled": False}}
            self.assertIsNone(resolve_fsl_runtime_backend({"local": block}, mode="local").container)

    def test_container_enabled_requires_boolean_true(self):
        for backend in ("apptainer", "singularity"):
            for empty in ("", " ", None):
                block = {"enabled": True, "backend": empty, "image": "demo.sif"}
                profile = {"execution_backend": backend, "container": block}
                with self.subTest(backend=backend, empty=empty), self.assertRaisesRegex(ValueError, "container.backend"):
                    resolve_fsl_runtime_backend({"local": profile}, mode="local")
            for enabled in ("false", "true", "off", 1, 1.0, [True], {"value": True}):
                profile = {"execution_backend": backend, "container": {"enabled": enabled, "image": "demo.sif"}}
                with self.subTest(backend=backend, enabled=enabled), self.assertRaisesRegex(ValueError, "enabled"):
                    resolve_fsl_runtime_backend({"local": profile}, mode="local")

    def test_resolve_fsl_runtime_backend_rejects_invalid_container_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires container.enabled=true"):
            resolve_fsl_runtime_backend(
                {
                    "slurm": {
                        "execution_backend": "apptainer",
                        "container": {"enabled": False, "backend": "apptainer", "image": "docker://lab/fsl:6.0.7"},
                    }
                },
                mode="slurm",
            )

        with self.assertRaisesRegex(ValueError, "container.image_root is required"):
            resolve_fsl_runtime_backend(
                {
                    "slurm": {
                        "execution_backend": "singularity",
                        "container": {
                            "enabled": True,
                            "backend": "singularity",
                            "image": "docker://lab/fsl:6.0.7",
                            "pull_mode": "if_missing",
                        },
                    }
                },
                mode="slurm",
            )

    def test_resolve_fsl_container_runtime_image_uses_existing_sif_or_materializes_docker_uri(self) -> None:
        direct = resolve_fsl_container_runtime_image(
            FslContainerSpec(
                enabled=True,
                backend="apptainer",
                image="/shared/containers/fsl.sif",
                pull_mode="never",
            )
        )
        pulled = resolve_fsl_container_runtime_image(
            FslContainerSpec(
                enabled=True,
                backend="apptainer",
                image="docker://ghcr.io/example/fsl:6.0.7",
                pull_mode="if_missing",
                image_name="fsl-runtime",
                image_root="$SCRATCH/containers/fsl",
            )
        )

        self.assertEqual(direct["runtime_image"], "/shared/containers/fsl.sif")
        self.assertFalse(direct["requires_pull"])
        self.assertEqual(pulled["runtime_image"], "$SCRATCH/containers/fsl/fsl-runtime.sif")
        self.assertTrue(pulled["requires_pull"])

    def test_collect_fsl_bind_roots_includes_selected_analysis_roots_and_dedupes_nested_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            dataset_root = Path(tmp_dir) / "datasets" / "study"
            derivative_root = Path(tmp_dir) / "derivatives" / "fmriprep"
            event_root = Path(tmp_dir) / "analysis-inputs" / "events"
            output_root = workspace_root / "artifacts" / "runs" / "feat-demo" / "outputs"
            output_root.mkdir(parents=True, exist_ok=True)

            manifest = {
                "dataset": {
                    "root": str(dataset_root),
                    "derivative_root": str(derivative_root),
                },
                "analysis": {
                    "input_roots": {
                        "evs": {"path": str(event_root)},
                    },
                    "inputs": {
                        "confounds": {"root": str(event_root / "confounds")},
                    },
                },
            }

            bind_roots = collect_fsl_bind_roots(
                manifest=manifest,
                output_root=output_root,
                workspace_root=workspace_root,
            )

        self.assertIn(str(workspace_root.resolve()), bind_roots)
        self.assertIn(str(dataset_root.resolve()), bind_roots)
        self.assertIn(str(derivative_root.resolve()), bind_roots)
        self.assertIn(str(event_root.resolve()), bind_roots)
        self.assertNotIn(str((event_root / "confounds").resolve()), bind_roots)
        self.assertNotIn(str(output_root.resolve()), bind_roots)

    def test_build_fsl_container_prepare_and_exec_shell_pulls_once_and_runs_headless(self) -> None:
        with mock.patch.dict("research_platform.neuro.fsl.common.os.environ", {"USER": "demo-user"}, clear=True):
            shell = build_fsl_container_prepare_and_exec_shell(
                backend="apptainer",
                container=FslContainerSpec(
                    enabled=True,
                    backend="apptainer",
                    image="docker://ghcr.io/example/fsl:6.0.7",
                    pull_mode="if_missing",
                    image_name="fsl-feat",
                    image_root="$SCRATCH/containers/fsl",
                ),
                bind_roots=["/remote/workspace", "/remote/study"],
                env={"FSLOUTPUTTYPE": "NIFTI_GZ"},
                command=["feat", "/remote/workspace/artifacts/runs/demo/outputs/fsf/demo.fsf"],
            )
            headless_env = build_fsl_headless_env({"FSLOUTPUTTYPE": "NIFTI_GZ"})

        self.assertIn("mktemp -d", shell)
        self.assertNotIn("LOCK_DIR", shell)
        self.assertIn('apptainer pull "$TMP_IMAGE" "$IMAGE_SOURCE"', shell)
        self.assertLess(shell.index("os.link("), shell.index("exec apptainer"))
        self.assertIn("exec apptainer exec --cleanenv", shell)
        self.assertIn("--bind /remote/workspace:/remote/workspace", shell)
        self.assertIn("--bind /remote/study:/remote/study", shell)
        self.assertIn(
            "--env BROWSER=false,FSLOUTPUTTYPE=NIFTI_GZ,FSL_FEAT_WATCH=0,USER=demo-user",
            shell,
        )
        self.assertEqual(headless_env["BROWSER"], "false")
        self.assertEqual(headless_env["FSL_FEAT_WATCH"], "0")
        self.assertEqual(headless_env["USER"], "demo-user")

    def test_staging_uses_one_direct_filename_and_preserves_the_cache_root(self):
        for backend in ("apptainer", "singularity"):
            for name in ("../a", "/a", "a/b", "\nimage", "$IMAGE", ".", ".."):
                container = FslContainerSpec(True, backend, "docker://demo", "if_missing", name, "/images")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    build_fsl_container_prepare_shell(backend=backend, container=container)
            container = FslContainerSpec(True, backend, "docker://demo", "if_missing", "image 1", "/")
            self.assertEqual(resolve_fsl_container_runtime_image(container)["runtime_image"], "/image 1.sif")
            shell = build_fsl_container_prepare_shell(backend=backend, container=container)
            self.assertIn("os.link(", shell)
            self.assertNotIn(".lock.d", shell)

    def test_build_fsl_container_prepare_shell_exports_apptainer_temp_and_cache(self) -> None:
        shell = build_fsl_container_prepare_shell(
            backend="apptainer",
            container=FslContainerSpec(
                enabled=True,
                backend="apptainer",
                image="docker://ghcr.io/example/fsl:6.0.7",
                pull_mode="if_missing",
                image_name="fsl-feat",
                image_root="$SCRATCH/containers/fsl",
            ),
        )

        self.assertIn('export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${SCRATCH}/apptainer-cache}"', shell)
        self.assertIn('export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${SLURM_TMPDIR:-$SCRATCH/apptainer-tmp}}"', shell)
        self.assertIn("os.link(", shell)
        self.assertNotIn("rm -rf", shell)
        self.assertIn('apptainer pull "$TMP_IMAGE" "$IMAGE_SOURCE"', shell)

    def test_infer_nvols_and_tr_reads_gzipped_nifti_header_without_fsl_or_nibabel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            nifti_path = Path(tmp_dir) / "demo_bold.nii.gz"
            _write_fake_nifti1_header(nifti_path, nvols=173, tr=1.0)

            with mock.patch.dict(sys.modules, {"nibabel": None}), mock.patch("shutil.which", return_value=None):
                nvols, tr = infer_nvols_and_tr(nifti_path)

        self.assertEqual(nvols, 173)
        self.assertEqual(tr, 1.0)

    def test_infer_nvols_and_tr_keeps_override_tr_when_header_tr_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            nifti_path = Path(tmp_dir) / "demo_bold.nii.gz"
            _write_fake_nifti1_header(nifti_path, nvols=200, tr=0.0)

            with mock.patch.dict(sys.modules, {"nibabel": None}), mock.patch("shutil.which", return_value=None):
                nvols, tr = infer_nvols_and_tr(nifti_path, override_tr=1.0)

        self.assertEqual(nvols, 200)
        self.assertEqual(tr, 1.0)

    def test_infer_nvols_and_tr_reads_repetition_time_from_related_json_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            nifti_path = (
                root
                / "derivatives"
                / "fmripost_aroma"
                / "sub-001"
                / "ses-01"
                / "func"
                / "sub-001_ses-01_task-rest_run-01_space-MNI152NLin6Asym_res-2_desc-nonaggrDenoised_bold.nii.gz"
            )
            nifti_path.parent.mkdir(parents=True, exist_ok=True)
            _write_fake_nifti1_header(nifti_path, nvols=180, tr=0.0)

            metadata_path = (
                root
                / "derivatives"
                / "upstream"
                / "sub-001"
                / "ses-01"
                / "func"
                / "sub-001_ses-01_task-rest_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.json"
            )
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path.write_text('{"RepetitionTime": 1.5}', encoding="utf-8")

            with mock.patch.dict(sys.modules, {"nibabel": None}), mock.patch("shutil.which", return_value=None):
                nvols, tr = infer_nvols_and_tr(
                    nifti_path,
                    metadata_search_roots=[root],
                )

        self.assertEqual(nvols, 180)
        self.assertEqual(tr, 1.5)


def _write_fake_nifti1_header(path: Path, *, nvols: int, tr: float) -> None:
    header = bytearray(348)
    header[123] = 8  # seconds
    header[344:348] = b"n+1\0"
    struct.pack_into("<I", header, 0, 348)
    struct.pack_into("<8h", header, 40, 4, 64, 64, 36, nvols, 1, 1, 1)
    struct.pack_into("<2h", header, 70, 16, 32)  # float32
    struct.pack_into("<8f", header, 76, 0.0, 2.0, 2.0, 2.0, tr, 0.0, 0.0, 0.0)
    with gzip.open(path, "wb") as handle:
        handle.write(header)
        handle.write(b"\0" * 16)


if __name__ == "__main__":
    unittest.main()
