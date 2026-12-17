from pathlib import Path
import shlex
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from research_platform.core import container_runtime as cache


class CacheCommandTests(unittest.TestCase):
    def test_publish_only_after_regular_file_checks(self):
        for backend in ("apptainer", "singularity"):
            path = "${ROOT:-$SCRATCH/cache dir}/one 'image' #1.sif"
            lines = cache.prepare_image(backend, path, "docker://example/image:v1")
            self.assertIn("${SCRATCH:?Empty cache variable}", lines[0])
            self.assertEqual(shlex.split(lines[1]), ["RUNTIME_IMAGE=" + path])
            script = "\n".join(lines)
            cursor = 0
            for guard in ('-L "$destination"', '-f "$destination"', '-s "$destination"', 'exit 0', 'exit 1',
                          "mktemp -d", backend + ' pull "$TMP_IMAGE" "$IMAGE_SOURCE"',
                          '-L "$TMP_IMAGE"', '-f "$TMP_IMAGE"', '-s "$TMP_IMAGE"', 'os.link('):
                cursor = script.index(guard, cursor) + len(guard)
            self.assertIn('rm -f -- "$TMP_IMAGE"; rmdir -- "$stage"', script)
            self.assertIn('follow_symlinks=False', script)
            for unsafe in ("mv ", "rm -rf", ".lock.d", "while ", 'rm -f "$RUNTIME_IMAGE"', ".tmp."):
                self.assertNotIn(unsafe, script)

    def test_only_simple_site_variables_in_shell_settings(self):
        for value in ("$SCRATCH/cache", "${ROOT}/images", "${KEY:-$SCRATCH/site}", "/cache/a #b \"c\""):
            self.assertEqual(shlex.split(cache.shell_setting(value)), [value])
        for value in ("$(command)", "`command`", "${key:-$(command)}", "$((2))", "${key[0]}", "x\ny"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cache.shell_setting(value)

    def test_image_override_cannot_redefine_the_configured_cache_root(self):
        for root in ("${RUNTIME_IMAGE:-$IMG}", "${RUNTIME_IMAGE:-${IMG}}"):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "RUNTIME_IMAGE"):
                cache.prepare_image(
                    "apptainer", "$ALSO/base.sif", "docker://demo:2",
                    configured_image=f"{root}/base.sif", source_changed=True,
                )

    def test_site_variables_cannot_use_staging_names_even_in_defaults(self):
        for value, name in (
            ("$RUNTIME_IMAGE/cache", "RUNTIME_IMAGE"),
            ("${CONFIGURED_IMAGE}/framework", "CONFIGURED_IMAGE"),
            ("docker://demo:${VERSION:-$NEXTFLOW_JAR}", "NEXTFLOW_JAR"),
            ("https://example.invalid/${JAR:-${IMAGE_SOURCE}}", "IMAGE_SOURCE"),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, name):
                cache.shell_setting(value)
        for value in ("$RUNTIME_IMAGE_DIR", "${SITE:-${NEXTFLOW_JAR_DIR}}", "/cache/IMAGE_SOURCE"):
            self.assertEqual(shlex.split(cache.shell_setting(value)), [value])

    def test_cache_paths_are_files_and_reject_parent_traversal(self):
        for path in ("/", ".", "dir/.", "dir/", "dir/../f", "docker://demo/image", "${ROOT:-../cache}/f"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                cache.prepare_image("apptainer", path, "docker://demo/image")
        with self.assertRaises(ValueError):
            cache.cache_path("docker://", "image.sif")
