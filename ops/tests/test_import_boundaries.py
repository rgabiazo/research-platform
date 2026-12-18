"""Check explicit imports between package owners and within Core's lower layer."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from importlib.util import resolve_name
import json
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
NAMESPACE = "research_platform"
CORE_CONTRACTS = frozenset({
    "runtime_plan", "manifests", "bids_batches", "compute", "version", "container_runtime", "config_values",
})
CORE_LOWER_FILES = frozenset(
    f"core/{name}.py" for name in CORE_CONTRACTS | {"__init__", "config", "paths", "run_lifecycle"}
)

# Each exception counts an imported name at its owning source file. Retire the
# entry with the source change that removes the dependency.
TEMPORARY_IMPORTS = Counter({
    # Neuro/Core: preview and control files share Core's checked runtime plan
    # operations until runtime contract ownership can be separated.
    ("neuro/_runtime_controls.py", "research_platform.core.runtime_plan.iter_runtime_preview_steps"): 1,
    ("neuro/_runtime_controls.py", "research_platform.core.runtime_plan.runtime_plan_bytes"): 1,
    ("neuro/_runtime_files.py", "research_platform.core.runtime_plan.runtime_path_key"): 1,
    # Neuro/Core: container cache, plan execution and runtime tables remain Core
    # contracts until their owners can be separated without changing tool execution.
    ("neuro/deepprep/command.py", "research_platform.core.container_runtime"): 1,
    ("neuro/deepprep/command.py", "research_platform.core.bids_batches.read_runtime_table"): 1,
    ("neuro/deepprep/command.py", "research_platform.core.runtime_plan.runtime_plan_units"): 1,
    ("neuro/deepprep/scope.py", "research_platform.core.bids_batches.COLUMNS"): 1,
    ("neuro/deepprep/scope.py", "research_platform.core.bids_batches.preprocessing_selection"): 1,
    ("neuro/deepprep/scope.py", "research_platform.core.runtime_plan.runtime_plan_unit_ids"): 1,
    ("neuro/fmripost_aroma/command.py", "research_platform.core.container_runtime"): 1,
    ("neuro/fmripost_aroma/command.py", "research_platform.core.runtime_plan.execute_runtime_plan"): 1,
    ("neuro/fmripost_aroma/command.py", "research_platform.core.runtime_plan.runtime_plan_units"): 1,
    ("neuro/fmripost_aroma/adapter.py", "research_platform.core.bids_batches.read_runtime_table"): 1,
    ("neuro/fmripost_aroma/adapter.py", "research_platform.core.bids_batches.select_preprocessing_rows"): 1,
    ("neuro/fmripost_aroma/selection.py", "research_platform.core.bids_batches"): 1,
    ("neuro/fsl/common.py", "research_platform.core.container_runtime"): 4,
    ("neuro/fsl/feat/runtime.py", "research_platform.core.bids_batches.read_runtime_table"): 1,
    ("neuro/fsl/feat/runtime.py", "research_platform.core.manifests.filter_manifest_rows"): 1,
    ("neuro/fsl/feat/runtime.py", "research_platform.core.manifests.normalize_filter_values"): 1,
    ("neuro/fsl/feat/runtime.py", "research_platform.core.runtime_plan.execute_runtime_plan"): 1,
    ("neuro/fsl/feat/runtime.py", "research_platform.core.runtime_plan.runtime_plan_units"): 1,
    ("neuro/fsl/feat/selection.py", "research_platform.core.manifests.normalize_filter_values"): 1,
    # Neuro/Core: remote input projection still uses the Core adapter registry.
    # Retire when the selection interface no longer depends on that registry.
    ("neuro/deepprep/selection.py", "research_platform.core.tool_adapters.project_remote_inputs"): 1,
    ("neuro/fmripost_aroma/selection.py", "research_platform.core.tool_adapters.project_remote_inputs"): 1,
    ("neuro/fsl/feat/selection.py", "research_platform.core.tool_adapters.project_remote_inputs"): 1,
    # Neuro/Core: DeepPrep uses the standalone value resolver until runtime
    # configuration can reach Neuro through its own contracts.
    ("neuro/deepprep/command.py", "research_platform.core.config_values.resolve_env_value"): 1,
    ("neuro/deepprep/adapter.py", "research_platform.core.config_values.resolve_env_value"): 1,
    # Core: config discovery, workspace paths and run custody still couple
    # application and infrastructure. Retire each edge as ownership separates.
    ("core/config.py", "research_platform.core.paths.dataset_path"): 1,
    ("core/config.py", "research_platform.core.paths.pipeline_path"): 1,
    ("core/config.py", "research_platform.core.paths.project_path"): 1,
    ("core/config.py", "research_platform.core.paths.resolve_path"): 1,
    ("core/config.py", "research_platform.core.paths.workspace_paths"): 1,
    ("core/config.py", "research_platform.core.tool_adapters.load_bids_analysis_tool_adapter"): 1,
    ("core/config.py", "research_platform.core.tool_adapters.load_bids_tool_adapter"): 1,
    ("core/config.py", "research_platform.core.tool_adapters.validate_tool_options_shape"): 1,
    ("core/paths.py", "research_platform.core.run_lifecycle.resolved_run_path"): 1,
    ("core/run_lifecycle.py", "research_platform.hpc.attempts"): 1,
})


@dataclass(frozen=True)
class ImportName:
    path: Path
    line: int
    target: str

    @property
    def owner(self) -> str:
        return self.path.parts[1].removeprefix("research-")

    @property
    def caller(self) -> str:
        return Path(*self.path.parts[4:]).as_posix()


def _imports(path: Path, source: str) -> list[ImportName]:
    """Resolve absolute and relative AST imports without loading any packages."""
    package = ".".join(path.parts[3:-1])
    imports = []
    for node in ast.walk(ast.parse(source, filename=str(path))):
        if isinstance(node, ast.Import):
            imports.extend(ImportName(path, node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                try:
                    base = resolve_name("." * node.level + base, package)
                except ImportError as exc:
                    raise AssertionError(f"{path}:{node.lineno}: {exc}") from exc
            imports.extend(
                ImportName(path, node.lineno, f"{base}.{alias.name}") for alias in node.names
            )
    return sorted(imports, key=lambda item: item.line)


def _core_lower_target(parts: list[str]) -> bool:
    """Parts after research_platform; only named lower contracts and Utils."""
    return parts[0] == "utils" or (
        parts[0] == "core" and len(parts) >= 2 and parts[1] in CORE_CONTRACTS
    )


def _forbidden_import(item: ImportName) -> str | None:
    parts = item.target.split(".")
    if item.caller == "core/config_values.py" and parts[0] not in sys.stdlib_module_names:
        return "Core configuration values may only depend on the standard library"
    if item.owner == "io" and parts[0] in {"polars", "pandas"}:
        if item.caller != f"io/dataframe/{parts[0]}_ops.py":
            return "IO must import each dataframe backend in its owning adapter"
    if parts[0] != NAMESPACE:
        return None
    if len(parts) == 1:
        return "import explicit names from the shared namespace"

    sibling = parts[1] != item.owner
    if parts[1] == "*" or (sibling and parts[-1] == "*"):
        return "wildcard imports cannot expose unknown names across package boundaries"
    if parts[1].startswith("_"):
        return "private shared namespace imports are forbidden"
    if sibling and any(part.startswith("_") for part in parts[2:]):
        return "private sibling imports are forbidden"
    if item.owner == "neuro" and parts[1] == "core":
        return "Neuro must not add dependencies on Core"
    if item.owner == "hpc" and sibling and parts[1] != "utils":
        return "HPC may only depend on Utils among sibling packages"
    if item.caller in CORE_LOWER_FILES:
        if not _core_lower_target(parts[1:]):
            return "Core lower modules may only depend on lower contracts and Utils"
    return None


def _boundary_failures(
    imports: list[ImportName], exceptions: Counter[tuple[str, str]],
) -> list[str]:
    failures = []
    observed: Counter[tuple[str, str]] = Counter()
    for item in imports:
        reason = _forbidden_import(item)
        if reason is None:
            continue
        key = (item.caller, item.target)
        observed[key] += 1
        if observed[key] > exceptions[key]:
            failures.append(
                f"{item.path}:{item.line}: {item.target}: {reason} "
                f"(occurrence {observed[key]}, allowed {exceptions[key]})"
            )
    for (caller, target), count in sorted((exceptions - observed).items()):
        failures.append(
            f"{caller}: stale import exception for {target} "
            f"({count} unused of {exceptions[caller, target]}); remove the unused allowance"
        )
    return failures


def test_package_import_boundaries() -> None:
    imports = []
    for path in sorted(REPO_ROOT.glob("packages/*/src/**/*.py")):
        imports.extend(_imports(path.relative_to(REPO_ROOT), path.read_text(encoding="utf-8")))
    assert imports, "No package source imports found"
    failures = _boundary_failures(imports, TEMPORARY_IMPORTS)
    assert not failures, "\n".join(failures)


def _source_path(caller: str) -> Path:
    owner = caller.split("/", 1)[0]
    return Path(f"packages/research-{owner}/src/research_platform") / caller


def test_resolves_every_imported_name_with_statement_location() -> None:
    path = _source_path("neuro/fsl/feat/runtime.py")
    source = (
        "import research_platform.core.manifests as m, sys\n"
        "from ....core.runtime_plan import _checked_step as check, runtime_plan_units\n"
        "from .... import core as c\n"
        "if TYPE_CHECKING:\n"
        "    from research_platform.utils import _version as v\n"
        "def delayed():\n"
        "    from ....core import *\n"
    )
    assert _imports(path, source) == [
        ImportName(path, 1, "research_platform.core.manifests"),
        ImportName(path, 1, "sys"),
        ImportName(path, 2, "research_platform.core.runtime_plan._checked_step"),
        ImportName(path, 2, "research_platform.core.runtime_plan.runtime_plan_units"),
        ImportName(path, 3, "research_platform.core"),
        ImportName(path, 5, "research_platform.utils._version"),
        ImportName(path, 7, "research_platform.core.*"),
    ]


@pytest.mark.parametrize(("caller", "source", "reason"), [
    ("neuro/command.py", "from ..core import runtime_plan", "Neuro"),
    ("neuro/command.py", "from research_platform import core as c", "Neuro"),
    ("neuro/command.py", "import research_platform.core as c", "Neuro"),
    ("neuro/command.py", "from ..core.runtime_plan import _checked_step", "private sibling"),
    ("analysis/cli.py", "import research_platform.utils._version as v", "private sibling"),
    ("ml/train.py", "from ..io.dataframe._paths import infer_format", "private sibling"),
    ("bids/events/selection.py", "from ...utils.text import _hidden as h", "private sibling"),
    ("bids/events/selection.py", "from ...utils import *", "wildcard"),
    ("hpc/remote.py", "import research_platform as rp", "shared namespace"),
    ("analysis/cli.py", "from research_platform import *", "wildcard"),
    ("analysis/cli.py", "from research_platform import _hidden", "private shared namespace"),
    ("hpc/remote.py", "from .. import analysis", "HPC"),
    ("hpc/remote.py", "import research_platform.bids", "HPC"),
    ("io/dataframe/pandas_ops.py", "import polars.selectors as ps", "dataframe backend"),
    ("io/dataframe/polars_ops.py", "from pandas.api import types", "dataframe backend"),
    ("io/dataframe/_preview.py", "def preview():\n    import polars as pl", "dataframe backend"),
    ("io/dataframe/_preview.py", "import pandas as pd", "dataframe backend"),
    ("io/readers/tabular.py", "if TYPE_CHECKING:\n    import pandas as pd", "dataframe backend"),
    ("core/__init__.py", "from . import cli", "Core lower"),
    ("core/compute.py", "from .runtime_runner import run", "Core lower"),
    ("core/runtime_plan.py", "from . import *", "Core lower"),
    ("core/runtime_plan.py", "import research_platform.core as c", "Core lower"),
    ("core/manifests.py", "from ..hpc import attempts", "Core lower"),
    ("core/config.py", "from .paths import unexpected", "Core lower"),
    ("core/paths.py", "from .config import resolve_env_value", "Core lower"),
    ("core/run_lifecycle.py", "from ..neuro import roi", "Core lower"),
    ("core/container_runtime.py", "from .config import resolve_env_value", "Core lower"),
    ("core/version.py", "from . import cli", "Core lower"),
    ("core/bids_batches.py", "from . import tool_adapters", "Core lower"),
    ("core/config_values.py", "from .runtime_plan import load_runtime_plan", "standard library"),
    ("core/config_values.py", "from ..utils import text", "standard library"),
    ("core/config_values.py", "import polars", "standard library"),
    ("neuro/command.py", "from ..core.config_values import resolve_env_value", "Neuro"),
])
def test_forbidden_imports(caller: str, source: str, reason: str) -> None:
    path = _source_path(caller)
    failures = _boundary_failures(_imports(path, source), Counter())
    assert len(failures) == 1
    assert failures[0].startswith(f"{path}:")
    assert reason in failures[0]


@pytest.mark.parametrize(("caller", "source"), [
    ("analysis/cli.py", "from ._numeric import integer_weights as weights"),
    ("neuro/fsl/feat/runtime.py", "from ... import _bold"),
    ("neuro/command.py", "from research_platform.bids import events"),
    ("hpc/remote.py", "from ..utils.fileio import write_text_atomic"),
    ("hpc/remote.py", "from research_platform import utils as u"),
    ("io/dataframe/polars_ops.py", "import polars.selectors as ps"),
    ("io/dataframe/pandas_ops.py", "from pandas.api import types"),
    ("io/dataframe/_preview.py", "from .polars_ops import _format_polars"),
    ("core/bids_batches.py", "from . import manifests"),
    ("core/manifests.py", "from .compute import _positive_int"),
    ("core/runtime_plan.py", "from ..utils import text"),
    ("core/runtime_plan.py", "from .config_values import _configuration_float"),
    ("core/config_values.py", "import math"),
    ("core/cli.py", "from ..hpc import attempts"),
])
def test_allowed_imports(caller: str, source: str) -> None:
    assert not _boundary_failures(_imports(_source_path(caller), source), Counter())


def test_exceptions_count_aliases_and_report_new_and_stale_imports() -> None:
    caller = "neuro/fsl/common.py"
    path = _source_path(caller)
    target = "research_platform.core.container_runtime"
    exceptions = Counter({(caller, target): 2})
    source = "from research_platform.core import container_runtime as cache\n"
    assert not _boundary_failures(_imports(path, source * 2), exceptions)
    assert _boundary_failures(_imports(path, source * 3), exceptions) == [
        f"{path}:3: {target}: Neuro must not add dependencies on Core (occurrence 3, allowed 2)",
    ]
    assert _boundary_failures(_imports(path, source), exceptions) == [
        f"{caller}: stale import exception for {target} (1 unused of 2); remove the unused allowance",
    ]
    combined = "from research_platform.core import container_runtime as a, container_runtime as b\n"
    assert not _boundary_failures(_imports(path, combined), exceptions)
    changed = source + "from research_platform.core import config\n"
    failures = _boundary_failures(_imports(path, changed), exceptions)
    assert f"{path}:2: research_platform.core.config" in failures[0]
    assert "stale import exception" in failures[1]


@pytest.mark.parametrize("module", ["core", *[f"core.{name}" for name in sorted(CORE_CONTRACTS)]])
def test_lower_core_initial_import_is_independent(module: str) -> None:
    src_paths = [str(path) for path in sorted(REPO_ROOT.glob("packages/*/src"))]
    script = (
        "import importlib, json, sys\n"
        "sys.path[:0] = sys.argv[2:]\n"
        "importlib.import_module(sys.argv[1])\n"
        "print(json.dumps(sorted(n for n in sys.modules if n.startswith('research_platform.'))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-ISB", "-c", script, f"{NAMESPACE}.{module}", *src_paths],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    loaded = json.loads(result.stdout)
    unexpected = [
        name for name in loaded
        if name != f"{NAMESPACE}.core" and not _core_lower_target(name.split(".")[1:])
    ]
    assert not unexpected, f"Importing {module} loaded {unexpected}"
    if module == "core.config_values":
        assert loaded == [f"{NAMESPACE}.core", f"{NAMESPACE}.core.config_values"]


def test_runtime_plan_decoder_loads_values_before_application_configuration(tmp_path: Path) -> None:
    plan = {
        "tool": "example", "output_root": "/example/output", "plan_path": "/example/plan.json",
        "command_script": "/example/run.sh", "steps": [], "units": [],
    }
    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps(plan), encoding="utf-8")
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"nested": [1e-400]}', encoding="utf-8")
    src_paths = [str(path) for path in sorted(REPO_ROOT.glob("packages/*/src"))]
    script = """
import sys
sys.path[:0] = sys.argv[3:]
from research_platform.core import runtime_plan

assert runtime_plan.load_runtime_plan(sys.argv[1])["tool"] == "example"
try:
    runtime_plan.load_runtime_plan(sys.argv[2])
except ValueError as exc:
    cause_type = type(exc.__cause__)
else:
    raise AssertionError("Expected invalid plan rejection")

from research_platform.core import config_values
assert cause_type is config_values.ConfigurationParseError
loaded = {name for name in sys.modules if name.startswith("research_platform.")}
assert loaded == {"research_platform.core", "research_platform.core.runtime_plan",
                  "research_platform.core.config_values"}, loaded

from research_platform.core import config
for name in ("ConfigurationParseError", "resolve_env_value", "_ENV_PATTERN", "_resolve_env",
             "_configuration_float", "_unique_json_mapping"):
    assert getattr(config, name) is getattr(config_values, name), name
"""
    result = subprocess.run(
        [sys.executable, "-ISB", "-c", script, str(valid), str(invalid), *src_paths],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
