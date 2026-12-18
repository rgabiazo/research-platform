"""Check package dependency direction and CLI-free reusable operations."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.util import resolve_name
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
NAMESPACE = "research_platform"
SIBLINGS = {
    "analysis": {"utils", "ml"},
    "bids": {"utils"},
    "core": {"utils", "hpc", "analysis", "neuro"},
    "hpc": {"utils"},
    "io": {"utils"},
    "ml": {"utils"},
    "neuro": {"utils", "bids", "analysis"},
    "utils": set(),
    "viz": {"utils"},
}
CLI_MODULES = {"cli", "entrypoint", "__main__"}
CORE_CONTRACTS = frozenset({
    "runtime_plan", "manifests", "bids_batches", "compute", "version", "container_runtime", "config_values",
})
CORE_LOWER_FILES = frozenset(
    f"core/{name}.py" for name in CORE_CONTRACTS | {"__init__", "config", "paths", "run_lifecycle"}
)

# Count each grant at its owning source file, including stable public contracts.
CONTRACT_IMPORTS = Counter({
    # Neuro renders and publishes controls using Core's checked preview, encoder
    # and lexical path key. These are intentional shared runtime contracts.
    ("neuro/_runtime_controls.py", "research_platform.core.runtime_plan.iter_runtime_preview_steps"): 1,
    ("neuro/_runtime_controls.py", "research_platform.core.runtime_plan.runtime_plan_bytes"): 1,
    ("neuro/_runtime_files.py", "research_platform.core.runtime_plan.runtime_path_key"): 1,
    # DeepPrep uses the standard-library-only configuration value resolver.
    ("neuro/deepprep/command.py", "research_platform.core.config_values.resolve_env_value"): 1,
    ("neuro/deepprep/adapter.py", "research_platform.core.config_values.resolve_env_value"): 1,
})

# Retire each temporary entry with the source change that removes the edge.
TEMPORARY_IMPORTS = Counter({
    # Tool commands and selection still use Core's container cache, execution
    # and runtime table contracts. Retire when their ownership is separated
    # without changing tool execution, batch selection or serialized plans.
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
    # Config discovery still computes workspace paths. Retire when discovery
    # takes resolved paths from the owning workspace operation.
    ("core/config.py", "research_platform.core.paths.dataset_path"): 1,
    ("core/config.py", "research_platform.core.paths.pipeline_path"): 1,
    ("core/config.py", "research_platform.core.paths.project_path"): 1,
    ("core/config.py", "research_platform.core.paths.resolve_path"): 1,
    ("core/config.py", "research_platform.core.paths.workspace_paths"): 1,
    # Configuration still validates tool-specific options through the registry.
    # Retire when registry selection and adapter validation move out of config.
    ("core/config.py", "research_platform.core.tool_adapters.load_bids_analysis_tool_adapter"): 1,
    ("core/config.py", "research_platform.core.tool_adapters.load_bids_tool_adapter"): 1,
    ("core/config.py", "research_platform.core.tool_adapters.validate_tool_options_shape"): 1,
    # The paths facade still delegates run identity validation to lifecycle.
    # Retire when callers obtain validated run paths directly from lifecycle.
    ("core/paths.py", "research_platform.core.run_lifecycle.resolved_run_path"): 1,
    # Lifecycle still uses HPC's durable attempt evidence. Retire when Core's
    # reservation operation consumes attempt evidence through its own boundary.
    ("core/run_lifecycle.py", "research_platform.hpc.attempts"): 1,
})

UNRESOLVED_IMPORT = "<unresolved dynamic import>"
CONFIGURED_ADAPTER_IMPORT = "<configured adapter import in _load_adapter>"
# A configured module name is deliberately resolved at runtime. The built-in
# registries are checked separately; no other unresolved call is allowed.
DYNAMIC_IMPORTS = Counter({("core/tool_adapters.py", CONFIGURED_ADAPTER_IMPORT): 1})
DYNAMIC_FUNCTIONS = {"importlib.import_module", "builtins.__import__", "importlib.__import__"}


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
    """Resolve statements and ordinary dynamic imports without loading packages."""
    package = ".".join(path.parts[3:-1])
    tree = ast.parse(source, filename=str(path))
    # Collect import-capable aliases across scopes conservatively. An unrelated
    # import under the same name cannot conceal an earlier dynamic import.
    aliases = defaultdict(set, {
        "__import__": {"builtins.__import__"}, "importlib": {"importlib"}, "builtins": {"builtins"},
    })
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(ImportName(path, node.lineno, alias.name) for alias in node.names)
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in {"builtins", "importlib"}:
                    aliases[alias.asname or root].add(alias.name if alias.asname else root)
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
            for alias in node.names:
                qualified = f"{base}.{alias.name}"
                if qualified in DYNAMIC_FUNCTIONS:
                    aliases[alias.asname or alias.name].add(qualified)

    configured_calls = {
        call for function in tree.body
        if isinstance(function, ast.FunctionDef) and function.name == "_load_adapter"
        for call in ast.walk(function) if isinstance(call, ast.Call)
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        names = _qualified_names(node.func, aliases) & DYNAMIC_FUNCTIONS
        if "importlib.__import__" in names:
            names.remove("importlib.__import__")
            names.add("builtins.__import__")
        for name in sorted(names):
            targets = _dynamic_targets(node, name, package)
            if targets is None:
                configured = (
                    path == _source_path("core/tool_adapters.py") and node in configured_calls
                    and ast.dump(node, include_attributes=False) == ast.dump(
                        ast.parse("import_module(module_name)", mode="eval").body, include_attributes=False
                    )
                    and name == "importlib.import_module"
                )
                targets = [CONFIGURED_ADAPTER_IMPORT if configured else UNRESOLVED_IMPORT]
            imports.extend(ImportName(path, node.lineno, target) for target in targets)
    return sorted(imports, key=lambda item: item.line)


def _qualified_names(node: ast.expr, aliases: dict[str, set[str]]) -> set[str]:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, set())
    if isinstance(node, ast.Attribute):
        return {f"{base}.{node.attr}" for base in _qualified_names(node.value, aliases)}
    return set()


def _call_arguments(call: ast.Call, parameters: tuple[str, ...]) -> dict[str, ast.expr] | None:
    if len(call.args) > len(parameters) or any(isinstance(arg, ast.Starred) for arg in call.args):
        return None
    arguments = dict(zip(parameters, call.args))
    for keyword in call.keywords:
        if keyword.arg not in parameters or keyword.arg in arguments:
            return None
        arguments[keyword.arg] = keyword.value
    return arguments


def _literal(node: ast.expr | None) -> object:
    return node.value if isinstance(node, ast.Constant) else None


def _dotted_name(value: str) -> bool:
    return all(part.isidentifier() for part in value.split("."))


def _dynamic_targets(call: ast.Call, function: str, caller_package: str) -> list[str] | None:
    import_module = function == "importlib.import_module"
    parameters = ("name", "package") if import_module else ("name", "globals", "locals", "fromlist", "level")
    arguments = _call_arguments(call, parameters)
    if arguments is None:
        return None
    name = _literal(arguments.get("name"))
    if not isinstance(name, str):
        return None
    package = caller_package
    symbols = []
    if import_module:
        if name.startswith("."):
            package_arg = arguments.get("package")
            if not isinstance(package_arg, ast.Name) or package_arg.id != "__package__":
                package = _literal(package_arg)
                if not isinstance(package, str) or not _dotted_name(package):
                    return None
    else:
        level = _literal(arguments.get("level", ast.Constant(0)))
        if type(level) is not int or not 0 <= level <= len(package.split(".")) or name.startswith("."):
            return None
        if level:
            context = arguments.get("globals")
            if context is not None and not (
                isinstance(context, ast.Call) and isinstance(context.func, ast.Name)
                and context.func.id == "globals" and not context.args and not context.keywords
            ):
                return None
            name = "." * level + name
        fromlist = arguments.get("fromlist", ast.Tuple(elts=[]))
        if isinstance(fromlist, ast.Constant) and fromlist.value is None:
            fromlist = ast.Tuple(elts=[])
        if not isinstance(fromlist, (ast.List, ast.Tuple)):
            return None
        for element in fromlist.elts:
            symbol = _literal(element)
            if not isinstance(symbol, str) or (symbol != "*" and not _dotted_name(symbol)):
                return None
            symbols.append(symbol)
    try:
        base = resolve_name(name, package)
    except (ImportError, ValueError):
        return None
    if not _dotted_name(base):
        return None
    return [f"{base}.{symbol}" for symbol in symbols] or [base]


def _core_lower_target(parts: list[str]) -> bool:
    """Parts after research_platform; only named lower contracts and Utils."""
    return parts[0] == "utils" or (
        parts[0] == "core" and len(parts) >= 2 and parts[1] in CORE_CONTRACTS
    )


def _forbidden_import(item: ImportName) -> str | None:
    parts = item.target.split(".")
    if item.target in {UNRESOLVED_IMPORT, CONFIGURED_ADAPTER_IMPORT}:
        return "dynamic import must resolve a literal module and imported names"
    if item.owner not in SIBLINGS:
        return "unknown source package owner"
    if item.caller == "core/config_values.py" and parts[0] not in sys.stdlib_module_names:
        return "Core configuration values may only depend on the standard library"
    if item.owner == "io" and parts[0] in {"polars", "pandas"}:
        if item.caller != f"io/dataframe/{parts[0]}_ops.py":
            return "IO must import each dataframe backend in its owning adapter"
    if parts[0] != NAMESPACE:
        if item.owner == "utils" and parts[0] not in sys.stdlib_module_names:
            return "Utils may only depend on the standard library and its own modules"
        if item.caller in CORE_LOWER_FILES and parts[0] not in sys.stdlib_module_names:
            return "Core lower modules may only depend on the standard library, lower contracts and Utils"
        return None
    if len(parts) == 1:
        return "import explicit names from the shared namespace"

    sibling = parts[1] != item.owner
    if parts[1] == "*" or (sibling and parts[-1] == "*"):
        return "wildcard imports cannot expose unknown names across package boundaries"
    if parts[1].startswith("_"):
        return "private shared namespace imports are forbidden"
    if parts[1] not in SIBLINGS:
        return "unknown research package"
    if sibling and any(part.startswith("_") for part in parts[2:]):
        return "private sibling imports are forbidden"
    if item.owner == "neuro" and parts[1] == "core":
        return "Neuro must not add dependencies on Core"
    if item.owner == "hpc" and sibling and parts[1] != "utils":
        return "HPC may only depend on Utils among sibling packages"
    if item.caller in CORE_LOWER_FILES:
        if not _core_lower_target(parts[1:]):
            return "Core lower modules may only depend on lower contracts and Utils"
    if sibling and parts[1] not in SIBLINGS[item.owner]:
        return f"{item.owner} may not depend on sibling package {parts[1]}"
    if CLI_MODULES.intersection(parts[2:]) and not (
        item.caller == "core/entrypoint.py" and parts[1:3] == ["core", "cli"]
    ):
        return "reusable modules may not depend on CLI modules"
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
    failures = _boundary_failures(imports, CONTRACT_IMPORTS + TEMPORARY_IMPORTS + DYNAMIC_IMPORTS)
    assert not failures, "\n".join(failures)


def _metadata_failures(owner: str, project: dict) -> list[str]:
    allowed = SIBLINGS[owner] | ({"core"} if owner == "neuro" else set())
    groups = [project.get("dependencies", []), *project.get("optional-dependencies", {}).values()]
    failures = []
    for requirement in (requirement for group in groups for requirement in group):
        match = re.match(r"[\w.-]+", requirement.lstrip())
        assert match, f"Invalid dependency: {requirement}"
        name = re.sub(r"[-_.]+", "-", match[0].lower())
        product = name.removeprefix("research-")
        if owner == "utils" or (name.startswith("research-") and product not in allowed):
            failures.append(f"research-{owner}: forbidden distribution dependency {requirement}")
    return failures


def test_distribution_dependency_boundaries() -> None:
    paths = sorted(REPO_ROOT.glob("packages/*/pyproject.toml"))
    assert {path.parent.name for path in paths} == {f"research-{owner}" for owner in SIBLINGS}
    failures = []
    for path in paths:
        project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
        assert project["name"] == path.parent.name
        failures.extend(_metadata_failures(path.parent.name.removeprefix("research-"), project))
    assert not failures, "\n".join(failures)


REGISTRY_NAMES = {"_BIDS_TOOL_REGISTRY", "_BIDS_ANALYSIS_TOOL_REGISTRY"}


def _registry_imports(path: Path, source: str) -> list[ImportName]:
    tree = ast.parse(source, filename=str(path))
    seen = set()
    imports = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name) or target.id not in REGISTRY_NAMES:
                continue
            label = f"{path}:{node.lineno}: {target.id}"
            assert target.id not in seen and isinstance(node.value, ast.Dict), label
            seen.add(target.id)
            keys = set()
            for key, value in zip(node.value.keys, node.value.values):
                tool, reference = _literal(key), _literal(value)
                assert isinstance(tool, str) and tool and tool not in keys, label
                keys.add(tool)
                assert isinstance(reference, str), label
                module, separator, attribute = reference.partition(":")
                assert (
                    separator and module.startswith(f"{NAMESPACE}.") and _dotted_name(module)
                    and attribute.isidentifier()
                ), f"{label}: invalid adapter reference {reference}"
                imports.append(ImportName(path, value.lineno, f"{module}.{attribute}"))
            assert keys, f"{label}: empty registry"
    assert seen == REGISTRY_NAMES, f"{path}: missing literal registry assignments {REGISTRY_NAMES - seen}"
    return imports


def test_registered_adapters_resolve_to_allowed_classes() -> None:
    path = _source_path("core/tool_adapters.py")
    imports = _registry_imports(path, (REPO_ROOT / path).read_text(encoding="utf-8"))
    failures = _boundary_failures(imports, Counter())
    assert not failures, "\n".join(failures)
    for entry in imports:
        module, attribute = entry.target.rsplit(".", 1)
        _, owner, *parts = module.split(".")
        source = REPO_ROOT / _source_path("/".join([owner, *parts]))
        candidates = [source.with_suffix(".py"), source / "__init__.py"]
        files = [candidate for candidate in candidates if candidate.is_file()]
        label = f"{entry.path}:{entry.line}: {entry.target}"
        assert len(files) == 1, f"{label}: adapter module does not resolve uniquely"
        tree = ast.parse(files[0].read_text(encoding="utf-8"), filename=str(files[0]))
        assert any(isinstance(node, ast.ClassDef) and node.name == attribute for node in tree.body), (
            f"{label}: adapter class is not defined in its module"
        )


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


def test_general_product_graph_through_statement_and_dynamic_imports() -> None:
    additional = {("core", "hpc"), ("core", "analysis"), ("core", "neuro"),
                  ("analysis", "ml"), ("neuro", "bids"), ("neuro", "analysis")}
    for owner in SIBLINGS:
        path = _source_path(f"{owner}/service.py")
        for sibling in SIBLINGS:
            target = f"{NAMESPACE}.{sibling}.service"
            allowed = owner == sibling or sibling == "utils" or (owner, sibling) in additional
            forms = (
                f"import {target} as service",
                f"from {NAMESPACE}.{sibling} import service",
                f"from ..{sibling} import service",
                f"import importlib as loader\nloader.import_module({target!r})",
                f"from importlib import import_module as load\nload('..{sibling}.service', __package__)",
                f"__import__({f'{NAMESPACE}.{sibling}'!r}, fromlist=['service'])",
            )
            for source in forms:
                imports = _imports(path, source)
                assert target in {item.target for item in imports}, source
                failures = _boundary_failures(imports, Counter())
                assert bool(failures) == (not allowed), (owner, source, failures)


@pytest.mark.parametrize(("caller", "source", "reason"), [
    ("utils/text.py", "import numpy", "standard library"),
    ("utils/text.py", "__import__('pandas')", "standard library"),
    ("io/readers/tabular.py", "importlib.import_module('polars')", "dataframe backend"),
    ("analysis/service.py", "from .. import nonexistent", "unknown research package"),
    ("core/service.py", "from .cli import main", "CLI modules"),
    ("core/service.py", "from .entrypoint import main", "CLI modules"),
    ("core/service.py", "from .__main__ import main", "CLI modules"),
    ("core/service.py", "from ..hpc import cli", "CLI modules"),
    ("neuro/service.py", "__import__('research_platform.bids', fromlist=['cli'])", "CLI modules"),
    ("neuro/service.py", "import builtins as b\nb.__import__('research_platform.core.config')", "Neuro"),
    ("hpc/service.py", "from builtins import __import__ as load\nload(name='..analysis', level=0)", "dynamic import"),
    ("hpc/service.py", "from importlib import import_module as load\nload(name='.events', package='research_platform.bids')", "HPC"),
    ("hpc/service.py", "__import__('core', globals(), locals(), ['runtime_plan'], 2)", "HPC"),
    ("hpc/service.py", "__import__(name='core', globals=globals(), level=2, fromlist=['*'])", "wildcard"),
    ("core/service.py", "importlib.import_module(name)", "dynamic import"),
    ("core/service.py", "importlib.import_module('.service', package=chosen_package)", "dynamic import"),
    ("core/service.py", "__import__('research_platform.core', fromlist=names)", "dynamic import"),
    ("core/service.py", "__import__('core', globals(), level=depth)", "dynamic import"),
    ("core/runtime_plan.py", "def delayed():\n    importlib.import_module('numpy')", "Core lower"),
    ("core/service.py", "__import__('core', globals(), level=1000000000000)", "dynamic import"),
    ("core/tool_adapters.py", "from importlib import import_module\nimport_module(module_name)", "dynamic import"),
])
def test_additional_forbidden_imports(caller: str, source: str, reason: str) -> None:
    path = _source_path(caller)
    failures = _boundary_failures(_imports(path, source), Counter())
    assert len(failures) == 1, failures
    assert failures[0].startswith(f"{path}:") and reason in failures[0]


def test_dynamic_calls_resolve_imported_symbols_at_call_location() -> None:
    path = _source_path("neuro/fsl/feat/runtime.py")
    source = (
        "from builtins import __import__ as load\n"
        "load(name='core.runtime_plan', globals=globals(), level=4,\n"
        "     fromlist=['runtime_plan_units', 'execute_runtime_plan'])\n"
        "importlib.import_module(name='....core.runtime_plan', package=__package__)\n"
    )
    assert _imports(path, source) == [
        ImportName(path, 1, "builtins.__import__"),
        ImportName(path, 2, "research_platform.core.runtime_plan.runtime_plan_units"),
        ImportName(path, 2, "research_platform.core.runtime_plan.execute_runtime_plan"),
        ImportName(path, 4, "research_platform.core.runtime_plan"),
    ]


def test_import_aliases_survive_unrelated_imports_in_another_scope() -> None:
    source = (
        "def first():\n"
        "    from importlib import import_module as load\n"
        "    load('research_platform.core.runtime_plan')\n"
        "def second():\n"
        "    from os import getcwd as load\n"
    )
    failures = _boundary_failures(_imports(_source_path("hpc/service.py"), source), Counter())
    assert len(failures) == 1 and ":3:" in failures[0] and "HPC" in failures[0]


def test_cli_adapter_and_rendered_commands() -> None:
    assert not _boundary_failures(_imports(_source_path("core/entrypoint.py"), "from .cli import main"), Counter())
    assert not _imports(_source_path("core/service.py"), "command = ['python', '-m', 'research_platform.core.cli']")


def test_configured_import_allowance_is_scoped_and_counted() -> None:
    path = _source_path("core/tool_adapters.py")
    source = "from importlib import import_module\ndef _load_adapter():\n    import_module(module_name)\n"
    assert not _boundary_failures(_imports(path, source), DYNAMIC_IMPORTS)
    assert "occurrence 2, allowed 1" in _boundary_failures(
        _imports(path, source + "    import_module(module_name)\n"), DYNAMIC_IMPORTS,
    )[0]
    assert "stale import exception" in _boundary_failures(
        _imports(path, source.replace("module_name", "'research_platform.neuro.adapter'")), DYNAMIC_IMPORTS,
    )[0]
    assert "dynamic import" in _boundary_failures(
        _imports(path, source + "    import_module(other_name)\n"), DYNAMIC_IMPORTS,
    )[0]


def test_metadata_checks_normalized_names_and_optional_dependencies() -> None:
    project = {"dependencies": ["research_utils>=1"], "optional-dependencies": {"analysis": ["Research.Bids>=1"]}}
    assert _metadata_failures("core", project) == ["research-core: forbidden distribution dependency Research.Bids>=1"]
    assert not _metadata_failures("neuro", project)
    assert _metadata_failures("utils", {"dependencies": ["numpy"]})


@pytest.mark.parametrize("reference", ["adapter_variable", "'missing:Class'", "'research_platform.neuro.adapter:missing.Class'"])
def test_builtin_registry_requires_literal_adapter_references(reference: str) -> None:
    source = (
        f"_BIDS_TOOL_REGISTRY = {{'tool': {reference}}}\n"
        "_BIDS_ANALYSIS_TOOL_REGISTRY = {'analysis': 'research_platform.neuro.adapter:Adapter'}\n"
    )
    with pytest.raises(AssertionError):
        _registry_imports(_source_path("core/tool_adapters.py"), source)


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


def _source_only_python(script: str, owners: tuple[str, ...], cwd: Path, *args: str) -> list[str]:
    roots = {owner: str(REPO_ROOT / f"packages/research-{owner}/src") for owner in owners}
    setup = """
import importlib, json, sys
from pathlib import Path
roots = {owner: Path(root).resolve() for owner, root in json.loads(sys.argv.pop(1)).items()}
sys.path[:0] = [str(root) for root in roots.values()]
"""
    verify_origins = """
namespace = sys.modules['research_platform']
assert {Path(p).resolve() for p in namespace.__path__} == {root / 'research_platform' for root in roots.values()}
loaded = sorted(name for name in sys.modules if name.startswith('research_platform.'))
for name in loaded:
    parts = name.split('.')
    assert parts[1] in roots, name
    assert not {'cli', 'entrypoint', '__main__'}.intersection(parts[2:]), name
    expected = roots[parts[1]].joinpath(*parts)
    module = sys.modules[name]
    if module.__spec__.origin is None:
        assert {Path(p).resolve() for p in module.__path__} == {expected}, name
    else:
        origin = Path(module.__spec__.origin).resolve()
        assert origin in {expected.with_suffix('.py'), expected / '__init__.py'}, (name, origin)
print(json.dumps(loaded))
"""
    result = subprocess.run(
        [sys.executable, "-ISB", "-c", setup + script + verify_origins, json.dumps(roots), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("module", ["core", *[f"core.{name}" for name in sorted(CORE_CONTRACTS)]])
def test_lower_core_initial_import_is_independent(module: str, tmp_path: Path) -> None:
    loaded = _source_only_python(
        "importlib.import_module(sys.argv[1])\n", ("core", "utils"), tmp_path, f"{NAMESPACE}.{module}",
    )
    unexpected = [
        name for name in loaded
        if name != f"{NAMESPACE}.core" and not _core_lower_target(name.split(".")[1:])
    ]
    assert not unexpected, f"Importing {module} loaded {unexpected}"
    if module == "core.config_values":
        assert loaded == [f"{NAMESPACE}.core", f"{NAMESPACE}.core.config_values"]


@pytest.mark.parametrize(("module", "exercise"), [
    ("config", "assert module.parse_yaml('enabled: true', resolve_env=False) == {'enabled': True}"),
    ("paths", "assert module.to_workspace_relative(Path.cwd() / 'example', Path.cwd()) == 'example'"),
    ("run_lifecycle", "assert module.validate_run_id('example-run') == 'example-run'"),
    ("_run_planning", "assert module._infer_slurm_required_executables(['python3', '-m', 'example']) == ['python3']"),
    ("remote_run", "assert module.planned_command_digest(Path.cwd(), Path.cwd(), {'hpc': {}}) is None"),
    ("statistics_planning", """
try:
    module.plan_configured_statistics(module.StatisticsRequest('example', 'invalid'), context={})
except module.RunLifecycleError as exc:
    assert 'Unsupported statistics planning mode' in str(exc)
else:
    raise AssertionError('Expected invalid planning mode rejection')
"""),
])
def test_core_application_modules_are_independent_of_cli(module: str, exercise: str, tmp_path: Path) -> None:
    loaded = _source_only_python(
        "module = importlib.import_module(sys.argv[1])\n" + exercise + "\n",
        ("core", "utils", "hpc"), tmp_path, f"{NAMESPACE}.core.{module}",
    )
    assert f"{NAMESPACE}.core.{module}" in loaded


def test_runtime_plan_decoder_loads_values_before_application_configuration(tmp_path: Path) -> None:
    plan = {
        "tool": "example", "output_root": "/example/output", "plan_path": "/example/plan.json",
        "command_script": "/example/run.sh", "steps": [], "units": [],
    }
    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps(plan), encoding="utf-8")
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"nested": [1e-400]}', encoding="utf-8")
    script = """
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
    _source_only_python(script, ("core", "utils", "hpc"), tmp_path, str(valid), str(invalid))
