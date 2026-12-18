"""One-shot execution and product receipts for reviewed BIDS plans."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys

from .run_lifecycle import path_entry_exists, publish_exclusive
from .runtime_plan import _execute_steps
from .runtime_review import Review, _check_directory, _read, _same, product_paths, require_absent


def _encode(record: dict) -> bytes:
    return (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()


def _publish(path: Path, data: bytes) -> None:
    _check_directory(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    publish_exclusive(path, data)
    _same(_read(path), data, str(path))


def _observe(paths: list[Path]) -> dict:
    observed = {}
    parents = set()
    for path in paths:
        if path.parent not in parents:
            _check_directory(path.parent)
            parents.add(path.parent)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
            raise ValueError(f"Expected a nonempty regular file without links: {path}")
        observed[str(path)] = {
            "device": info.st_dev, "inode": info.st_ino, "size": info.st_size,
            "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns,
        }
    return observed


def _identity(review: Review) -> dict:
    return {
        "schema": "bids-runtime-v1", "plan_sha256": review.plan_sha256,
        "review_sha256": sha256(review.record()).hexdigest(),
    }


def _marker(review: Review) -> Path:
    if review.unit:
        return Path(review.unit["marker_path"])
    return review.run.markers / "_container-ready.txt"


def _attempt(marker: Path) -> Path:
    return marker.with_suffix(".attempt.json")


def _claim(review: Review, token: str) -> bytes:
    return _encode({
        **_identity(review), "marker": _marker(review).name, "outcome": "started",
        "token_sha256": sha256(token.encode()).hexdigest(),
    })


def _receipt(review: Review, prep: str | None = None, *, token: str | None = None, observed=None) -> str:
    """A successful process reveals the token matching its exclusive attempt."""
    marker = _marker(review)
    publish = token is not None
    if not publish:
        original = _read(marker)
        token = json.loads(original)["token"]
    _same(_read(_attempt(marker)), _claim(review, token), f"attempt for {marker}")
    record = {**_identity(review), "token": token, "outcome": "success"}
    if review.unit:
        steps = review.unit["steps"]
        current = [_observe(product_paths(step)) for step in steps]
        if publish:
            _same(current, observed, "products after execution")
        record.update(unit_id=review.unit["unit_id"], step_count=len(steps), products=current, prep_sha256=prep)
    else:
        image = review.image()
        current = _observe([image]) if image else {}
        if observed:
            _same(current, observed, "cached image")
        record.update(image=current, step_count=int(bool(review.plan.get("container_prep"))))
    data = _encode(record)
    if publish:
        _publish(marker, data)
    else:
        _same(original, data, f"receipt or products for {marker}")
    return sha256(data).hexdigest()


def _started(review: Review) -> bool:
    marker = _marker(review)
    if path_entry_exists(_attempt(marker)):
        if not path_entry_exists(marker):
            raise ValueError(f"Unfinished attempt for {marker}. Reconcile it before planning again.")
        return True
    require_absent(marker)
    return False


def _dispatch(selected: Review, prep: str | None = None) -> tuple[int, str | None]:
    # Preparation is shared, but an implicit pull still rechecks just the selected unit.
    review = selected if prep is not None else replace(selected, unit=None)
    marker = _marker(review)
    if _started(review):
        return 0, _receipt(review, prep)

    token = os.urandom(24).hex()
    claim = _claim(review, token)
    observed = []
    before_later_step = after_step = None
    if review.unit:
        steps = review.unit["steps"]
        preparation = replace(review, unit=None)

        def check_step(step):
            _same(_receipt(preparation), prep, "preparation")
            for path in product_paths(step):
                require_absent(path)

        def before_later_step(step):
            review.check(step)
            _same(_read(_attempt(marker)), claim, "active unit attempt")
            # The last child may also have modified a previous child's files.
            for previous, original in zip(steps, observed[:-1]):
                _same(_observe(product_paths(previous)), original, "earlier step products")
            check_step(step)

        def after_step(step):
            observed.append(_observe(product_paths(step)))

        check_step(steps[0])
    else:
        command = review.plan.get("container_prep")
        steps = [command] if command else []
        image = review.image()
        if image:
            _check_directory(image.parent)
            if not steps or path_entry_exists(image):
                observed = _observe([image])

    _publish(_attempt(marker), claim)
    if steps:
        code = _execute_steps(steps, cwd=review.run.workspace, before_later_step=before_later_step, after_step=after_step)
        if code:
            print(f"Attempt failed for {marker}. Preserve the run, reconcile it and use a fresh run ID.", file=sys.stderr)
            return code, None
        selected.check()
    if review.unit:
        _same(_receipt(preparation), prep, "preparation")
    return 0, _receipt(review, prep, token=token, observed=observed)


def _verified_units(review: Review, prep: str, *, partial: bool) -> dict[str, str]:
    units = {}
    names = {_marker(review).name, _attempt(_marker(review)).name}
    for unit in review.plan["units"]:
        selected = replace(review, unit=unit)
        if partial and not _started(selected):
            continue
        marker = _marker(selected)
        names.update((marker.name, _attempt(marker).name))
        units[unit["unit_id"]] = _receipt(selected, prep)
    _same({p.name for p in review.run.markers.iterdir()}, names, "runtime marker inventory")
    return units


def verify_completion(review: Review, *, publish: bool = False) -> None:
    """Verify the entire execution, optionally publishing the missing final marker."""
    review = replace(review, unit=None)
    review.check()
    prep = _receipt(review)
    units = _verified_units(review, prep, partial=False)
    data = _encode({
        **_identity(review), "outcome": "success", "prep_sha256": prep, "units": units,
        "unit_count": len(units), "step_count": len(review.plan["steps"]),
    })
    final = review.run.completion
    if publish and not path_entry_exists(final):
        _publish(final, data)
    else:
        _same(_read(final), data, "completion receipt")


def execute(review: Review, *, prepare_only: bool, aggregate_only: bool) -> int:
    run = review.run
    if aggregate_only or run.local_state == "succeeded" or path_entry_exists(run.completion):
        verify_completion(review, publish=aggregate_only)
        return 0

    preparation = replace(review, unit=None)
    ready = _started(preparation)
    if not ready and run.markers.exists() and any(run.markers.iterdir()):
        raise ValueError("Missing preparation evidence for an existing run.")
    units = [] if prepare_only else ([review.unit] if review.unit else review.plan["units"])
    if ready and not prepare_only and review.unit is None:
        completed = _verified_units(review, _receipt(preparation), partial=True)
        units = [unit for unit in units if unit["unit_id"] not in completed]
    for unit in units:
        if not _started(replace(review, unit=unit)):
            for step in unit["steps"]:
                for path in product_paths(step):
                    require_absent(path)
    code, prep = _dispatch(review)
    if code or prepare_only:
        return code
    for unit in units:
        selected = replace(review, unit=unit)
        if review.unit is None:
            selected.check()
        code, _ = _dispatch(selected, prep)
        if code:
            return code
    if review.unit is None:
        verify_completion(review, publish=True)
    return 0
