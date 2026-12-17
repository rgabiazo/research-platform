"""Compare typed CV identities without changing the labels reported to users."""

from collections.abc import Sequence


_CV_PREFIXES = {"run": "run-", "session": "ses-", "subject": "sub-", "custom": ""}
SUPPORTED_MVPA_ROW_PREPARATION_CV_UNITS = frozenset(_CV_PREFIXES)


def validated_cv_unit(value: object) -> str:
    if not isinstance(value, str) or str(value) != value or value not in _CV_PREFIXES:
        supported = ", ".join(sorted(_CV_PREFIXES))
        raise ValueError(f"Unsupported cv_unit {value!r}. Use one of: {supported}.")
    return value


def entity_label(value: str, prefix: str) -> str:
    label = value.removeprefix(prefix)
    if label.startswith(prefix) or any(char.isspace() for char in label):
        return ""
    return label


def cv_identities(labels: Sequence[str], unit: str, *, field_name: str) -> set[str]:
    prefix = _CV_PREFIXES[unit]
    if not prefix:
        return set(labels)
    identities = {entity_label(label, prefix) for label in labels}
    if "" in identities or len(identities) != len(labels):
        raise ValueError(
            f"{field_name} must contain distinct {unit} labels. Use one spelling per unit "
            f"with no whitespace and at most one {prefix!r} prefix."
        )
    return identities
