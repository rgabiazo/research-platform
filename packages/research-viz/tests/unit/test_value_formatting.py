from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from research_platform.viz import (
    ReportSpec,
    VisualizationOutputSpec,
    build_point_interval_plot_spec,
    build_table_section,
    build_visual_layout_qc_rows,
    plan_tabular_association_visualization_handoff,
    plan_visualization_outputs,
    render_point_interval_svg,
)


@dataclass(frozen=True)
class SourceDetail:
    path: Path
    values: tuple[object, ...]


def test_report_previews_preserve_value_formats_and_json_types(tmp_path: Path) -> None:
    detail = SourceDetail(Path("source.tsv"), (None, False, float("inf")))
    row = {
        "identifier": '001|<effect>\t"a"',
        "count": 2,
        "p_value": 0.0000123456789,
        "included": True,
        "missing": None,
        "estimate": float("nan"),
        "lower": -float("inf"),
        "detail": {7: detail},
    }
    report = ReportSpec(sections=(build_table_section(columns=tuple(row)),))
    root = tmp_path / "out"
    plan = plan_visualization_outputs(
        [row],
        output_spec=VisualizationOutputSpec(
            output_root=root,
            report_markdown_path="report.md",
            report_html_path="report.html",
            report_text_path="report.txt",
        ),
        report_spec=report,
    )

    assert plan.status == "ok"
    assert plan.output_written is False
    assert not root.exists()
    payload = json.loads(json.dumps(plan.to_dict(), allow_nan=False))
    expected_row = {
        **row,
        "estimate": "nan",
        "lower": "-inf",
        "detail": {"7": {"path": "source.tsv", "values": [None, False, "inf"]}},
    }
    assert payload["source_rows_preview"] == [expected_row]
    assert payload["source_rows_preview"][0]["included"] is True
    nested = '{"7":{"path":"source.tsv","values":[null,false,"inf"]}}'
    assert (
        '| 001\\|<effect> "a" | 2 | 1.23456789e-05 | true |  | nan | -inf | '
        + nested + " |"
    ) in plan.report_previews["report_markdown"]
    assert (
        '<td>001|&lt;effect&gt; "a"</td><td>2</td><td>1.23456789e-05</td>'
        '<td>true</td><td></td><td>nan</td><td>-inf</td><td>' + nested + "</td>"
    ) in plan.report_previews["report_html"]
    assert (
        '001|<effect> "a"\t2\t1.23456789e-05\ttrue\t\tnan\t-inf\t' + nested
    ) in plan.report_previews["report_text"]


def test_plot_uses_finite_numbers_and_escapes_display_values() -> None:
    rows = [
        {"label": '<a&"b">\n001', "estimate": 0, "display": False},
        {"label": "numeric text", "estimate": " 1.25 ", "display": 0.0000123456789},
        {"label": "boolean", "estimate": True},
        {"label": "missing", "estimate": None},
        {"label": "not a number", "estimate": float("nan")},
        {"label": "infinite", "estimate": float("inf")},
    ]
    spec = build_point_interval_plot_spec(
        label_column="label", estimate_column="estimate", data_label_column="display"
    )
    svg = render_point_interval_svg(rows, spec)
    assert svg.count('<circle class="rp-point"') == 2
    assert "&lt;a&amp;&quot;b&quot;&gt; 001" in svg
    assert ">false</text>" in svg
    assert ">1.23456789e-05</text>" in svg
    qc_rows = build_visual_layout_qc_rows(rows, spec)
    assert {
        row.row_index: row.value
        for row in qc_rows
        if row.check_id == "non_finite_plot_value"
    } == {2: "true", 3: "", 4: "nan", 5: "inf"}


def test_association_handoff_keeps_identifiers_and_statistical_values() -> None:
    plan = plan_tabular_association_visualization_handoff(
        [
            {
                "workflow_id": "workflow-alpha",
                "result_row_id": "001",
                "label": "result\t<effect>",
                "statistic_value": 0.125,
                "p_value": 0.0000123456789,
                "q_value": "0.0400",
            }
        ],
        provenance_rows=[{"key": "note", "value": "a\tb\nc"}],
    )
    payload = json.loads(json.dumps(plan.to_dict(), allow_nan=False))
    row = payload["association_dataset_rows"][0]
    assert row["dataset_row_id"] == "001"
    assert row["label"] == "result <effect>"
    assert row["estimate"] == 0.125
    assert row["p_value"] == 0.0000123456789
    assert row["q_value"] == "0.0400"
    tsv = plan.association_dataset_rows[0].to_tsv_row()
    assert tsv["dataset_row_id"] == "001"
    assert tsv["p_value"] == "1.23456789e-05"
    assert tsv["q_value"] == "0.0400"
    assert tsv["lower"] == ""
    assert tsv["has_interval"] == "false"
    note = next(row for row in plan.provenance_table_rows if row.key == "note")
    assert note.to_tsv_row()["value"] == "a\tb\nc"
    assert payload["output_written"] is False
    assert payload["output_paths_written"] == []
