from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.neuro.fsl.feat_design import (
    FslEvTitle,
    map_contrast_names_to_cope_numbers,
    parse_fsl_design_ev_titles,
    parse_fsl_design_contrast_file,
    parse_fsl_design_contrast_names,
    parse_fsl_design_file,
    resolve_contrast_aliases_to_cope_numbers,
    map_conditions_to_pe_numbers,
    map_ev_titles_to_pe_numbers,
)


@dataclass(frozen=True)
class ConditionLike:
    id: str
    aliases: tuple[str, ...] = ()
    fields: Mapping[str, Any] = field(default_factory=dict)


class FslFeatDesignTests(unittest.TestCase):
    def test_sparse_width_must_account_for_every_extra_column(self):
        titles = "set fmri(evtitle1) X\nset fmri(evtitle3) Z\nset fmri(deriv_yn1) 0\nset fmri(deriv_yn3) 0"
        for original in ("", "set fmri(evs_orig) 3\n"):
            text = original + "set fmri(evs_real) 4\n" + titles
            invalid = parse_fsl_design_ev_titles(text)
            with self.subTest(original=original):
                self.assertFalse(invalid.valid)
                self.assertFalse(map_ev_titles_to_pe_numbers(invalid.ev_titles[-1:]).valid)
            valid = parse_fsl_design_ev_titles(text + "\nset fmri(deriv_yn2) 1")
            self.assertEqual(valid.status, "warning")
            self.assertEqual(map_ev_titles_to_pe_numbers(valid.ev_titles[-1:]).mappings[0].pe_number, 4)

    def test_hash_in_a_title_is_not_an_inline_comment(self):
        for parse, key, rows, name in (
            (parse_fsl_design_ev_titles, "evtitle", "ev_titles", "ev_title"),
            (parse_fsl_design_contrast_names, "conname_real.", "contrasts", "contrast_name"),
        ):
            for value in ('Rain#2', '"Rain#2"', '"Rain #2"'):
                with self.subTest(key=key, value=value):
                    result = parse(f"set fmri({key}1) {value} # note")
                    self.assertTrue(result.valid)
                    self.assertEqual(getattr(getattr(result, rows)[0], name), value.strip('"'))

    def test_inconsistent_parsed_and_mapped_evidence_is_never_missing(self):
        evs = parse_fsl_design_ev_titles("set fmri(evtitle1) X\nset fmri(deriv_yn1) 1\nset fmri(evtitle2) Y")
        contrasts = parse_fsl_design_contrast_names("set fmri(conname_real.1) X\nset fmri(conname_real.2) Y")
        for source, resolve, field, ordinal, rows, mapped, contradictions in (
            (evs, map_conditions_to_pe_numbers, "pe_number", "ev_index", evs.ev_titles,
             map_ev_titles_to_pe_numbers(evs), ({"pe_filename": "pe4.nii.gz"}, {"pe_number": 4})),
            (contrasts, resolve_contrast_aliases_to_cope_numbers, "cope_number", "contrast_number", contrasts.contrasts,
             map_contrast_names_to_cope_numbers(contrasts), ({"cope_filename": None}, {"varcope_number": True},
                 {"varcope_filename": "varcope1.nii.gz"}, {"varcope_number": 1, "varcope_filename": "varcope1.nii.gz"})),
        ):
            invalid = []
            for parent in (source, mapped):
                invalid.extend((replace(parent, status="error"), replace(parent, errors=("failed",))))
            for first, last in (rows, mapped.mappings):
                invalid.extend(((replace(last, status="error"),), (first, replace(last, **{ordinal: 1}))))
                for value in (False, True, None, 0, -1, 2.0):
                    invalid.append((replace(last, **{ordinal: value}),))
                    invalid.append((replace(mapped.mappings[-1], **{field: value}),))
            invalid.extend((replace(mapped.mappings[-1], **change),) for change in contradictions)
            if source is evs:
                invalid.extend((replace(evs, ev_main_pe_numbers={1: 1, 2: 8}),
                                replace(evs, ev_column_counts={1: 1, 2: 1}),
                                (replace(evs.ev_titles[-1], main_pe_number=False),)))
            for evidence in invalid:
                with self.subTest(field=field, evidence=evidence):
                    result = resolve([{"id": "z", "aliases": "Y"}], evidence, missing_policy="warn")
                    self.assertFalse(result.valid)
                    self.assertIsNone(getattr(result.mappings[0], field))
            for valid in (rows[-1:], mapped.mappings[-1:]):
                self.assertTrue(resolve([{"id": "z", "aliases": "Y"}], valid).valid)

    def test_sparse_and_manual_rows_do_not_require_expanding_missing_indexes(self):
        self.assertEqual(map_ev_titles_to_pe_numbers([FslEvTitle(8, "X", "", 1)]).mappings[0].pe_number, 8)
        sparse = parse_fsl_design_ev_titles("set fmri(evtitle100000000) X\nset fmri(deriv_yn1) 1")
        self.assertEqual(sparse.status, "warning")
        self.assertEqual(sparse.ev_main_pe_numbers, {100000000: 100000001})
        for token, parse in (("evtitle", parse_fsl_design_ev_titles), ("conname_real.", parse_fsl_design_contrast_names)):
            result = parse(f"set fmri({token}{'9' * 5000}) X")
            self.assertFalse(result.valid)

    def test_combined_layout_and_invalid_declarations_stay_visible_on_later_rows(self):
        design = (
            "set fmri(evs_orig) 3\nset fmri(evs_real) 6\n"
            "set fmri(evtitle3) Z\nset fmri(evtitle2) Y\nset fmri(evtitle1) X\n"
            "set fmri(convolve2) 5\nset fmri(basisfnum2) 3\nset fmri(deriv_yn1) 1"
        )
        parsed = parse_fsl_design_ev_titles(design)
        self.assertEqual(map_ev_titles_to_pe_numbers(parsed.ev_titles[:1]).mappings[0].pe_number, 6)
        for suffix in ("set fmri(evtitle1) B", 'set "fmri(deriv_yn1) 0', "set fmri(evs_orig) 4"):
            with self.subTest(suffix=suffix):
                parsed = parse_fsl_design_ev_titles(design + "\n" + suffix)
                self.assertFalse(map_ev_titles_to_pe_numbers(parsed.ev_titles[:1]).valid)

    def test_layout_and_offsets_survive_projection_to_rows(self):
        for convolve, derivative, expected in (
            (0, 0, 2), (1, 1, 3), (2, 0, 2), (3, 0, 2), (3, 1, 3),
            (4, 0, 4), (5, 0, 4), (6, 0, 4),
        ):
            first = [f"set fmri(convolve1) {convolve}", "set fmri(basisfnum1) 3",
                     f"set fmri(deriv_yn1) {derivative}"]
            lines = ["set fmri(evtitle1) X", "set fmri(evtitle2) Y", *first]
            for ordered in (lines, lines[::-1]):
                parsed = parse_fsl_design_ev_titles("\n".join(ordered))
                mapped = map_ev_titles_to_pe_numbers(parsed)
                selected = tuple(row for row in parsed.ev_titles if row.ev_title == "Y")
                for source in (parsed, parsed.ev_titles, selected, mapped, mapped.mappings):
                    with self.subTest(lines=ordered, source=type(source).__name__):
                        result = map_conditions_to_pe_numbers([{"id": "z", "ev_title": "Y"}], source)
                        self.assertTrue(result.valid, result.errors)
                        self.assertEqual(result.mappings[0].pe_number, expected)

    def test_invalid_layout_cannot_be_lost_by_filtering_or_warn_policy(self):
        for layout in (
            "convolve1) 4", "basisfnum1) 3", "convolve1) 7", "convolve1) bad", "nharmonics1) 1",
            "convolve1) 4\nset fmri(basisfnum1) 0", "convolve1) 4\nset fmri(basisfnum1) 2\nset fmri(deriv_yn1) 1",
            'deriv_yn1) "1', "deriv_yn1) 1 0", "deriv_yn1) 2", "deriv_yn1) 1\nset fmri(deriv_yn1) 0",
            "evs_orig) 1", "evs_orig) 2\nset fmri(evs_real) 3",
        ):
            design = parse_fsl_design_ev_titles(f"set fmri(evtitle1) X\nset fmri(evtitle2) Y\nset fmri({layout}")
            with self.subTest(layout=layout):
                self.assertFalse(design.valid)
                mapped = map_ev_titles_to_pe_numbers(design)
                for source in (design, design.ev_titles[1:], mapped, mapped.mappings[1:]):
                    result = map_conditions_to_pe_numbers([{"id": "z", "aliases": "Y"}], source, missing_policy="skip")
                    self.assertFalse(result.valid)
                    self.assertIsNone(result.mappings[0].pe_number)
        contrasts = parse_fsl_design_contrast_names("set fmri(ncon_real) 1\nset fmri(conname_real.2) X")
        self.assertFalse(contrasts.valid)
        mapped = map_contrast_names_to_cope_numbers(contrasts)
        for source in (contrasts, contrasts.contrasts, mapped, mapped.mappings):
            result = resolve_contrast_aliases_to_cope_numbers([{"id": "z", "aliases": "X"}], source, missing_policy="warn")
            self.assertFalse(result.valid)
            self.assertIsNone(result.mappings[0].cope_number)

    def test_selectors_must_identify_one_design_row(self):
        for parse, resolve, token, title, other, identifier, field in (
            (parse_fsl_design_ev_titles, map_conditions_to_pe_numbers,
             "evtitle", "ev_title", "fsl_ev_title", "condition_id", "pe_number"),
            (parse_fsl_design_contrast_names, resolve_contrast_aliases_to_cope_numbers,
             "conname_real.", "contrast_name", "fsl_contrast_name", "contrast_id", "cope_number"),
        ):
            design = parse(f"set fmri({token}1) X\nset fmri({token}2) Y")
            for bad in (
                {"aliases": ["X", "Y"]}, {"aliases": ["Y", "X"]}, {title: "X", other: "Y"},
                {title: "X", "fields": {other: "Y"}}, {identifier: "different", title: "X"},
                {"aliases": ["X", ""]}, {"aliases": [None, "X"]}, {"aliases": {"X": True}},
                {"aliases": False}, {title: 7}, {title: "X", "fields": {"pe_index": 2}},
            ):
                with self.subTest(token=token, bad=bad):
                    result = resolve([{"id": "z", **bad}], design, missing_policy="warn")
                    self.assertFalse(result.valid)
                    self.assertIsNone(getattr(result.mappings[0], field))
            for payload in ({"aliases": ["X", "x"]}, {title: None, other: "X", "aliases": "Y"}):
                result = resolve([{"id": "z", **payload}], design, case_sensitive=False)
                self.assertEqual(getattr(result.mappings[0], field), 1)
            missing = resolve([{"id": "z", title: "absent", "aliases": "X"}], design, missing_policy="skip")
            self.assertEqual(missing.status, "warning")
            self.assertIsNone(getattr(missing.mappings[0], field))
            self.assertFalse(resolve([{"id": "z", title: "X"}, {"id": "z", title: "Y"}], design).valid)
            self.assertFalse(resolve([{"id": "z", title: "X"}], design, case_sensitive="false").valid)

    def test_quoted_evtitle_parsing(self) -> None:
        result = parse_fsl_design_ev_titles('set fmri(evtitle1) "Condition A"\n')

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.ev_titles[0].ev_index, 1)
        self.assertEqual(result.ev_titles[0].ev_title, "Condition A")

    def test_unquoted_evtitle_parsing(self) -> None:
        result = parse_fsl_design_ev_titles("set fmri(evtitle2) ConditionB\n")

        self.assertEqual(result.ev_titles[0].ev_index, 2)
        self.assertEqual(result.ev_titles[0].ev_title, "ConditionB")

    def test_whitespace_and_tabs_are_supported(self) -> None:
        result = parse_fsl_design_ev_titles('\tset\tfmri(evtitle2)\t"Condition B"\t\n')

        self.assertEqual(result.ev_titles[0].ev_index, 2)
        self.assertEqual(result.ev_titles[0].ev_title, "Condition B")

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        result = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """

                # set fmri(evtitle1) "Commented"
                set fmri(evtitle1) "Condition A" # inline comment
                """
            )
        )

        self.assertEqual(len(result.ev_titles), 1)
        self.assertEqual(result.ev_titles[0].ev_title, "Condition A")

    def test_ignored_non_evtitle_fmri_lines(self) -> None:
        result = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """
                set fmri(evs_orig) 2
                set fmri(evtitle1) "Condition A"
                set fmri(shape1) 3
                """
            )
        )

        self.assertEqual(len(result.ev_titles), 1)
        self.assertEqual(result.ev_titles[0].ev_index, 1)

    def test_source_line_and_line_number_are_preserved(self) -> None:
        source_line = '\tset fmri(evtitle7) "Condition A" # keep source'
        result = parse_fsl_design_ev_titles(f"\n# comment\n{source_line}\n")

        row = result.ev_titles[0]
        self.assertEqual(row.line_number, 3)
        self.assertEqual(row.source_line, source_line)

    def test_out_of_order_ev_indexes_are_preserved_in_source_order(self) -> None:
        result = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """
                set fmri(evtitle2) "Condition B"
                set fmri(evtitle1) "Condition A"
                """
            )
        )

        self.assertEqual([row.ev_index for row in result.ev_titles], [2, 1])
        self.assertEqual(result.status, "ok")

    def test_missing_ev_indexes_warn_on_result(self) -> None:
        result = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """
                set fmri(evtitle1) "Condition A"
                set fmri(evtitle3) "Condition C"
                """
            )
        )

        self.assertEqual(result.status, "warning")
        self.assertTrue(any("Missing EV index(es): 2" in warning for warning in result.warnings))

    def test_duplicate_ev_indexes_error_on_rows(self) -> None:
        result = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """
                set fmri(evtitle1) "Condition A"
                set fmri(evtitle1) "Condition B"
                """
            )
        )

        self.assertEqual(result.status, "error")
        self.assertTrue(all(row.status == "error" for row in result.ev_titles))
        self.assertTrue(any("Duplicate EV index: 1" in error for error in result.errors))

    def test_duplicate_ev_titles_warn_and_are_ambiguous_for_conditions(self) -> None:
        result = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """
                set fmri(evtitle1) "Condition A"
                set fmri(evtitle2) "Condition A"
                """
            )
        )

        self.assertEqual(result.status, "warning")
        self.assertTrue(all(row.status == "warning" for row in result.ev_titles))
        mapping = map_conditions_to_pe_numbers([{"id": "condition_a", "ev_title": "Condition A"}], result)
        self.assertEqual(mapping.status, "error")
        self.assertTrue(any("ambiguous" in error for error in mapping.mappings[0].errors))

    def test_empty_title_errors(self) -> None:
        result = parse_fsl_design_ev_titles('set fmri(evtitle1) ""\n')

        self.assertEqual(result.ev_titles[0].status, "error")
        self.assertTrue(any("empty" in error for error in result.ev_titles[0].errors))

    def test_malformed_evtitle_line_errors(self) -> None:
        result = parse_fsl_design_ev_titles("set fmri(evtitle) Broken\n")

        self.assertEqual(result.status, "error")
        self.assertEqual(result.ev_titles[0].ev_index, None)
        self.assertTrue(any("Malformed evtitle line" in error for error in result.ev_titles[0].errors))

    def test_ev_to_pe_mapping_uses_ev_index_as_pe_number(self) -> None:
        result = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """
                set fmri(evtitle3) "Condition C"
                set fmri(evtitle1) "Condition A"
                """
            )
        )
        mapping = map_ev_titles_to_pe_numbers(result)

        self.assertEqual([(row.ev_index, row.pe_number, row.pe_filename) for row in mapping.mappings], [(3, 3, "pe3.nii.gz"), (1, 1, "pe1.nii.gz")])

    def test_ev_to_pe_mapping_accounts_for_temporal_derivatives(self) -> None:
        result = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """
                set fmri(evtitle1) "Condition A"
                set fmri(deriv_yn1) 1
                set fmri(evtitle2) "Condition B"
                set fmri(deriv_yn2) 0
                set fmri(evtitle3) "Condition C"
                """
            )
        )
        mapping = map_conditions_to_pe_numbers(
            [
                {"id": "condition_a", "ev_title": "Condition A"},
                {"id": "condition_b", "ev_title": "Condition B"},
                {"id": "condition_c", "ev_title": "Condition C"},
            ],
            result,
        )

        self.assertEqual(result.ev_column_counts, {1: 2, 2: 1, 3: 1})
        self.assertEqual(result.ev_main_pe_numbers, {1: 1, 2: 3, 3: 4})
        self.assertEqual(
            [(row.ev_index, row.pe_number, row.pe_filename) for row in mapping.mappings],
            [(1, 1, "pe1.nii.gz"), (2, 3, "pe3.nii.gz"), (3, 4, "pe4.nii.gz")],
        )

    def test_condition_mapping_by_exact_ev_title(self) -> None:
        design = parse_fsl_design_ev_titles('set fmri(evtitle1) "Condition A"\n')

        mapping = map_conditions_to_pe_numbers([{"id": "condition_a", "fsl_ev_title": "Condition A"}], design)

        row = mapping.mappings[0]
        self.assertEqual(row.status, "ok")
        self.assertEqual(row.pe_number, 1)
        self.assertEqual(row.pe_filename, "pe1.nii.gz")
        self.assertEqual(row.matched_by, "ev_title")

    def test_condition_mapping_by_alias_with_condition_like_object(self) -> None:
        design = parse_fsl_design_ev_titles('set fmri(evtitle2) "faces"\n')

        mapping = map_conditions_to_pe_numbers([ConditionLike(id="encode_faces", aliases=("face_trials", "faces"))], design)

        row = mapping.mappings[0]
        self.assertEqual(row.status, "ok")
        self.assertEqual(row.pe_number, 2)
        self.assertEqual(row.matched_by, "alias")

    def test_explicit_ev_title_is_matched_before_aliases(self) -> None:
        design = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """
                set fmri(evtitle1) "Condition A"
                set fmri(evtitle2) "Condition B"
                """
            )
        )

        mapping = map_conditions_to_pe_numbers(
            [{"id": "condition_b", "ev_title": "Condition B", "aliases": ["Condition A"]}],
            design,
        )

        self.assertEqual(mapping.mappings[0].pe_number, 2)
        self.assertEqual(mapping.mappings[0].matched_by, "ev_title")

    def test_missing_condition_match_errors_by_default(self) -> None:
        design = parse_fsl_design_ev_titles('set fmri(evtitle1) "Condition A"\n')

        mapping = map_conditions_to_pe_numbers([{"id": "missing", "ev_title": "Missing"}], design)

        self.assertEqual(mapping.status, "error")
        self.assertTrue(any("No EV title match" in error for error in mapping.mappings[0].errors))

    def test_missing_condition_match_can_warn(self) -> None:
        design = parse_fsl_design_ev_titles('set fmri(evtitle1) "Condition A"\n')

        mapping = map_conditions_to_pe_numbers(
            [{"id": "missing", "ev_title": "Missing"}],
            design,
            missing_policy="warn",
        )

        self.assertEqual(mapping.status, "warning")
        self.assertTrue(any("No EV title match" in warning for warning in mapping.mappings[0].warnings))

    def test_case_insensitive_matching_only_when_unique(self) -> None:
        design = parse_fsl_design_ev_titles('set fmri(evtitle1) "Condition A"\n')

        mapping = map_conditions_to_pe_numbers(
            [{"id": "condition_a", "ev_title": "condition a"}],
            design,
            case_sensitive=False,
        )

        self.assertEqual(mapping.mappings[0].status, "ok")
        self.assertEqual(mapping.mappings[0].pe_number, 1)

    def test_case_insensitive_collision_is_ambiguous(self) -> None:
        design = parse_fsl_design_ev_titles(
            textwrap.dedent(
                """
                set fmri(evtitle1) "Condition A"
                set fmri(evtitle2) "condition a"
                """
            )
        )

        mapping = map_conditions_to_pe_numbers(
            [{"id": "condition_a", "ev_title": "CONDITION A"}],
            design,
            case_sensitive=False,
        )

        self.assertEqual(mapping.status, "error")
        self.assertTrue(any("ambiguous" in error for error in mapping.mappings[0].errors))

    def test_hard_coded_pe_cope_fields_are_rejected(self) -> None:
        design = parse_fsl_design_ev_titles('set fmri(evtitle1) "Condition A"\n')

        mapping = map_conditions_to_pe_numbers(
            [{"id": "condition_a", "ev_title": "Condition A", "selector": {"cope": 2}, "pe_number": 1}],
            design,
        )

        row = mapping.mappings[0]
        self.assertEqual(row.status, "error")
        self.assertIsNone(row.pe_number)
        self.assertTrue(any("PE/COPE" in error and "pe_number" in error for error in row.errors))
        self.assertTrue(any("PE/COPE" in error and "selector.cope" in error for error in row.errors))

    def test_unsafe_condition_ids_are_flagged(self) -> None:
        design = parse_fsl_design_ev_titles('set fmri(evtitle1) "Condition A"\n')

        mapping = map_conditions_to_pe_numbers([{"id": "condition a", "ev_title": "Condition A"}], design)

        self.assertEqual(mapping.status, "error")
        self.assertTrue(any("not safe" in error for error in mapping.mappings[0].errors))

    def test_duplicate_pe_assignment_is_flagged(self) -> None:
        design = parse_fsl_design_ev_titles('set fmri(evtitle1) "Condition A"\n')

        mapping = map_conditions_to_pe_numbers(
            [
                {"id": "condition_a", "ev_title": "Condition A"},
                {"id": "condition_a_copy", "ev_title": "Condition A"},
            ],
            design,
        )

        self.assertEqual(mapping.status, "error")
        self.assertTrue(all(any("Duplicate PE assignment" in error for error in row.errors) for row in mapping.mappings))

    def test_to_dict_outputs_json_safe_payloads(self) -> None:
        design = parse_fsl_design_ev_titles('set fmri(evtitle1) "Condition A"\n')
        ev_mapping = map_ev_titles_to_pe_numbers(design)
        condition_mapping = map_conditions_to_pe_numbers([{"id": "condition_a", "ev_title": "Condition A"}], design)

        json.dumps(design.to_dict())
        json.dumps(ev_mapping.to_dict())
        json.dumps(condition_mapping.to_dict())
        self.assertEqual(design.to_dict()["ev_titles"][0]["warnings"], [])
        self.assertTrue(condition_mapping.to_dict()["valid"])

    def test_parse_fsl_design_file_reads_synthetic_design(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "design.fsf"
            path.write_text('set fmri(evtitle1) "Condition A"\n', encoding="utf-8")

            result = parse_fsl_design_file(path)

        self.assertEqual(result.ev_titles[0].ev_title, "Condition A")

    def test_contrast_name_parsing_from_design_fsf(self) -> None:
        result = parse_fsl_design_contrast_names(
            textwrap.dedent(
                """
                set fmri(conname_real.1) "contrast-alpha"
                set fmri(conname_real.2) contrast-beta
                """
            )
        )

        self.assertEqual(result.status, "ok")
        self.assertEqual([(row.contrast_number, row.contrast_name) for row in result.contrasts], [(1, "contrast-alpha"), (2, "contrast-beta")])

    def test_contrast_name_parse_preserves_source_location(self) -> None:
        source_line = '\tset fmri(conname_real.3) "contrast-gamma" # comment'
        result = parse_fsl_design_contrast_names(f"\n{source_line}\n")

        row = result.contrasts[0]
        self.assertEqual(row.line_number, 2)
        self.assertEqual(row.source_line, source_line)

    def test_contrast_to_cope_mapping_uses_design_numbers(self) -> None:
        design = parse_fsl_design_contrast_names('set fmri(conname_real.4) "contrast-delta"\n')

        mapping = map_contrast_names_to_cope_numbers(design)

        row = mapping.mappings[0]
        self.assertEqual(row.contrast_number, 4)
        self.assertEqual(row.cope_number, 4)
        self.assertEqual(row.cope_filename, "cope4.nii.gz")
        self.assertEqual(row.varcope_number, 4)
        self.assertEqual(row.varcope_filename, "varcope4.nii.gz")

    def test_contrast_alias_to_cope_mapping(self) -> None:
        design = parse_fsl_design_contrast_names('set fmri(conname_real.2) "contrast-alpha"\n')

        mapping = resolve_contrast_aliases_to_cope_numbers(
            [{"id": "localizer-alpha", "aliases": ["contrast-alpha"]}],
            design,
        )

        row = mapping.mappings[0]
        self.assertEqual(row.status, "ok")
        self.assertEqual(row.matched_contrast_name, "contrast-alpha")
        self.assertEqual(row.cope_number, 2)
        self.assertEqual(row.varcope_number, 2)

    def test_contrast_alias_exact_name_precedes_aliases(self) -> None:
        design = parse_fsl_design_contrast_names(
            textwrap.dedent(
                """
                set fmri(conname_real.1) "contrast-alpha"
                set fmri(conname_real.2) "contrast-beta"
                """
            )
        )

        mapping = resolve_contrast_aliases_to_cope_numbers(
            [{"id": "localizer-beta", "contrast_name": "contrast-beta", "aliases": ["contrast-alpha"]}],
            design,
        )

        self.assertEqual(mapping.mappings[0].cope_number, 2)
        self.assertEqual(mapping.mappings[0].matched_by, "contrast_name")

    def test_duplicate_contrast_names_are_ambiguous_for_aliases(self) -> None:
        design = parse_fsl_design_contrast_names(
            textwrap.dedent(
                """
                set fmri(conname_real.1) "contrast-alpha"
                set fmri(conname_real.2) "contrast-alpha"
                """
            )
        )

        mapping = resolve_contrast_aliases_to_cope_numbers(
            [{"id": "localizer-alpha", "aliases": ["contrast-alpha"]}],
            design,
        )

        self.assertEqual(design.status, "warning")
        self.assertEqual(mapping.status, "error")
        self.assertTrue(any("ambiguous" in error for error in mapping.mappings[0].errors))

    def test_missing_contrast_alias_errors(self) -> None:
        design = parse_fsl_design_contrast_names('set fmri(conname_real.1) "contrast-alpha"\n')

        mapping = resolve_contrast_aliases_to_cope_numbers(
            [{"id": "localizer-missing", "aliases": ["contrast-missing"]}],
            design,
        )

        self.assertEqual(mapping.status, "error")
        self.assertTrue(any("No contrast name match" in error for error in mapping.mappings[0].errors))

    def test_contrast_alias_rejects_hard_coded_cope_numbers(self) -> None:
        design = parse_fsl_design_contrast_names('set fmri(conname_real.1) "contrast-alpha"\n')

        mapping = resolve_contrast_aliases_to_cope_numbers(
            [{"id": "localizer-alpha", "aliases": ["contrast-alpha"], "cope_number": 1}],
            design,
        )

        row = mapping.mappings[0]
        self.assertEqual(row.status, "error")
        self.assertIsNone(row.cope_number)
        self.assertTrue(any("hard-code" in error and "cope_number" in error for error in row.errors))

    def test_parse_fsl_design_contrast_file_reads_synthetic_design(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "design.fsf"
            path.write_text('set fmri(conname_real.1) "contrast-alpha"\n', encoding="utf-8")

            result = parse_fsl_design_contrast_file(path)

        self.assertEqual(result.contrasts[0].contrast_name, "contrast-alpha")

    def test_contrast_to_dict_outputs_json_safe_payloads(self) -> None:
        design = parse_fsl_design_contrast_names('set fmri(conname_real.1) "contrast-alpha"\n')
        cope_mapping = map_contrast_names_to_cope_numbers(design)
        alias_mapping = resolve_contrast_aliases_to_cope_numbers(
            [{"id": "localizer-alpha", "aliases": ["contrast-alpha"]}],
            design,
        )

        json.dumps(design.to_dict(), allow_nan=False)
        json.dumps(cope_mapping.to_dict(), allow_nan=False)
        json.dumps(alias_mapping.to_dict(), allow_nan=False)
        self.assertTrue(alias_mapping.to_dict()["valid"])

    def test_importing_feat_design_does_not_require_forbidden_dependencies(self) -> None:
        script = textwrap.dedent(
            """
            import builtins
            import sys
            from pathlib import Path

            sys.path.insert(0, str(Path("packages/research-neuro/src").resolve()))
            forbidden = {
                "fsl",
                "fslpy",
                "nibabel",
                "nilearn",
                "rsatoolbox",
                "numpy",
                "pandas",
                "polars",
                "scipy",
                "mvpa2",
                "sklearn",
                "research_platform.core",
                "research_platform.bids",
                "research_platform.analysis",
                "research_platform.viz",
                "research_platform.ml",
                "pipelines",
                "ops",
            }
            real_import = builtins.__import__

            def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name in forbidden or any(name.startswith(prefix + ".") for prefix in forbidden):
                    raise RuntimeError(f"forbidden import: {name}")
                return real_import(name, globals, locals, fromlist, level)

            builtins.__import__ = guarded_import
            import research_platform.neuro.fsl.feat_design  # noqa: F401
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PACKAGE_ROOT.parents[1],
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
