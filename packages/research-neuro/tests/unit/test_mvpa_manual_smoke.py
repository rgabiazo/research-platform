from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from research_platform.neuro.mvpa import manual_smoke


class ManualMappingTests(unittest.TestCase):
    def test_smoke_resolves_condition_id_and_aliases_together(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        design = root / "design.fsf"
        design.write_text("set fmri(evtitle1) B\nset fmri(evtitle2) Bright\nset fmri(evtitle3) Dark\n")
        mask = mock.Mock()
        mask.get_fdata.return_value = np.ones((2, 1, 1))
        self.enterContext(mock.patch.object(manual_smoke, "load_nifti_image", return_value=mask))
        self.enterContext(mock.patch.object(manual_smoke, "_event_count_for", return_value=2))
        self.enterContext(mock.patch.object(manual_smoke, "_load_masked_image", return_value=(1.0, 2.0)))

        def compute(aliases, name="light"):
            return manual_smoke.compute_manual_crossnobis_smoke(
                subject="synthetic", roi_mask_path=root / "mask", feat_runs={"01": root, "02": root},
                condition_a=name, condition_b="Dark", condition_a_aliases=aliases,
            )

        for aliases in (["B", "Bright"], ["Bright", "B"], ["Bright", False], ["Bright", None],
                        ["Bright", ""], {"Bright": "B"}, False, None):
            with self.subTest(aliases=aliases), self.assertRaises(ValueError):
                compute(aliases)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            compute("Bright", "B")
        for aliases in ("Bright", ("BRIGHT", "bright")):
            self.assertEqual(compute(aliases)["pe_mapping_summary"][0]["condition_a"]["pe_number"], 2)
