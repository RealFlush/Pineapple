from __future__ import annotations

import unittest
from pathlib import Path


class MatchControlsUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(
            encoding="utf-8"
        )

    def test_match_controls_are_visible_on_desktop(self) -> None:
        desktop_rule = self.html.split("@media(max-width:900px)", 1)[0]
        self.assertIn(".actionbar{display:flex;position:static", desktop_rule)
        self.assertIn('id="actionBar"', desktop_rule)

    def test_mobile_controls_remain_fixed_and_session_gated(self) -> None:
        mobile_rules = self.html.split("@media(max-width:900px)", 1)[1]
        self.assertIn(".actionbar{display:none;position:fixed", mobile_rules)
        self.assertIn(".actionbar.show{display:flex}", mobile_rules)
        self.assertIn("$('actionBar').classList.toggle('show',!!session)", self.html)

    def test_analysis_and_confirm_buttons_are_wired_and_disabled_initially(self) -> None:
        self.assertIn('id="coachBtn" class="secondary" disabled', self.html)
        self.assertIn('id="confirmBtn" disabled', self.html)
        self.assertIn("$('coachBtn').onclick=askCoach", self.html)
        self.assertIn("$('confirmBtn').onclick=()=>submitAction(buildManualAction(),coachVersion)", self.html)


if __name__ == "__main__":
    unittest.main()
