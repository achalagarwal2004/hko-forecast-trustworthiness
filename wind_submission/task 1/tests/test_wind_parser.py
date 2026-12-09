"""Unit tests for wind_parser, using real strings from the archived corpus.

Run:  python3 tests/test_wind_parser.py      (stdlib unittest, no pytest needed)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from wind_parser import (  # noqa: E402
    parse_wind_text, direction_in_sector, circular_delta, BEAUFORT_KMH,
    band_edges, speed_in_band, speed_to_force, FORCE_TO_CATEGORY,
)


class TestSimpleForce(unittest.TestCase):
    def test_single_force_with_direction(self):
        r = parse_wind_text("East force 4.")
        self.assertTrue(r.parsed)
        self.assertEqual((r.force_min, r.force_max), (4, 4))
        self.assertEqual(r.category, "moderate")
        self.assertEqual((r.expected_speed_min_kmh, r.expected_speed_max_kmh), (19.5, 30.5))
        self.assertEqual(r.direction_text, "east")
        self.assertEqual(r.direction_center_deg, 90.0)
        self.assertEqual(r.direction_half_width_deg, 22.5)

    def test_force_range(self):
        r = parse_wind_text("Northeast force 3 to 4.")
        self.assertEqual((r.force_min, r.force_max), (3, 4))
        self.assertEqual((r.expected_speed_min_kmh, r.expected_speed_max_kmh), (12.5, 30.5))
        self.assertEqual(r.direction_center_deg, 45.0)

    def test_light_winds_no_direction(self):
        r = parse_wind_text("Light winds force 2.")
        self.assertTrue(r.parsed)
        self.assertEqual((r.force_min, r.force_max), (2, 2))
        self.assertEqual(r.category, "light")
        self.assertFalse(r.has_direction)
        self.assertIsNone(r.direction_center_deg)
        # "force 2" is explicit, so the qualitative table must NOT be used
        self.assertFalse(r.used_qualitative_fallback)


class TestCompoundDirection(unittest.TestCase):
    def test_east_to_northeast_sector(self):
        r = parse_wind_text("East to northeast force 3 to 4.")
        self.assertEqual(r.direction_text, "east to northeast")
        self.assertEqual(r.direction_center_deg, 67.5)
        self.assertEqual(r.direction_half_width_deg, 45.0)   # 22.5..112.5

    def test_north_to_northwest_wraps_zero(self):
        r = parse_wind_text("North to northwest force 6.")
        self.assertEqual(r.direction_center_deg, 337.5)
        self.assertEqual(r.direction_half_width_deg, 45.0)   # 292.5..22.5
        self.assertTrue(direction_in_sector(10, r.direction_center_deg, r.direction_half_width_deg))
        self.assertTrue(direction_in_sector(360, r.direction_center_deg, r.direction_half_width_deg))
        self.assertFalse(direction_in_sector(90, r.direction_center_deg, r.direction_half_width_deg))

    def test_northeast_not_misread_as_north(self):
        r = parse_wind_text("Northeast force 4.")
        self.assertEqual(r.direction_text, "northeast")
        self.assertEqual(r.direction_center_deg, 45.0)


class TestExposedCaveat(unittest.TestCase):
    def test_offshore_caveat_excluded_from_general_range(self):
        r = parse_wind_text("East force 4, occasionally force 5 offshore.")
        self.assertEqual((r.force_min, r.force_max), (4, 4))   # NOT widened to 5
        self.assertEqual(r.exposed_force_max, 5)
        self.assertTrue(r.has_exposed_caveat)
        self.assertEqual(r.expected_speed_max_kmh, 30.5)

    def test_high_ground_caveat_excluded(self):
        r = parse_wind_text(
            "East to northeast force 4 to 5, occasionally force 6 offshore "
            "and on high ground at first.")
        self.assertEqual((r.force_min, r.force_max), (4, 5))
        self.assertEqual(r.exposed_force_max, 6)

    def test_bare_offshore_qualifier_without_caveat_word(self):
        # HKO also writes exposed qualifiers with no "occasionally"/"up to".
        r = parse_wind_text("West force 4, force 5 offshore and on high ground at first.")
        self.assertEqual((r.force_min, r.force_max), (4, 4))
        self.assertEqual(r.exposed_force_max, 5)
        self.assertEqual(r.expected_speed_max_kmh, 30.5)

    def test_mid_sentence_offshore_qualifier(self):
        r = parse_wind_text(
            "Northeast force 4, becoming south to southeast force 5, force 6 offshore.")
        self.assertEqual((r.force_min, r.force_max), (4, 5))
        self.assertEqual(r.exposed_force_max, 6)
        self.assertTrue(r.has_change)

    def test_change_without_becoming_keyword(self):
        r = parse_wind_text("East to northeast force 3, north force 4 to 5 later.")
        self.assertEqual((r.force_min, r.force_max), (3, 5))
        self.assertTrue(r.has_change)
        self.assertEqual(r.direction_text, "east to northeast")

    def test_unrestricted_caveat_widens_range(self):
        # No "offshore"/"high ground": applies to the general area, so it counts.
        r = parse_wind_text("East to northeast force 4, occasionally force 5.")
        self.assertEqual((r.force_min, r.force_max), (4, 5))
        self.assertIsNone(r.exposed_force_max)
        self.assertEqual(r.expected_speed_max_kmh, 40.5)


class TestMultiSegment(unittest.TestCase):
    def test_becoming_unions_day_range(self):
        r = parse_wind_text(
            "East force 4 to 5, occasionally force 6 offshore and on high ground. "
            "Becoming north to northwest force 6, up to force 7 offshore and on high ground.")
        self.assertTrue(r.has_change)
        self.assertEqual((r.force_min, r.force_max), (4, 6))       # union of 4-5 and 6
        self.assertEqual((r.primary_force_min, r.primary_force_max), (4, 5))
        self.assertEqual(r.exposed_force_max, 7)
        self.assertEqual(r.direction_text, "east")                  # first segment wins

    def test_bare_force_segment_counts(self):
        r = parse_wind_text(
            "East to northeast force 9 to 10. It may reach force 12 offshore "
            "and on high ground. Becoming southeast. Force 7 to 8 later.")
        self.assertEqual((r.force_min, r.force_max), (7, 10))
        self.assertEqual(r.exposed_force_max, 12)
        self.assertTrue(r.is_gale_or_above)      # flagged so cyclone days can be dropped


class TestQualitativeFallback(unittest.TestCase):
    def test_qualitative_only(self):
        r = parse_wind_text("Moderate southerly winds.")
        self.assertTrue(r.parsed)
        self.assertTrue(r.used_qualitative_fallback)
        self.assertEqual((r.force_min, r.force_max), (3, 4))  # HKO: moderate = force 3-4
        self.assertEqual(r.direction_center_deg, 180.0)

    def test_mixed_qualitative_and_numeric(self):
        r = parse_wind_text("Light winds, becoming southerly force 3 to 4 later.")
        self.assertEqual((r.force_min, r.force_max), (1, 4))
        self.assertTrue(r.has_change)
        self.assertTrue(r.used_qualitative_fallback)
        self.assertEqual(r.direction_text, "south")


class TestBareRangeFallback(unittest.TestCase):
    """HKO's own text occasionally drops the word 'force' before a range, or
    omits the space between 'force' and the digit. Real strings found in the
    2023-2025 archive (4 occurrences each out of 47,160 rows)."""

    def test_missing_force_keyword(self):
        r = parse_wind_text("East to southeast 3 to 4.")
        self.assertTrue(r.parsed)
        self.assertTrue(r.used_bare_range_fallback)
        self.assertFalse(r.used_qualitative_fallback)
        self.assertEqual((r.force_min, r.force_max), (3, 4))
        self.assertEqual(r.direction_text, "east to southeast")

    def test_missing_space_after_force(self):
        r = parse_wind_text("South to southeast force3.")
        self.assertTrue(r.parsed)
        self.assertFalse(r.used_bare_range_fallback)   # matched by _FORCE directly
        self.assertEqual((r.force_min, r.force_max), (3, 3))
        self.assertEqual(r.direction_text, "south to southeast")

    def test_bare_range_requires_a_direction_word(self):
        # Guards against misreading an unrelated number pair as a force range.
        r = parse_wind_text("Sunny periods, UV index 3 to 4.")
        self.assertFalse(r.parsed)


class TestRobustness(unittest.TestCase):
    def test_empty_and_none(self):
        for bad in (None, "", "   "):
            r = parse_wind_text(bad)
            self.assertFalse(r.parsed)
            self.assertTrue(r.warnings)

    def test_unparseable_text(self):
        r = parse_wind_text("Sunny with a gentle sea breeze.")
        self.assertFalse(r.parsed)

    def test_variable_flag(self):
        r = parse_wind_text("Variable winds force 2 to 3.")
        self.assertTrue(r.is_variable)
        self.assertEqual((r.force_min, r.force_max), (2, 3))

    def test_beaufort_table_is_contiguous(self):
        for f in range(1, 12):
            self.assertLessEqual(BEAUFORT_KMH[f][1], BEAUFORT_KMH[f + 1][0] + 1.0)

    def test_circular_delta(self):
        self.assertAlmostEqual(circular_delta(10, 350), 20.0)
        self.assertAlmostEqual(circular_delta(350, 10), -20.0)


class TestHKOBeaufortTable(unittest.TestCase):
    """Pins the HKO published table and the no-gap rounding rule."""

    def test_hko_table_values(self):
        self.assertEqual(BEAUFORT_KMH[3], (13, 19))
        self.assertEqual(BEAUFORT_KMH[4], (20, 30))
        self.assertEqual(BEAUFORT_KMH[5], (31, 40))

    def test_hko_categories(self):
        self.assertEqual([FORCE_TO_CATEGORY[f] for f in range(0, 8)],
                         ["calm", "light", "light", "moderate", "moderate",
                          "fresh", "strong", "strong"])

    def test_no_gaps_between_forces(self):
        for f in range(0, 12):
            self.assertEqual(band_edges(f, f)[1], band_edges(f + 1, f + 1)[0])

    def test_rounding_boundaries(self):
        self.assertEqual(speed_to_force(19.4), 3.0)
        self.assertEqual(speed_to_force(19.5), 4.0)
        self.assertEqual(speed_to_force(30.4), 4.0)
        self.assertEqual(speed_to_force(30.5), 5.0)
        self.assertEqual(speed_to_force(12.3), 2.0)
        self.assertEqual(speed_to_force(0.0), 0.0)
        lo, hi = band_edges(4, 4)
        self.assertTrue(speed_in_band(19.5, lo, hi))
        self.assertFalse(speed_in_band(30.5, lo, hi))

    def test_range_midpoint_rounds_half_up(self):
        self.assertEqual(parse_wind_text("East force 4 to 5.").category, "fresh")
        self.assertEqual(parse_wind_text("East force 2 to 3.").category, "moderate")


if __name__ == "__main__":
    unittest.main(verbosity=2)
