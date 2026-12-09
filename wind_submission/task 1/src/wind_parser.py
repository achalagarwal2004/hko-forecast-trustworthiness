"""Parse HKO forecast wind text into a Beaufort force range, km/h band and sector.

Validated against the 2023-2025 archive (bulletins issued 2023-01-01..2025-12-31):
38,376 forecast rows, 1,273 distinct wind strings, 100% parse rate
(see data/data_quality_report.txt, section 3).

Beaufort scale: the table below is the Hong Kong Observatory's own published
table (https://www.hko.gov.hk/en/education/weather/wind-and-pressure/
00112-beaufort-wind-scale.html), in whole km/h. HKO's km/h ranges are whole
numbers with no overlap (force 3 = 13-19, force 4 = 20-30), while observed
daily means have one decimal (e.g. 19.6 km/h). A day therefore belongs to
force N when its mean speed ROUNDS to a whole number inside force N's range,
i.e. the continuous band for force 4 is 19.5 <= speed < 30.5 km/h. This leaves
no gaps between forces (an earlier version used 20-28 / 29-38 with inclusive
integer edges, so e.g. 19.6 or 28.6 km/h belonged to no force at all).

Categories follow the same HKO table: calm (0), light (1-2), moderate (3-4),
fresh (5), strong (6-7), gale (8-9), storm (10-11), hurricane (12).

* HKO qualifies winds for *exposed* locations separately, e.g.
  "East force 4, occasionally force 5 offshore and on high ground".
  A caveat tied to "offshore"/"high ground" describes terrain a valley or
  urban station never sees, so it is EXCLUDED from the general-area expected
  range and reported separately as ``exposed_force_max``. An unrestricted
  caveat ("force 4, occasionally force 5") DOES widen the general range.

* Multi-segment days ("... Becoming north force 6 later") are unioned into a
  single day-level range, because the verification target is a daily mean;
  the first segment is also kept separately as ``primary_*``.

* HKO's own text occasionally drops the word "force" before a bare range
  ("East to southeast 3 to 4.") or the space before the digit ("force3").
  The bare-range fallback only fires when a direction word is also present in
  the same clause. See ``tests/test_wind_parser.py::TestBareRangeFallback``.

The public entry point is :func:`parse_wind_text`.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict, field

# --- Beaufort scale: HKO published table, whole km/h ----------------------
BEAUFORT_KMH: dict[int, tuple[int, int]] = {
    0: (0, 1),       1: (2, 6),       2: (7, 12),
    3: (13, 19),     4: (20, 30),     5: (31, 40),
    6: (41, 51),     7: (52, 62),     8: (63, 75),
    9: (76, 87),    10: (88, 103),   11: (104, 117),
    12: (118, 999),
}


def band_edges(force_min: int, force_max: int) -> tuple[float, float]:
    """Continuous km/h band [lo, hi) for a force range, using HKO's table and
    rounding to whole km/h: force 4 -> [19.5, 30.5), force 3-4 -> [12.5, 30.5)."""
    lo = max(0.0, BEAUFORT_KMH[force_min][0] - 0.5)
    hi = BEAUFORT_KMH[force_max][1] + 0.5
    return lo, hi


def speed_in_band(speed, lo, hi) -> bool:
    """True if an observed speed lies in the half-open band [lo, hi)."""
    return lo <= speed < hi


def speed_to_force(kmh: float) -> float:
    """Observed km/h -> Beaufort force via HKO's table (round to whole km/h)."""
    if kmh is None or (isinstance(kmh, float) and math.isnan(kmh)):
        return float("nan")
    for f in BEAUFORT_KMH:
        lo, hi = band_edges(f, f)
        if lo <= kmh < hi:
            return float(f)
    raise ValueError(f"speed {kmh} outside Beaufort table")


# HKO descriptive terms (same HKO table).
FORCE_TO_CATEGORY: dict[int, str] = {
    0: "calm", 1: "light", 2: "light", 3: "moderate", 4: "moderate",
    5: "fresh", 6: "strong", 7: "strong", 8: "gale", 9: "gale",
    10: "storm", 11: "storm", 12: "hurricane",
}
CATEGORY_ORDER = ["calm", "light", "moderate", "fresh", "strong", "gale", "storm", "hurricane"]

# Fallback only: qualitative wording -> force range.
QUALITATIVE_FORCE = {
    "calm": (0, 0), "light": (1, 2), "moderate": (3, 4), "fresh": (5, 5),
    "strong": (6, 7), "gale": (8, 9), "storm": (10, 11), "hurricane": (12, 12),
}

# --- Compass -------------------------------------------------------------
DIRECTION_BEARING = {
    "north": 0.0, "northeast": 45.0, "east": 90.0, "southeast": 135.0,
    "south": 180.0, "southwest": 225.0, "west": 270.0, "northwest": 315.0,
}
_SECTOR_HALF_WIDTH = 22.5          # each named 8-point direction spans 45 deg

_DIR_WORD = r"(?:north(?:east|west)?|south(?:east|west)?|east|west)"
_DIR_TOKEN = re.compile(rf"\b({_DIR_WORD})(?:erly|ern|wards?)?\b", re.I)
_DIR_PHRASE = re.compile(
    rf"\b({_DIR_WORD})(?:erly|ern)?\s+to\s+({_DIR_WORD})(?:erly|ern)?\b", re.I)
_FORCE = re.compile(r"\bforce\s*(\d{1,2})(?:\s+to\s+(\d{1,2}))?", re.I)
_BARE_RANGE = re.compile(r"\b(\d{1,2})\s+to\s+(\d{1,2})\b")
_CAVEAT = re.compile(r"\b(occasionally|up to|may reach|at times|isolated)\b", re.I)
_EXPOSED = re.compile(r"\b(offshore|on high ground|high ground)\b", re.I)
_BECOMING = re.compile(r"\b(becoming|veering|backing|freshening|moderating)\b", re.I)
_TIMING = re.compile(r"\b(later|at first|at night|tonight|in the morning|in the afternoon)\b", re.I)
_VARIABLE = re.compile(r"\bvariable\b", re.I)


@dataclass
class ForecastWind:
    """Structured result of parsing one ``forecastWind`` string."""
    raw_text: str
    parsed: bool = False

    # Ordinal category (the reliability unit of analysis)
    force_min: int | None = None
    force_max: int | None = None
    force_repr: float | None = None          # midpoint, for ordinal distance
    category: str | None = None              # light / moderate / fresh / ...
    category_rank: int | None = None

    # First segment only (before any "becoming")
    primary_force_min: int | None = None
    primary_force_max: int | None = None

    # Expected general-area speed band [min, max) in km/h (validity unit)
    expected_speed_min_kmh: float | None = None
    expected_speed_max_kmh: float | None = None

    # Exposed-location caveat, deliberately kept out of the general range
    exposed_force_max: int | None = None

    # Direction
    direction_text: str | None = None
    direction_center_deg: float | None = None
    direction_half_width_deg: float | None = None
    has_direction: bool = False

    # Flags for scope control and data-quality review
    is_variable: bool = False
    has_change: bool = False                 # "becoming ... later"
    has_exposed_caveat: bool = False
    used_qualitative_fallback: bool = False
    used_bare_range_fallback: bool = False   # "force" keyword omitted, e.g. "East 3 to 4."
    is_gale_or_above: bool = False           # force >= 8: likely tropical cyclone
    n_segments: int = 0
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["warnings"] = "; ".join(self.warnings)
        return d


def _sector(bearings: list[float]) -> tuple[float, float]:
    """Union of the named 45-degree bands -> (center, half_width) in degrees."""
    if len(bearings) == 1:
        return bearings[0] % 360.0, _SECTOR_HALF_WIDTH
    # circular mean of the two named bearings
    x = sum(math.cos(math.radians(b)) for b in bearings)
    y = sum(math.sin(math.radians(b)) for b in bearings)
    center = math.degrees(math.atan2(y, x)) % 360.0
    spread = max(abs(circular_delta(b, center)) for b in bearings)
    return center, spread + _SECTOR_HALF_WIDTH


def circular_delta(a: float, b: float) -> float:
    """Signed smallest angle from b to a, in (-180, 180]."""
    return (a - b + 180.0) % 360.0 - 180.0


def direction_in_sector(actual_deg: float, center: float, half_width: float) -> bool:
    """True if an observed bearing falls inside the forecast sector."""
    if any(v is None or (isinstance(v, float) and math.isnan(v))
           for v in (actual_deg, center, half_width)):
        return False
    return abs(circular_delta(float(actual_deg) % 360.0, float(center))) <= float(half_width) + 1e-9


def _split_fragments(text: str) -> list[str]:
    """Break the sentence into clauses on '.', ',' and ';'."""
    return [f.strip() for f in re.split(r"[.,;]", text) if f.strip()]


def parse_wind_text(text: str | None) -> ForecastWind:
    """Parse one HKO forecast wind string into an ordinal category + sector."""
    if text is None or not str(text).strip():
        return ForecastWind(raw_text="", warnings=["empty input"])

    raw = re.sub(r"\s+", " ", str(text)).strip()
    result = ForecastWind(raw_text=raw)

    fragments = _split_fragments(raw)
    result.n_segments = len(fragments)

    base_ranges: list[tuple[int, int]] = []   # general-area forces
    exposed: list[int] = []                   # offshore / high-ground only
    primary: tuple[int, int] | None = None
    direction_bearings: list[float] | None = None
    direction_text: str | None = None

    for frag in fragments:
        is_caveat = bool(_CAVEAT.search(frag))
        is_exposed = bool(_EXPOSED.search(frag))
        # A clause naming offshore/high ground qualifies exposed terrain only.
        # HKO writes this both with and without a caveat word ("occasionally
        # force 5 offshore" and plain "force 5 offshore"), so exposure alone
        # routes it aside - but only once a general-area force is established,
        # so a leading clause is never discarded.
        is_exposed_qualifier = is_exposed and bool(base_ranges)
        has_timing = bool(_TIMING.search(frag))
        if _BECOMING.search(frag):
            result.has_change = True
        if _VARIABLE.search(frag):
            result.is_variable = True

        # --- force numbers -------------------------------------------------
        rng: tuple[int, int] | None = None
        m = _FORCE.search(frag)
        if m:
            lo = int(m.group(1))
            hi = int(m.group(2)) if m.group(2) else lo
            if not (0 <= lo <= 12 and 0 <= hi <= 12):
                result.warnings.append(f"force out of range in '{frag}'")
            else:
                rng = (min(lo, hi), max(lo, hi))
        else:
            # Fallback 1: HKO occasionally drops the word "force" before a bare
            # range, e.g. "East to southeast 3 to 4." - recognisable because a
            # direction word is present in the same clause, so a stray number
            # pair elsewhere in the sentence can't be mistaken for this.
            bm = _BARE_RANGE.search(frag)
            if bm and (_DIR_TOKEN.search(frag) or _DIR_PHRASE.search(frag)):
                lo, hi = int(bm.group(1)), int(bm.group(2))
                if 0 <= lo <= 12 and 0 <= hi <= 12:
                    rng = (min(lo, hi), max(lo, hi))
                    result.used_bare_range_fallback = True
            if rng is None:
                # Fallback 2: qualitative wording, e.g. "fresh northeasterly winds".
                for word, fr in QUALITATIVE_FORCE.items():
                    if re.search(rf"\b{word}\b", frag, re.I):
                        rng = fr
                        result.used_qualitative_fallback = True
                        break

        if rng is not None:
            if is_exposed_qualifier:
                exposed.append(rng[1])          # exposed-only: keep separate
            else:
                if base_ranges and (has_timing or _DIR_TOKEN.search(frag)):
                    # a later clause carrying its own timing or direction is an
                    # intra-day change even when "becoming" is absent
                    result.has_change = True
                base_ranges.append(rng)
                if primary is None:
                    primary = rng

        if is_exposed:
            result.has_exposed_caveat = True

        # --- direction -----------------------------------------------------
        if direction_bearings is None and not is_exposed_qualifier:
            pm = _DIR_PHRASE.search(frag)
            if pm:
                a, b = pm.group(1).lower(), pm.group(2).lower()
                if a in DIRECTION_BEARING and b in DIRECTION_BEARING:
                    direction_bearings = [DIRECTION_BEARING[a], DIRECTION_BEARING[b]]
                    direction_text = f"{a} to {b}"
            else:
                tm = _DIR_TOKEN.search(frag)
                if tm:
                    d = tm.group(1).lower()
                    if d in DIRECTION_BEARING:
                        direction_bearings = [DIRECTION_BEARING[d]]
                        direction_text = d

    if not base_ranges:
        if exposed:                      # only an exposed caveat carried a force
            result.warnings.append("only exposed-location force found")
        else:
            result.warnings.append("no force or qualitative descriptor found")
        return result

    result.parsed = True
    result.force_min = min(r[0] for r in base_ranges)
    result.force_max = max(r[1] for r in base_ranges)
    result.force_repr = (result.force_min + result.force_max) / 2.0
    result.primary_force_min, result.primary_force_max = primary  # type: ignore[misc]

    # Label for the team schema: category of the range midpoint, rounded half
    # UP (Python's round() rounds 4.5 to 4, so it is not used here).
    cat = FORCE_TO_CATEGORY[int(math.floor(result.force_repr + 0.5))]
    result.category = cat
    result.category_rank = CATEGORY_ORDER.index(cat)
    result.is_gale_or_above = result.force_max >= 8

    # continuous band [min, max): a hit means min <= observed < max
    result.expected_speed_min_kmh, result.expected_speed_max_kmh = band_edges(
        result.force_min, result.force_max)

    if exposed:
        result.exposed_force_max = max(exposed)

    if direction_bearings:
        c, hw = _sector(direction_bearings)
        result.direction_text = direction_text
        result.direction_center_deg = round(c, 2)
        result.direction_half_width_deg = round(hw, 2)
        result.has_direction = True

    return result


if __name__ == "__main__":
    demo = [
        "East to northeast force 4, occasionally force 5 offshore.",
        "Light winds force 2.",
        "East force 4 to 5, occasionally force 6 offshore and on high ground at first. "
        "Becoming north force 4 to 5 at night.",
        "Light winds, becoming southerly force 3 to 4 later.",
    ]
    for s in demo:
        r = parse_wind_text(s)
        print(f"\n{s}\n  -> force {r.force_min}-{r.force_max} ({r.category}), "
              f"{r.expected_speed_min_kmh}-{r.expected_speed_max_kmh} km/h, "
              f"dir={r.direction_text} center={r.direction_center_deg} hw={r.direction_half_width_deg}, "
              f"exposed={r.exposed_force_max}")
