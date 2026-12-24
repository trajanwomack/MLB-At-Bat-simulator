"""As-of-pitch features for the supervised pitch-selection model.

Daily historical statistics are frozen before the target date. Within-game
features see preceding events only. The source table must contain the complete
available event history, including automatic balls/strikes, before filtering.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


KEY = ["game_pk", "at_bat_number", "pitch_number"]
FEATURE_SOURCE_COLUMNS = [
    "game_date", *KEY, "pitcher", "batter", "pitch_type", "description",
    "stand", "p_throws", "balls", "strikes", "inning", "inning_topbot",
    "outs_when_up", "on_1b", "on_2b", "on_3b", "bat_score", "fld_score",
    "release_speed", "plate_x", "plate_z", "pfx_x", "pfx_z", "zone",
    "is_automatic_event", "pitch_type_eligible", "count_transition_status",
]
SWINGS = {
    "swinging_strike", "swinging_strike_blocked", "swinging_pitchout",
    "missed_bunt", "foul", "foul_tip", "foul_bunt", "bunt_foul_tip",
    "hit_into_play",
}
WHIFFS = {"swinging_strike", "swinging_strike_blocked", "swinging_pitchout", "missed_bunt"}
TAKES = {"ball", "blocked_ball", "called_strike", "hit_by_pitch", "pitchout", "intent_ball"}


@dataclass
class PitchFeatureBundle:
    """Aligned eligible rows, incremental blocks, and an as-of-date baseline."""

    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame
    blocks: dict[str, list[str]]
    categorical_columns: list[str]
    feature_definitions: dict[str, str]
    baseline_probabilities: pd.DataFrame
    baseline_probability_columns: dict[str, str]


def _number(frame, column):
    if column not in frame:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce").astype("float64")


def _text(frame, column):
    if column not in frame:
        return pd.Series("MISSING", index=frame.index)
    return frame[column].astype("string").fillna("MISSING").astype(str)


def _prior_daily(frame, keys, values):
    """Sum strictly earlier dates, including zero rows for unseen key/date pairs."""
    daily = pd.concat([frame[[*keys, "game_date"]], values], axis=1).groupby(
        [*keys, "game_date"], sort=True, observed=True, dropna=False,
    ).sum()
    if keys:
        prior = daily.groupby(level=list(range(len(keys))), sort=False).cumsum() - daily
    else:
        prior = daily.cumsum() - daily
    index = pd.MultiIndex.from_frame(frame[[*keys, "game_date"]]) if keys else pd.Index(frame.game_date)
    result = prior.reindex(index).reset_index(drop=True)
    result.index = frame.index
    return result


def _recent_pitcher_usage(frame, labels, physical, classes, prior, smoothing, window, seed=None):
    """Last physical pitches from prior dates and the same game, never another
    game on the target date. Ambiguous multi-game dates reset future windows.
    """
    lookup = {label: index for index, label in enumerate(classes)}
    codes = labels.map(lookup).fillna(-1).to_numpy(dtype="int16")
    physical = physical.to_numpy(dtype=bool)
    probabilities = np.empty((len(frame), len(classes)), dtype="float32")
    supports = np.zeros(len(frame), dtype="float32")
    known_supports = np.zeros(len(frame), dtype="float32")
    state: dict[object, deque] = {}
    if seed:
        state.update({p: deque(lookup.get(v,-1) for v in values) for p,values in seed.recent.items()})
    for _, day in frame.groupby("game_date", sort=False):
        day_updates = {}
        for (game, pitcher), game_rows in day.groupby(["game_pk", "pitcher"], sort=False):
            history = deque(state.get(pitcher, ()))
            counts = np.bincount([code for code in history if code >= 0], minlength=len(classes)).astype(float)
            new_codes = []
            for row in game_rows.index:
                known = counts.sum()
                probabilities[row] = (counts + smoothing * prior[row]) / (known + smoothing)
                supports[row], known_supports[row] = len(history), known
                if physical[row]:
                    code = codes[row]
                    if len(history) == window:
                        removed = history.popleft()
                        if removed >= 0:
                            counts[removed] -= 1
                    history.append(code)
                    if code >= 0:
                        counts[code] += 1
                    new_codes.append(code)
            day_updates.setdefault(pitcher, []).append(new_codes)
        for pitcher, games in day_updates.items():
            if len(games) > 1:
                # Game IDs do not establish chronological doubleheader ordering.
                state[pitcher] = deque()
            else:
                history = state.setdefault(pitcher, deque())
                history.extend(games[0])
                while len(history) > window:
                    history.popleft()
    return probabilities, supports, known_supports


def build_pitch_features(
    events: pd.DataFrame,
    *,
    pitch_classes: Sequence[str],
    pitch_type_mapping: Mapping[str, str] | None = None,
    smoothing: float = 20.0,
    recent_window: int = 50,
    include_batter: bool = True,
    pitcher_seed=None,
) -> PitchFeatureBundle:
    """Build four cumulative feature blocks with a caller-owned label taxonomy.

    ``pitch_type_mapping`` must be learned on the training period only. Raw
    valid codes absent from it map to OTHER when that class is present, otherwise
    they are ineligible targets. Supply the same mapping/classes at training and
    prediction time. PO/UN/UNKNOWN and missing codes are always ineligible.
    Missing current measurements are harmless: only lagged measurements enter X.
    No entire-season profile table is used. The function does not mutate events.
    Set include_batter=False to skip the unused legacy batter block when
    replaying the frozen sequence model.
    """
    classes = list(pitch_classes)
    if not classes or len(set(classes)) != len(classes) or any(not isinstance(c, str) or not c for c in classes):
        raise ValueError("pitch_classes must be distinct nonempty strings")
    if smoothing <= 0 or not np.isfinite(smoothing) or recent_window < 1:
        raise ValueError("smoothing must be positive and recent_window at least one")
    mapping = ({str(key).strip().upper(): value for key, value in pitch_type_mapping.items()}
               if pitch_type_mapping is not None else {c: c for c in classes})
    if not set(mapping.values()).issubset(classes):
        raise ValueError("pitch_type_mapping values must be in pitch_classes")
    required = {"game_date", *KEY, "pitcher", "batter", "pitch_type", "description", "balls", "strikes"}
    missing = required - set(events)
    if missing:
        raise ValueError(f"Missing feature source columns: {sorted(missing)}")
    frame = events[[c for c in FEATURE_SOURCE_COLUMNS if c in events]].copy()
    frame["game_date"] = pd.to_datetime(frame.game_date, errors="raise").dt.normalize()
    if frame[["game_date", *KEY, "pitcher", "batter"]].isna().any().any():
        raise ValueError("Feature chronology and player keys must not be missing")
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate pitch-event keys")
    frame = frame.sort_values(["game_date", *KEY], kind="stable").reset_index(drop=True)
    frame["pitch_type"] = frame.pitch_type.astype("string").str.strip().str.upper().replace("", pd.NA)
    labels = frame.pitch_type.map(mapping).astype("string")
    valid_code = frame.pitch_type.notna() & ~frame.pitch_type.isin({"PO", "UN", "UNKNOWN"})
    if "OTHER" in classes:
        labels = labels.fillna("OTHER")
    labels = labels.where(valid_code)
    automatic = frame.description.isin({"automatic_ball", "automatic_strike"})
    if "is_automatic_event" in frame:
        automatic |= frame.is_automatic_event.fillna(False).astype(bool)
    physical = ~automatic
    modeled_history = labels.notna() & physical
    eligible = modeled_history.copy()
    if "pitch_type_eligible" in frame:
        eligible &= frame.pitch_type_eligible.fillna(False).astype(bool)
    if "count_transition_status" in frame:
        eligible &= frame.count_transition_status.ne("inconsistent").fillna(True)
    eligible &= _number(frame, "balls").between(0, 3) & _number(frame, "strikes").between(0, 2)

    columns = {}
    blocks = {name: [] for name in ["core", "pitcher", "sequence", "batter"]}
    categories = []
    definitions = {}

    def add(block, name, values, definition, categorical=False):
        series = pd.Series(values, index=frame.index)
        if categorical:
            columns[name] = series.astype("string").fillna("MISSING").astype(str)
            categories.append(name)
        else:
            columns[name] = pd.to_numeric(series, errors="coerce").astype("float32")
        blocks[block].append(name)
        definitions[name] = definition

    add("core", "pitcher_id", _text(frame, "pitcher"), "Pitcher identity known before the pitch.", True)
    add("core", "batter_hand", _text(frame, "stand"), "Current batter's batting side.", True)
    add("core", "pitcher_hand", _text(frame, "p_throws"), "Current pitcher's throwing side.", True)
    frame["_count"] = _text(frame, "balls") + "-" + _text(frame, "strikes")
    add("core", "count", frame._count, "Pre-pitch balls-strikes count.", True)
    add("core", "inning_half", _text(frame, "inning_topbot"), "Top or bottom of inning.", True)
    for source, name in [("balls", "balls"), ("strikes", "strikes"), ("inning", "inning"),
                         ("outs_when_up", "outs"), ("pitch_number", "pa_pitch_number")]:
        add("core", name, _number(frame, source), f"Pre-pitch context from {source}.")
    for base in [1, 2, 3]:
        value = _number(frame, f"on_{base}b")
        add("core", f"on_base_{base}", value.notna() & value.ne(0), "Runner occupies base before pitch.")
    add("core", "pitcher_score_lead", _number(frame, "fld_score") - _number(frame, "bat_score"),
        "Pitcher's team score minus batting team's score before pitch.")

    indicators = pd.DataFrame({c: (labels.eq(c).fillna(False) & physical).astype("float32") for c in classes})
    global_counts = _prior_daily(frame, [], indicators).to_numpy(dtype="float32")
    if pitcher_seed:
        if not frame.game_date.dt.year.eq(2026).all():
            raise ValueError("Expected 2026 targets")
        global_counts = global_counts + pitcher_seed.tables["global"][()]
    global_total = global_counts.sum(axis=1)
    global_prior = (global_counts + smoothing / len(classes)) / (global_total[:, None] + smoothing)
    pitcher_counts = _prior_daily(frame, ["pitcher"], indicators).to_numpy(dtype="float32")
    if pitcher_seed:
        pitcher_counts += pd.DataFrame.from_dict({k[0]:v for k,v in pitcher_seed.tables["pitcher"].items()}, orient="index").reindex(frame.pitcher).fillna(0).to_numpy()
    pitcher_total = pitcher_counts.sum(axis=1)
    pitcher_prior = (pitcher_counts + smoothing * global_prior) / (pitcher_total[:, None] + smoothing)
    frame["_hand"] = _text(frame, "stand")
    hand_counts = _prior_daily(frame, ["pitcher", "_hand"], indicators).to_numpy(dtype="float32")
    if pitcher_seed:
        hand_counts += pd.DataFrame.from_dict(pitcher_seed.tables["hand"], orient="index").reindex(pd.MultiIndex.from_frame(frame[["pitcher","_hand"]])).fillna(0).to_numpy()
    hand_total = hand_counts.sum(axis=1)
    hand_prior = (hand_counts + smoothing * pitcher_prior) / (hand_total[:, None] + smoothing)
    baseline_columns = {}
    for index, code in enumerate(classes):
        name = f"pitcher_prior_prob_{code}"
        baseline_columns[code] = name
        add("pitcher", name, pitcher_prior[:, index], "Prior-date pitcher's repertoire share; shrinkage to prior-date league share.")
        add("pitcher", f"pitcher_hand_prior_prob_{code}", hand_prior[:, index],
            "Prior-date handedness repertoire share; shrinkage to pitcher's overall prior-date share.")
    add("pitcher", "pitcher_prior_support", pitcher_total, "Prior-date modeled pitches by pitcher.")
    add("pitcher", "pitcher_hand_prior_support", hand_total, "Prior-date modeled pitches vs this batting side.")
    game_pitcher = [frame.game_pk, frame.pitcher]
    load = physical.astype(int).groupby(game_pitcher, sort=False).cumsum() - physical.astype(int)
    add("pitcher", "pitcher_game_pitch_load", load, "Preceding physical events by pitcher in this game; automatic events excluded.")
    appearances = frame.loc[physical, ["pitcher", "game_date"]].drop_duplicates().sort_values(["pitcher", "game_date"])
    appearances["_rest"] = appearances.groupby("pitcher").game_date.diff().dt.days
    rest = frame[["pitcher", "game_date"]].merge(appearances, on=["pitcher", "game_date"], how="left", sort=False)._rest
    add("pitcher", "pitcher_days_since_appearance", rest, "Days since preceding observed appearance date; first observed appearance unknown.")
    encounters = frame[["game_pk", "pitcher", "batter", "at_bat_number"]].drop_duplicates()
    encounters["_encounters"] = encounters.groupby(["game_pk", "pitcher", "batter"], sort=False).cumcount()
    encounters = frame[["game_pk", "pitcher", "batter", "at_bat_number"]].merge(
        encounters, on=["game_pk", "pitcher", "batter", "at_bat_number"], how="left", sort=False)._encounters
    add("pitcher", "prior_matchup_pa_this_game", encounters, "Earlier distinct PAs between this pitcher and batter in this game.")

    groups = frame.groupby(["game_pk", "at_bat_number"], sort=False)
    add("sequence", "previous_pitch_type", groups.pitch_type.shift(), "Previous recorded event's raw pitch code within this PA; automatic events may have no code.", True)
    add("sequence", "previous_pitch_result", groups.description.shift(), "Previous recorded event's description within this PA, including automatic events.", True)
    same_pitcher = groups.pitcher.shift().eq(frame.pitcher)
    add("sequence", "previous_pitcher_same", same_pitcher, "Whether preceding event in the PA was thrown by the current pitcher.")
    for source in ["release_speed", "plate_x", "plate_z", "pfx_x", "pfx_z"]:
        values = _number(frame, source).groupby([frame.game_pk, frame.at_bat_number], sort=False).shift()
        add("sequence", f"previous_{source}", values, "Previous recorded event's measured value within this PA only.")
    recent, recent_support, recent_known = _recent_pitcher_usage(
        frame, labels, physical, classes, pitcher_prior, smoothing, recent_window, pitcher_seed,
    )
    for index, code in enumerate(classes):
        add("sequence", f"pitcher_recent{recent_window}_prob_{code}", recent[:, index],
            "Prior physical-pitch window from earlier dates and current game only; shrunk to prior-date pitcher repertoire. Ambiguous multi-game dates reset later windows.")
    add("sequence", f"pitcher_recent{recent_window}_support", recent_support, "Number of physical pitches in eligible prior window, including unmapped codes.")
    add("sequence", f"pitcher_recent{recent_window}_known_support", recent_known, "Number of mapped pitch classes in prior physical window.")

    swing = frame.description.isin(SWINGS)
    known_result = swing | frame.description.isin(TAKES)
    zone = _number(frame, "zone")
    outside = zone.between(11, 14)
    valid = modeled_history & known_result
    outcomes = pd.DataFrame({
        "pitches": valid.astype("float32"),
        "swings": (valid & swing).astype("float32"),
        "whiffs": (valid & frame.description.isin(WHIFFS)).astype("float32"),
        "outside": (valid & outside).astype("float32"),
        "chases": (valid & outside & swing).astype("float32"),
    })

    def batter_rates(values, keys, suffix):
        batter = _prior_daily(frame, ["batter", *keys], values)
        league = _prior_daily(frame, keys, values)
        for name, numerator, denominator in [
            ("swing", "swings", "pitches"), ("whiff", "whiffs", "swings"),
            ("chase", "chases", "outside"),
        ]:
            prior_rate = (league[numerator] + 1) / (league[denominator] + 2)
            rate = (batter[numerator] + smoothing * prior_rate) / (batter[denominator] + smoothing)
            add("batter", f"batter_{name}_rate_{suffix}", rate,
                f"Strictly prior-date batter {numerator}/{denominator}; shrink to matching prior-date league Beta(1,1) rate.")
            if name == "whiff":
                add("batter", f"batter_contact_rate_{suffix}", 1 - rate,
                    "One minus prior-date whiff-per-swing rate; fouls and balls in play count as contact.")
        for name in ["pitches", "swings", "outside"]:
            add("batter", f"batter_{name}_support_{suffix}", batter[name], "Prior-date denominator support for this marginal batter group.")

    # All candidate classes are exposed. The current target never selects a rate.
    if include_batter:
        for code in classes:
            batter_rates(outcomes.mul(labels.eq(code).fillna(False).astype(int), axis=0), [], code)
        # Marginal counts complement pitch-type vectors without a sparse
        # batter x pitch type x count interaction in the first sprint.
        batter_rates(outcomes, ["_count"], "count")

    selected = np.flatnonzero(eligible.to_numpy(dtype=bool))
    X = pd.DataFrame(columns).iloc[selected].reset_index(drop=True)
    y = labels.iloc[selected].reset_index(drop=True).rename("pitch_type")
    metadata = frame[["game_date", *KEY, "pitcher", "batter", "pitch_type"]].rename(
        columns={"pitch_type": "raw_pitch_type"},
    ).iloc[selected].reset_index(drop=True)
    baseline = pd.DataFrame(pitcher_prior[selected], columns=classes)
    return PitchFeatureBundle(X, y, metadata, blocks, categories, definitions, baseline, baseline_columns)
