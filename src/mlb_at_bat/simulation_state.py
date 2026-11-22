"""Immutable plate-appearance counts and event transitions.

This engine terminates a PA at ball in play, walk, HBP or strikeout. It leaves
outs, runner advancement and scoring to a future game-resolution component.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
from numbers import Integral, Real
from types import MappingProxyType
from typing import Mapping


class PitchResult(str, Enum):
    BALL = "ball"
    CALLED_STRIKE = "called_strike"
    SWINGING_STRIKE = "swinging_strike"
    FOUL = "foul"
    FOUL_BUNT = "foul_bunt"
    FOUL_TIP = "foul_tip"
    IN_PLAY = "in_play"
    HIT_BY_PITCH = "hit_by_pitch"
    AUTOMATIC_BALL = "automatic_ball"
    AUTOMATIC_STRIKE = "automatic_strike"


class PAOutcome(str, Enum):
    WALK = "walk"
    STRIKEOUT = "strikeout"
    BALL_IN_PLAY = "ball_in_play"
    HIT_BY_PITCH = "hit_by_pitch"


AUTOMATIC_RESULTS = frozenset({PitchResult.AUTOMATIC_BALL, PitchResult.AUTOMATIC_STRIKE})
PHYSICAL_RESULTS = tuple(result.value for result in PitchResult if result not in AUTOMATIC_RESULTS)
MEASUREMENT_FIELDS = frozenset({"release_speed", "plate_x", "plate_z", "pfx_x", "pfx_z"})


def _integer(name: str, value, minimum: int = 0, maximum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")


def _freeze(value):
    """Copy JSON-like historical aggregates into recursively immutable values."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Historical snapshot keys must be strings")
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, bool, Integral)):
        return value
    if isinstance(value, Real) and math.isfinite(value):
        return float(value)
    raise ValueError("Historical snapshot must contain finite JSON-like aggregates")


@dataclass(frozen=True)
class PitchCharacteristics:
    """Measurements supplied independently by a future physical-pitch generator."""

    release_speed: float
    plate_x: float
    plate_z: float
    pfx_x: float
    pfx_z: float

    def __post_init__(self):
        for name in MEASUREMENT_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite numeric data")
        if self.release_speed <= 0:
            raise ValueError("release_speed must be positive")


@dataclass(frozen=True)
class PitchRecord:
    pitch_type: str | None
    result: PitchResult
    characteristics: PitchCharacteristics | None = None
    source_description: str | None = None
    pitcher_id: int | None = None

    def __post_init__(self):
        if self.pitcher_id is not None:
            _integer('pitcher_id', self.pitcher_id, 1)
        object.__setattr__(self, "result", PitchResult(self.result))
        if self.result in AUTOMATIC_RESULTS:
            if self.pitch_type is not None or self.characteristics is not None:
                raise ValueError("Automatic count events have no physical pitch or measurements")
        elif not isinstance(self.pitch_type, str) or not self.pitch_type.strip():
            raise ValueError("Physical results require a nonempty pitch_type")
        if self.characteristics is not None and not isinstance(self.characteristics, PitchCharacteristics):
            raise ValueError("characteristics must be PitchCharacteristics or None")
        description = self.source_description
        if self.result in AUTOMATIC_RESULTS:
            if description is not None and description != self.result.value:
                raise ValueError("Automatic source description must match the count event")
            object.__setattr__(self, "source_description", self.result.value)
        elif description is not None:
            if not isinstance(description, str) or not description.strip():
                raise ValueError("source_description must be a nonempty string or None")
            from .pitch_result_labels import DESCRIPTION_TO_RESULT
            description = description.strip().lower()
            # These exceptional descriptions are permitted only for observed
            # prior context; they are not ordinary Model 2 training targets.
            mapping = {**DESCRIPTION_TO_RESULT, 'pitchout': 'ball',
                       'swinging_pitchout': 'swinging_strike', 'foul_pitchout': 'foul'}
            if mapping.get(description) != self.result.value:
                raise ValueError("source_description is incompatible with the pitch-result label")
            object.__setattr__(self, "source_description", description)


@dataclass(frozen=True)
class PAState:
    pitcher_id: int
    batter_id: int
    balls: int = 0
    strikes: int = 0
    pitcher_hand: str = "R"
    batter_hand: str = "R"
    inning: int = 1
    inning_half: str = "Top"
    outs: int = 0
    occupied_bases: tuple[bool, bool, bool] = (False, False, False)
    pitcher_score_lead: int = 0
    physical_pitches_today: int = 0
    prior_matchup_pa: int = 0
    event_depth: int = 0
    history: tuple[PitchRecord, ...] = ()
    historical_snapshot: Mapping[str, object] = field(default_factory=dict, repr=False)
    terminal_outcome: PAOutcome | None = None

    def __post_init__(self):
        for name in ("pitcher_id", "batter_id", "inning"):
            _integer(name, getattr(self, name), 1)
        for name in ("physical_pitches_today", "prior_matchup_pa", "event_depth"):
            _integer(name, getattr(self, name))
        _integer("outs", self.outs, maximum=2)
        if isinstance(self.pitcher_score_lead, bool) or not isinstance(self.pitcher_score_lead, Integral):
            raise ValueError("pitcher_score_lead must be an integer")
        if self.pitcher_hand not in {"L", "R"} or self.batter_hand not in {"L", "R"}:
            raise ValueError("Current batting/throwing hands must be L or R")
        if self.inning_half not in {"Top", "Bot"}:
            raise ValueError("inning_half must be Top or Bot")
        bases = tuple(self.occupied_bases)
        if len(bases) != 3 or any(not isinstance(value, bool) for value in bases):
            raise ValueError("occupied_bases must contain exactly three booleans")
        object.__setattr__(self, "occupied_bases", bases)
        history = tuple(self.history)
        if any(not isinstance(item, PitchRecord) for item in history):
            raise ValueError("history must contain PitchRecord values")
        if len(history) > self.event_depth:
            raise ValueError("event_depth cannot be smaller than retained history")
        if sum(item.result not in AUTOMATIC_RESULTS and item.pitcher_id in (None, self.pitcher_id)
               for item in history) > self.physical_pitches_today:
            raise ValueError("Physical workload cannot be smaller than retained physical history")
        object.__setattr__(self, "history", history)
        object.__setattr__(self, "historical_snapshot", _freeze(self.historical_snapshot))
        terminal = PAOutcome(self.terminal_outcome) if self.terminal_outcome is not None else None
        object.__setattr__(self, "terminal_outcome", terminal)
        _integer("balls", self.balls, maximum=4 if terminal == PAOutcome.WALK else 3)
        _integer("strikes", self.strikes, maximum=3 if terminal == PAOutcome.STRIKEOUT else 2)
        if terminal == PAOutcome.WALK and self.balls != 4:
            raise ValueError("A walk must have four balls")
        if terminal == PAOutcome.STRIKEOUT and self.strikes != 3:
            raise ValueError("A strikeout must have three strikes")
        immediate = {PitchResult.IN_PLAY: PAOutcome.BALL_IN_PLAY,
                     PitchResult.HIT_BY_PITCH: PAOutcome.HIT_BY_PITCH}
        if any(item.result in immediate for item in history[:-1]):
            raise ValueError("History cannot continue after an immediately terminal PA event")
        if history:
            last = history[-1].result
            if last in immediate and terminal != immediate[last]:
                raise ValueError("Terminal result in history must match the state's terminal outcome")
            if terminal == PAOutcome.WALK and last not in {PitchResult.BALL, PitchResult.AUTOMATIC_BALL}:
                raise ValueError("Walk history must end with a ball")
            if terminal == PAOutcome.STRIKEOUT and last not in {
                PitchResult.CALLED_STRIKE, PitchResult.SWINGING_STRIKE, PitchResult.FOUL_TIP,
                PitchResult.FOUL_BUNT, PitchResult.AUTOMATIC_STRIKE,
            }:
                raise ValueError("Strikeout history must end with a third-strike event")

    @property
    def terminal(self) -> bool:
        return self.terminal_outcome is not None


def advance_state(
    state: PAState,
    result: PitchResult | str,
    *,
    pitch_type: str | None = None,
    characteristics: PitchCharacteristics | None = None,
    source_description: str | None = None,
) -> PAState:
    """Apply one event, preserving the input and unresolved game context.

    Foul tips are strikes. An ordinary foul with two strikes leaves the count
    unchanged; a foul bunt with two strikes is strike three. A strikeout ends
    the PA here, but an uncaught third strike requires external base/out rules.
    """
    if state.terminal:
        raise ValueError("Cannot advance a terminal plate appearance")
    record = PitchRecord(pitch_type, PitchResult(result), characteristics, source_description, state.pitcher_id)
    balls, strikes, terminal = state.balls, state.strikes, None
    if record.result in {PitchResult.BALL, PitchResult.AUTOMATIC_BALL}:
        balls += 1
        if balls == 4:
            terminal = PAOutcome.WALK
    elif record.result == PitchResult.FOUL:
        strikes = min(2, strikes + 1)
    elif record.result in {PitchResult.CALLED_STRIKE, PitchResult.SWINGING_STRIKE,
                           PitchResult.FOUL_BUNT, PitchResult.FOUL_TIP, PitchResult.AUTOMATIC_STRIKE}:
        strikes += 1
        if strikes == 3:
            terminal = PAOutcome.STRIKEOUT
    elif record.result == PitchResult.HIT_BY_PITCH:
        terminal = PAOutcome.HIT_BY_PITCH
    elif record.result == PitchResult.IN_PLAY:
        terminal = PAOutcome.BALL_IN_PLAY
    return replace(state, balls=balls, strikes=strikes, terminal_outcome=terminal,
                   physical_pitches_today=state.physical_pitches_today + int(record.result not in AUTOMATIC_RESULTS),
                   event_depth=state.event_depth + 1, history=state.history + (record,))
