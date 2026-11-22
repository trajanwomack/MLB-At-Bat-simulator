# Conditional empirical pitch details

`EmpiricalJointDetails` supplies the previous-pitch details required by the
frozen models during repeated-pitch simulation. It does not refit either model
or change their schemas. It samples details **after** Model 2 samples its coarse
physical result:

`P(type | context) × P(result | type, context) × P(details, subtype | result, type, context)`

This is a statistical factorization, not evidence of a validated physical
trajectory/contact model. Generated current-pitch measurements never enter
the frozen current-result classifier. They become available only to subsequent
pitch history.

## Joint donors and time boundaries

Each donor contains one complete observed vector—`release_speed`, `plate_x`,
`plate_z`, `pfx_x`, `pfx_z`—and that same event's raw `description`. Coordinates
and movement are in feet; release speed is in mph. The full vector/subtype is
sampled together, preserving the observed relationships among measurements.
No component is drawn independently or replaced with an arbitrary constant.

Donors must pass the existing pitch-result label audit, have five finite
measurements and positive release speed, and have a known L/R throwing hand.
The known resumed game 824912, pitchouts, automatic events, incompatible event
metadata and unknown target types are excluded. Source tables are never edited.

`train_end` is exclusive (default August 1, 2026). The actual donor cutoff is
the earlier of `train_end` and the supplied query date; same-date observations
are excluded. A provider created at an earlier cutoff never expands its pool
when used for a later query. Sampling for an earlier query filters the retained
pool again. Thus validation/test observations are never donors, and a query
before the training cutoff cannot borrow later training observations.

## Support and fallback policy

The default support threshold is 20. The first qualifying group is selected:

| Tier | Matching fields |
| --- | --- |
| `pitcher_native_result_count_hands` | Pitcher, native pitch type, coarse result, balls/strikes, throwing hand, batting hand |
| `pitcher_native_result_hands` | Pitcher, native type, result, throwing hand, batting hand |
| `native_result_count_hands` | Native type, result, balls/strikes, throwing hand, batting hand |
| `native_result_hands` | Native type, result, throwing hand, batting hand |
| `native_result_pitcher_hand` | Native type, result, throwing hand |

Pitch type, coarse result and throwing hand are **hard constraints** at every
tier. Borrowing opposite-arm movement or another pitch's velocity is not an
automatic fallback. Count and batter-hand matching can be relaxed explicitly
through the listed tiers; these relaxations are recorded.

If no group reaches 20, `allow_sparse=True` permits sampling the broadest
compatible group with one or more observations. Such a draw is marked
`sparse_fallback=True`; repeatedly sampling one observed vector is not evidence
of a well-supported distribution. Set `allow_sparse=False` to stop instead.
Zero compatible donors always raises `GenerationUnavailable`.

This matters for rare combinations. The training data has no complete donors
for some native/result pairs, including slow-curve (`CS`) foul bunts/foul tips
and some knuckleball (`KN`) outcomes. Frozen models can assign nonzero
probability to unsupported combinations. The core runner must report these
failed attempts, including their probability mass/frequency where measured;
it must not remove the result, renormalize probabilities or invent an ending.

## API and trace

```python
from mlb_at_bat.conditional_generation import EmpiricalJointDetails

details = EmpiricalJointDetails(events, query_date="2026-09-01", min_support=20)
# Used by the orchestration layer AFTER sampling the result:
generated = details.sample(state, native_type, coarse_result, rng)
```

The returned frozen `GeneratedPitchDetails` contains `PitchCharacteristics`, a
compatible `source_description`, tier, support, native type, exclusive cutoff,
and flags for generated values, sparse fallback, and retained count/batter-hand/
pitcher matching. `.metadata` exposes those fields without donor row IDs. The
bound `.generate_details(...)` method implements the orchestration protocol.
Raw descriptions always map back to the sampled coarse outcome. A blocked ball
remains a `ball`; missed bunts and blocked swinging strikes remain
`swinging_strike`; a `bunt_foul_tip` is a strike, not an ordinary foul bunt.

`OTHER` is not a physical pitch type. Resolve a grouped Model 1 class through
the simulator's explicit native-code policy first. In the frozen Model 1
training snapshot, the singleton pool is `OTHER → CS`. That policy does not
establish that every future unknown pitch is a slow curve.

## Interpretation and privacy

The policy enforces observed vector/subtype and arm/type/result compatibility;
it does not assert that an observed donor predicts a new pitcher's exact
trajectory. Fallbacks across pitchers can change velocity/movement distributions,
and dropping count or batting side can change context. These approximation
frequencies must accompany simulation validation. Called-strike donors may
include measured locations outside a conventional zone because umpire calls
and measured coordinates are not identical; no artificial zone correction is
applied.

Donor banks and detailed traces remain in secure memory or private ignored
storage. Only aggregate coverage, support, fallback and failure summaries may
be versioned. No weights, donor rows, or per-pitch prediction traces are
published or downloaded.
