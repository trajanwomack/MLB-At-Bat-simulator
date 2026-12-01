# Prediction and simulation architecture

```mermaid
flowchart TD
    Logs[Immutable Statcast event tables] --> Labels[Audited pitch-result labels and exclusions]
    Logs --> History[Earlier-date aggregates and preceding-event context]
    Labels --> History
    History --> M1[Model 1: pitch selection]
    History --> M2[Model 2: pitch result]
    Actual[Actual observed pitch type in training] --> M2
    State[Immutable PA state and observed historical snapshot] --> F1[Selection feature provider]
    F1 --> P1[Model 1 probabilities]
    M1 --> P1
    P1 --> Sample[Seeded pitch-class sampling]
    Sample --> Resolve[Explicit native pitch-type resolver]
    Resolve --> F2[Result feature provider with selected native type]
    State --> F2
    F2 --> P2[Model 2 probabilities]
    M2 --> P2
    P2 --> Outcome[Seeded physical-result sampling]
    Generator --> Rules[Count and terminal-PA rule engine]
    Rules --> Updated[Updated replicate-local state]
    Updated --> Gate{Required next inputs available?}
    Gate -->|yes| F1
    Gate -->|no| Stop[Explicit dependency error]
    Outcome --> Generator[Training-only conditional joint details and source subtype]
    Rules --> Terminal[Walk / strikeout / HBP / unresolved ball in play]
    Terminal -.-> Resolver[Future batted-ball and runner/out resolver]
    M1 --> Aggregate[Safe aggregate reports]
    M2 --> Aggregate
    Aggregate --> Dashboard[Optional local report-only dashboard and VS Code EDA]
```

Models are independently fitted. Historical Model 2 training uses the observed
pitch type; simulation uses a native type resolved from Model 1's sampled class.
In particular, a grouped `OTHER` class is not a physical pitch specification.

The supplied infrastructure validates distributions, class order and input
dependencies, samples with reproducible generators, and advances baseball
counts. Mock providers validate orchestration without accessing trained weights.
It does not establish trained-model closed-loop predictive quality.

The historical feature builders require complete observed history. Sprint 2.1
adds a direct feature-history provider bound to an observed context, with cached
prior-date statistics and replicate-local sequence updates. It creates no fake
labeled queries. General counterfactual matchup queries and live ingestion are
separate future capabilities. Previous measurements and raw Statcast subtypes
are generated jointly from one compatible training observation after the coarse
result, for use by the following prediction. They do not enter current Model 2
inputs. The empirical joint path is operational but not a validated physics
generator, and zero-support native/result cells fail explicitly.
First-pitch structural missingness and
automatic-event missingness are distinct from missing simulated measurements.

Each Monte Carlo replicate owns its sampled sequence and workload counters.
Observed historical snapshots remain immutable and shared; simulated results
never become new observed training statistics. PA terminal states do not by
themselves resolve runner advancement, outs or score. Uncaught-third-strike
and batted-ball game resolution remain explicit future responsibilities.

Model weights, full predictions and prepared historical examples remain in
private ignored `data/models/`. Only approved aggregate metrics, reliability
bins, counts, feature importances, code and tests enter Git. No weights are
published or fetched automatically. The pre-commit artifact guard inspects
staged index content, including disguised binary signatures and archives.

## Expanded validation and local visualization

```mermaid
flowchart LR
  Logs[Immutable season tables] --> Cohort[Fixed September 0–0 PA sample]
  Cohort --> Checkpoints[Bounded workers and private checkpoints]
  Checkpoints --> Frozen[Frozen two-model PA engine]
  Logs --> Real[Observed-history feature queries]
  Real --> Score[Model 1 and actual-pitch Model 2 scoring]
  Frozen --> Audit[Length, counts, failures and donor diagnostics]
  Score --> Audit
  Audit --> Reports[Approved aggregates and clustered uncertainty]
  Catalog[Observed matchup catalog] --> UI[Local pitcher / hitter selectors]
  UI --> Frozen
  Frozen --> Trace[Private per-pitch trace]
  Trace --> Display[Separate schematic display coordinates]
  Display --> Scene[Rotatable 3D batter and numbered pitch markers]
```

Display coordinates have no edge back into features, state or model inputs.
The dashboard distinguishes sampled PA-ending probabilities from measured
historical accuracy. Arbitrary counterfactual matchups and hit/out resolution
remain outside the supported historical-query interface. Expanded validation
preserves the original policies and uses September as a reused diagnostic.

## Independent custom matchup queries

```mermaid
flowchart LR
  Request[Typed player IDs, cutoff and situation] --> Init[Fresh appearance or verified game evidence]
  Catalog[Verified identity and handedness catalog] --> Init
  History[Immutable observed season history] --> M1[Original Model 1 snapshots]
  History --> M2[Original Model 2 snapshots]
  M1 --> Shared[Shared frozen feature formulas]
  M2 --> Shared
  Init --> Shared
  Shared --> Select[Frozen pitch selection]
  Select --> Result[Frozen pitch result]
  Result --> Details[Unchanged conditional joint details]
  Details --> State[PA state update]
  State --> Shared
```

Recorded queries and constructed scenarios share formulas, not fabricated target
rows. Player support is independent of prior head-to-head encounters. The
selection model distinguishes batting side; the result model additionally uses
hitter identity/history. See [custom-matchup policies](custom-matchups.md).
