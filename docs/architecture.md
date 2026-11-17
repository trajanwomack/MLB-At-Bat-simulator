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
    Outcome --> Rules[Count and terminal-PA rule engine]
    Rules --> Updated[Updated replicate-local state]
    Updated --> Gate{Required next inputs available?}
    Gate -->|yes| F1
    Gate -->|no| Stop[Explicit dependency error]
    Generator[Future realistic characteristics generator] -.-> Updated
    Description[Explicit raw-description subtype resolver] -.-> Updated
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

The historical feature builders require complete observed history. An online
history/query feature service is a future component. Sprint 1 and optional
Sprint 2 sequencing inputs include previous measurements; simulated physical
pitches must receive those from a compatible characteristics generator before
they can supply the next forecast. Sprint 1 also uses the previous raw Statcast
description, which cannot be reconstructed uniquely from every merged Model 2
outcome. A compatible subtype resolver is required for that history field.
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
