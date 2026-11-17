# Sprint 2 implementation plan

The target is `P(physical pitch result | selected pitch type, pre-pitch context,
observed history)`. Model 2 is fitted independently of Model 1, using the type
actually thrown in historical training. The integration layer samples Model 1's
type and passes that type to Model 2. It does not substitute guessed types into
historical training labels.

1. Audit all source descriptions and event exceptions. Keep rule-significant
   foul subtypes distinct. Exclude unknown/conflicting outcomes explicitly and
   retain records needed for historical sequencing. Conservatively exclude the
   known suspended/resumed game 824912 from Sprint 2 histories and targets;
   do not alter original game tables or Sprint 1 reports.
2. Build chronological context → selected pitch → pitcher history → batter
   history → sequencing ablations. Reuse Sprint 1 feature helpers without
   changing its model. Freeze cross-game statistics before each date and shift
   within-game features before observing the current result. Add shrinkage and
   denominator support for sparse observations; prohibit current measured pitch
   characteristics and resulting events from model inputs.
3. Benchmark train/validation subsets, then fit bounded CatBoost experiments
   on March–July. Select using August log loss with a 0.001 simplicity tolerance;
   evaluate the selected frozen model once on September. Save all weights and
   per-event outputs privately, exporting whitelisted aggregates only.
4. Implement immutable PA state transitions, typed model/feature/generator
   protocols, reproducible sampling and mock integration. Keep batted-ball,
   baserunner and uncaught-third-strike game resolution separate. Stop when a
   required simulated measurement or feature history cannot be supplied.
5. Extend the existing CLI, add an optional local report dashboard, and add
   VS Code review cells. Report-only mode requires no trained binaries. Private
   prediction mode requires explicit accessible model artifacts and prepared
   inputs; it never invents predictions or downloads weights.
6. Run the complete test suite, source/model/input hash checks and Git artifact
   guards. Preserve existing models and source datasets. Commit source, tests,
   documentation and safe aggregate reports only.

September was already examined for Model 1. Model 2's September evaluation is
its own final test, not an untouched validation of the eventual combined
simulator. Closed-loop predictive quality will require additional evaluation
and the missing characteristic/history and batted-ball components.

The original Sprint 1 archive has been moved from the workspace download area
into ignored private model storage, preserving its bytes. No model archive or
weight download will be provided as a Sprint 2 deliverable.
