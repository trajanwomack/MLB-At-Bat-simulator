# Interactive matchup explorer

Install `pip install -e '.[model,dashboard]'`, then launch:

```bash
streamlit run scripts/model_dashboard.py
```

Choose **Matchup explorer** in the sidebar. Select a pitcher, a hitter from that
pitcher's available historical opponents, and a recorded September starting
context. Choose a repetition count and seed, then press **Simulate selected
matchup**. Local game tables and both private models must be installed. Browsing
players does not load weights; the explicit button does. Missing artifacts or
unsupported events produce a clear error and no fabricated predictions.

The context supplies the true date, handedness, inning/half, outs, occupied bases,
score differential, workload, rest and historical profiles. No current-pitch
location is requested: it would not be a legitimate input to these models.
Arbitrary new pitcher–hitter combinations are not supported by the current
historical feature provider. Full pitch-result eligibility is rechecked before
execution, beyond the PA catalog's initial quality filters.

The results show PA-ending frequencies over all requested attempts. Choose a
replicate and move the pitch-number slider to inspect its sequence. Drag the 3D
scene to rotate and scroll to zoom. It contains a generic batter, bat, home plate,
batter's boxes, a fixed illustrative strike zone and numbered pitch markers.
The table gives pitch type, result, pre-pitch count and terminal event.
Changing matchup or sampling settings hides stale results until another run.

**Display locations are schematic, not measured or predicted pitch placement.**
Called strikes are drawn inside and balls outside the illustrative zone.
Swinging strikes and strike-related subtypes also receive schematic markers,
although a swinging strike can occur outside the actual zone. Fouls and balls
in play use a neutral contact marker with unspecified location. HBP is shown
near the generic batter. The zone is not fitted to an individual hitter, and
neither body motion nor a physical ball trajectory is simulated.

Display coordinates use a separate random stream, ignore donor coordinates,
and never feed either classifier or later history. The underlying simulation
still uses its original empirical donor measurements. Visualization choices
therefore cannot improve or worsen the actual model forecasts.

Sampled probabilities are **not measured matchup accuracy**. Accuracy,
calibration and log loss require historical comparisons with support counts.
The evaluation dashboard and expanded-validation report provide those separate
checks. Balls in play remain unresolved; no single/double/home-run, hit/out,
runner advancement or scoring result is invented. Failed or capped attempts
remain visible. Weights, observed histories and full traces stay local/private;
only approved aggregate validation reports belong in Git.
