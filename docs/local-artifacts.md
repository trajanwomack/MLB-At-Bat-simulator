# Streamlit local artifact settings

Open **Local artifact settings** in the sidebar. Edits apply across dashboard
modes in the current session. Relative paths start at the repository root
even if Streamlit was launched elsewhere. Absolute paths work inside the same
supported directories. External locations and links that escape those
directories are rejected.

| Setting | Default |
| --- | --- |
| Pitch-selection model directory | `data/models/pitch_selection_catboost` |
| Pitch-result model directory | `data/models/pitch_result_catboost_2026_v1` |
| Verified player catalog | `data/models/player_catalog_2026_v1/catalog.json` |
| Pitch-event table | `data/processed/game_logs_2026/pitch_events.parquet` |
| Plate-appearance table | `data/processed/game_logs_2026/plate_appearances.parquet` |
| Selection and result prepared features | `example_features.parquet` in the corresponding model directory |

A locally trained model can live at `data/models/pitch_selection_catboost_retry1`.
Enter that directory directly. The dashboard uses its own `model_manifest.json`
and `model.cbm`. Each model must match its assigned role and support the
requested feature contract. Keep the manifest and native weights together as
regular files under `data/models/`. The native loader verifies the weight checksum.

**Validate artifacts** checks local paths, model checksums, catalog integrity,
and required table columns. It does not run a prediction. Missing optional
inputs for another mode do not prevent a run. **Restore defaults** resets
the sidebar without changing any files.

- **Custom matchup** uses both selected models, the verified catalog and pitch
  history. The selected manifests determine the profile cutoff and supported
  pitch taxonomy. A lineup model exposes a batting-order selector.
- **Matchup explorer** uses the PA table for historical contexts and the event
  table for observed prefixes. It uses the configured verified catalog for
  display names when present and can fall back to player exports and IDs.
  The simulation checks the chosen players and date against the events.
- **Private trained PA simulation** uses the selected model pair and event
  table at the supplied game, PA and pitch key.
- **Private historical predictions** uses the directory and prepared Parquet
  for the selected model kind. Leave the override blank to follow the directory
  automatically. An explicit override starts at the repository root. It must
  contain pre-pitch features compatible with that model and stay under
  `data/models/`. Raw event tables cannot substitute for prepared examples.

Use complete event and PA Parquet files under the repository's `data/` directory.
Keep the verified catalog and its checksum-referenced source files together
under `data/models/`. The dashboard never downloads missing artifacts.
Settings changes hide previous matchup results. Both model directories,
weight and manifest file identities, and event history participate in workspace
cache invalidation. Report-only mode remains available without private files.
