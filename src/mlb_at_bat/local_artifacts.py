"""Session settings for local dashboard inputs. Never download or search for weights."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .model_reports import private_artifact_path
from .player_catalog import DEFAULT_CATALOG, PlayerCatalog
from .simulation_runner import DEFAULT_RESULT, DEFAULT_SELECTION

LOGS = 'data/processed/game_logs_2026'
DEFAULTS = {
    'selection': ('Pitch-selection model directory', DEFAULT_SELECTION),
    'result': ('Pitch-result model directory', DEFAULT_RESULT),
    'catalog': ('Verified player catalog', DEFAULT_CATALOG),
    'events': ('Pitch-event table', f'{LOGS}/pitch_events.parquet'),
    'pa': ('Plate-appearance table', f'{LOGS}/plate_appearances.parquet'),
    'selection_features': ('Selection prepared features', ''),
    'result_features': ('Result prepared features', ''),
}


def stamp(path):
    """File identity for resource caches and displayed results, including replacements."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return str(path), None
    return str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino


@dataclass(frozen=True)
class LocalArtifacts:
    root: Path
    settings: dict[str, str]

    def _value(self, key):
        return self.settings.get(key, DEFAULTS[key][1]).strip()

    def private(self, key):
        value = self._value(key)
        if not value:
            raise ValueError(f'{DEFAULTS[key][0]} is required under data/models/.')
        return private_artifact_path(value, project_root=self.root)

    def table(self, key):
        base = self.root / 'data'
        path = (self.root / self._value(key)).resolve()
        if base.resolve() != base or not path.is_relative_to(base) or path.suffix.lower() != '.parquet':
            raise ValueError(f'{DEFAULTS[key][0]} must be a local Parquet file under this repository’s data/.')
        return path

    def model(self, kind):
        directory = self.private(kind)
        for name in ('model_manifest.json', 'model.cbm'):
            if (directory / name).is_symlink():
                raise ValueError('Model files cannot be symlinks. Use a complete directory under data/models/.')
        return directory

    def manifest(self, kind):
        path = self.model(kind) / 'model_manifest.json'
        if not path.is_file():
            raise ValueError(f'Missing {kind} model manifest at {path}. Choose a complete directory under data/models/.')
        data = json.loads(path.read_text())
        # Legacy selection manifests have taxonomy but no model_kind.
        if (not isinstance(data, dict) or data.get('model_file') != 'model.cbm'
                or data.get('model_kind', 'pitch_selection') != 'pitch_' + kind
                or (kind == 'selection' and not data.get('taxonomy', {}).get('mapping'))
                or not data.get('feature_columns') or not data.get('classes')):
            raise ValueError(f'Incompatible {kind} manifest in {path.parent}.')
        return data

    def prepared(self, kind):
        key = kind + '_features'
        path = self.private(key) if self._value(key) else self.model(kind) / 'example_features.parquet'
        path = private_artifact_path(path, project_root=self.root)
        if path.suffix.lower() != '.parquet':
            raise ValueError('Prepared examples must be Parquet files under data/models/.')
        return path

    def workspace_args(self):
        source = self.table('events')
        selection, result = self.model('selection'), self.model('result')
        files = [source] + [directory / name for directory in (selection, result)
                            for name in ('model_manifest.json', 'model.cbm')]
        # Browsing the historical catalog remains available without weights.
        # Never use a schema from a different directory for an installed model.
        for kind, path in [('selection', selection), ('result', result)]:
            if (path / 'model_manifest.json').is_file():
                manifest = self.manifest(kind)
                if 'speed_snapshot_sha256' in manifest.get('hitter_contract', {}):
                    from .hitter_context import SPEED_FILE
                    files.append(SPEED_FILE)
        return str(source), str(selection), str(result), tuple(map(stamp, files))

    def check(self, key):
        """Non-executing per-input check. The native loaders verify weights again at use."""
        import pyarrow.parquet as pq
        if key in ('selection', 'result'):
            manifest = self.manifest(key)
            if 'speed_snapshot_sha256' in manifest.get('hitter_contract', {}):
                from .hitter_context import speed_table
                speed_table(manifest['hitter_contract']['prior_weight'])
            weights = self.model(key) / 'model.cbm'
            with weights.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != manifest.get('model_sha256'):
                    raise ValueError('Weight checksum differs from the manifest.')
        elif key == 'catalog':
            PlayerCatalog.load(self.private(key), project_root=self.root)
        else:
            if key in ('events', 'pa'):
                path = self.table(key)
                required = {'game_pk', 'game_date', 'at_bat_number', 'pitcher', 'batter'}
                required.update({'inning', 'inning_topbot', 'stand', 'p_throws', 'outs_when_up',
                                 'on_1b', 'on_2b', 'on_3b', 'fld_score', 'bat_score'})
                if key == 'events':
                    required.update({'pitch_number', 'description', 'pitch_type', 'balls', 'strikes',
                                     'release_speed', 'plate_x', 'plate_z', 'pfx_x', 'pfx_z'})
                else:
                    required.update({'starting_pitch_number', 'outcome_eligible', 'sequence_complete',
                                     'stable_matchup', 'starts_at_zero_count'})
            else:
                kind = key.split('_')[0]
                path = self.prepared(kind)
                required = set(self.manifest(kind)['feature_columns'])
            if not path.is_file():
                raise ValueError(f'Missing local file {path}')
            missing = required - set(pq.read_schema(path).names)
            if missing:
                raise ValueError(f'Missing columns in {path.name} — {", ".join(sorted(missing))}')


def render_settings(st, root):
    def reset():
        for key, (_, default) in DEFAULTS.items():
            st.session_state['artifact_' + key] = default

    with st.sidebar.expander('Local artifact settings'):
        st.caption('Paths start at the repository root. Keep models, catalog and prepared rows in '
                   'data/models/. Game tables must be under data/. External paths are unsupported.')
        values = {}
        for key, (label, default) in DEFAULTS.items():
            if key == 'selection_features':
                st.caption('Leave prepared inputs blank to follow each model directory. '
                           'Only historical predictions require these files.')
            widget = 'artifact_' + key
            st.session_state.setdefault(widget, default)
            values[key] = st.text_input(label, key=widget,
                placeholder='Automatic · example_features.parquet' if key.endswith('_features') else None)
        settings = LocalArtifacts(root, values)
        st.button('Restore defaults', on_click=reset)
        if st.button('Validate artifacts'):
            for key, (label, _) in DEFAULTS.items():
                try:
                    settings.check(key)
                except (ValueError, OSError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
                    st.warning(f'{label} — {exc}')
                else:
                    st.success(f'{label} checked')
    if st.session_state.get('artifact_values') != values:
        for name in ('custom_matchup_result', 'matchup_run'):
            st.session_state.pop(name, None)
        st.session_state['artifact_values'] = values
    return settings
