"""Private artifact destinations and a dependency-free Git artifact guard."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHT_SUFFIXES = frozenset({'.cbm', '.pkl', '.pickle', '.joblib', '.onnx', '.pt',
    '.pth', '.h5', '.hdf5', '.keras', '.safetensors', '.npz'})
ARCHIVE_SUFFIXES = frozenset({'.zip', '.tar', '.gz', '.bz2', '.xz', '.7z'})


def _contains_trace(value):
    if isinstance(value, dict):
        keys = set(value)
        if {'replicate', 'step'} <= keys and keys & {'pre_balls', 'post_balls', 'pitch_result', 'error'}:
            return True
        if {'pitch_type_probabilities', 'result_probabilities'} <= keys:
            return True
        return any(_contains_trace(child) for child in value.values())
    if isinstance(value, list):
        return any(_contains_trace(child) for child in value)
    return False


def require_private_model_directory(path: str | Path, project_root: str | Path | None = None) -> Path:
    """Validate an output destination, resolving symlinks before authorizing it.

    Existing/nonempty experiment checks belong to the caller. Sprint 1's model
    directory is reserved and cannot be used as a new training destination.
    """
    root = Path(project_root or PROJECT_ROOT).resolve()
    candidate = Path(path)
    candidate = (root / candidate if not candidate.is_absolute() else candidate).resolve()
    lexical_private = root / 'data/models'
    private = lexical_private.resolve()
    # A symlinked data/models tree outside the project is not a private workspace.
    if private != lexical_private:
        raise ValueError('Private model storage must remain inside the project.')
    if candidate == private or not candidate.is_relative_to(private):
        raise ValueError('Model outputs must be a new experiment inside private data/models/.')
    legacy = (private / 'pitch_selection_catboost').resolve()
    if candidate == legacy or candidate.is_relative_to(legacy):
        raise ValueError('Preserve the existing Sprint 1 model; choose a new experiment directory.')
    return candidate


def artifact_violation(path: Path, relative: str) -> str | None:
    """Inspect tracked files, including renamed model bytes and archive wrappers."""
    parts = Path(relative).parts
    if parts and parts[0] == 'data':
        return 'private data/ contents'
    if path.suffix.lower() in WEIGHT_SUFFIXES:
        return 'trained model binary'
    if path.suffix.lower() in ARCHIVE_SUFFIXES:
        return 'archive may contain private weights or per-event data; publish aggregates only'
    if 'predictions' in path.name.lower() or path.suffix.lower() in {'.parquet', '.arrow', '.feather'}:
        return 'private per-event/feature artifact'
    if path.suffix.lower() == '.json' and 'trace' in path.stem.lower():
        return 'private per-pitch simulation trace'
    if path.is_symlink():
        return 'symlink could expose private artifacts'
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        prefix = stream.read(64)
    if prefix.startswith((b'CBM1', b'\x80\x02', b'\x80\x03', b'\x80\x04', b'\x80\x05', b'PK\x03\x04')):
        return 'model/pickle/archive signature hidden behind another extension'
    if path.suffix.lower() == '.json' and path.stat().st_size < 5 * 1024 * 1024:
        try:
            if _contains_trace(json.loads(path.read_text())):
                return 'per-event trace data hidden behind another JSON filename'
        except (ValueError, UnicodeError):
            pass
    if path.suffix.lower() == '.csv':
        with path.open(newline='', encoding='utf-8-sig') as stream:
            header = next(csv.reader(stream), [])
        # Preserve previously versioned dataset examples; prohibit new model rows.
        if relative != 'datasets/2026/game_table_examples/pitch_events.csv' and {'game_pk', 'at_bat_number', 'pitch_number'} <= set(header):
            return 'per-pitch examples belong in private storage'
    return None


def check_tracked_artifacts(project_root: str | Path | None = None, *, staged_only: bool = False) -> list[str]:
    root = Path(project_root or PROJECT_ROOT).resolve()
    args = ['git', 'diff', '--cached', '--name-only', '--diff-filter=ACMR', '-z'] if staged_only else ['git', 'ls-files', '-z']
    result = subprocess.run(args, cwd=root, check=True, capture_output=True)
    violations = []
    for relative in result.stdout.decode().split('\0'):
        if not relative:
            continue
        reason = artifact_violation(root / relative, relative)
        if staged_only and not reason:
            # Inspect the actual index blob: the worktree may differ after add.
            size = int(subprocess.run(['git', 'cat-file', '-s', f':{relative}'], cwd=root,
                       check=True, capture_output=True).stdout)
            if size > 5 * 1024 * 1024:
                reason = 'large staged artifact; only safe aggregate summaries belong in Git'
            else:
                blob = subprocess.run(['git', 'show', f':{relative}'], cwd=root,
                                      check=True, capture_output=True).stdout
                if blob.startswith((b'CBM1', b'\x80\x02', b'\x80\x03', b'\x80\x04', b'\x80\x05', b'PK\x03\x04')):
                    reason = 'model/pickle/archive signature in staged index blob'
                if Path(relative).suffix.lower() == '.json':
                    try:
                        if _contains_trace(json.loads(blob)):
                            reason = 'per-event trace data in staged index blob'
                    except (ValueError, UnicodeError):
                        pass
                if Path(relative).suffix.lower() == '.csv' and relative != 'datasets/2026/game_table_examples/pitch_events.csv':
                    header = next(csv.reader(blob.decode('utf-8-sig').splitlines()), [])
                    if {'game_pk', 'at_bat_number', 'pitch_number'} <= set(header):
                        reason = 'per-pitch examples in staged index blob'
        if reason:
            violations.append(f'{relative}: {reason}')
    return violations


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged', action='store_true')
    args = parser.parse_args()
    violations = check_tracked_artifacts(staged_only=args.staged)
    for violation in violations:
        print(f'BLOCKED: {violation}')
    if not violations:
        print('Artifact guard passed: no private artifacts in Git selection.')
    return int(bool(violations))


if __name__ == '__main__':
    raise SystemExit(main())
