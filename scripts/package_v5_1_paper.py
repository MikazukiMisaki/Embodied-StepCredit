"""Create a deterministic public v5.1 ZIP after replaying checks in a fresh directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from package_leduc_paper import files as earlier_files
from verify_v5_1_paper import ARCHIVE, INDEX, INDEX5, PDF, RECEIPT, ROOT, SOURCES, digest

FAST_CHECKS = (
    ('scripts/verify_leduc_study.py', '--check-sources'),
    ('scripts/verify_mechanism.py',),
    ('scripts/verify_interaction_rank.py',),
    ('scripts/verify_upgrade_diagnosis.py',),
    ('-m', 'unittest',
     'tests.test_interaction_and_mccfr_nanami',
     'tests.test_v51_ablation',
     'tests.test_leduc_audit',
     'tests.test_leduc_budget',
     'tests.test_replanning',
     'tests.test_ucb_sensitivity',
     'tests.test_leduc_manifest'),
    ('scripts/verify_v5_1_paper.py',),
)

FULL_EXTRA_CHECKS = (
    ('scripts/verify_search_tables.py',),
    ('scripts/verify_replanning.py',),
    ('scripts/verify_mccfr_local.py',),
    ('scripts/verify_v51_ablation.py',),
)

EXTRA_FILES = (
    PDF.relative_to(ROOT).as_posix(),
    RECEIPT.relative_to(ROOT).as_posix(),
    ARCHIVE.relative_to(ROOT).as_posix(),
    'paper/manuscript-v5-2026-12-14.pdf',
    'paper/manuscript-v4-2026-12-14.pdf',
    'results/paper_v4_2026-12-14.json',
    'scripts/package_v5_1_paper.py',
    'scripts/package_v5_paper.py',
    'scripts/verify_v5_paper.py',
    'scripts/verify_v4_paper.py',
    'scripts/verify_interaction_rank.py',
    'scripts/verify_mccfr_local.py',
    'scripts/verify_adaptive.py',
    'scripts/verify_upgrade_diagnosis.py',
    'scripts/diagnose_adaptive.py',
    'scripts/summarize_adaptive.py',
    'src/leduc_shrinkage_em_nanami.py',
    'src/leduc_mccfr_local.py',
    'src/leduc_adaptive.py',
    'src/leduc_adaptive_run.py',
    'tests/test_interaction_and_mccfr_nanami.py',
    'paper/interaction-priority.md',
    'docs/mccfr-local-design.md',
    'docs/mccfr-local-results.md',
    'docs/adaptive-budget-v4.md',
    'docs/adaptive-budget-run.md',
    'docs/adaptive-budget-pilot.md',
    'docs/adaptive-budget-results.md',
    'docs/v5-manuscript-blueprint-nanami.md',
    'docs/proofs-adversarial-review-nanami.md',
    'docs/extended-literature-audit-nanami.md',
)


def contents():
    names = set(earlier_files()) | set(SOURCES) | set(EXTRA_FILES)
    for idx_path in (INDEX5, INDEX):
        with idx_path.open(encoding='utf8', newline='') as f:
            names.update('results/' + name for name, _ in csv.reader(f))
    for name in sorted(names):
        data = (ROOT / name).read_bytes()
        if not name.endswith(('.pdf', '.zip')):
            data = data.replace(b'\r\n', b'\n')
        yield name, data


def package(target, temp_dir, full=False):
    if target.exists():
        raise FileExistsError(target)
    temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp_dir) as work:
        staging = Path(work) / 'v5_1.zip'
        replay = Path(work) / 'extracted'
        hashes = {}
        with zipfile.ZipFile(staging, 'x') as archive:
            for name, raw in contents():
                hashes[name] = digest(raw)
                archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
            manifest = ''.join(f'{h}  {n}\n' for n, h in hashes.items()).encode()
            archive.writestr(zipfile.ZipInfo('SHA256SUMS'), manifest)
        with zipfile.ZipFile(staging) as archive:
            archive.extractall(replay)
        if (replay / 'SHA256SUMS').read_bytes() != manifest:
            raise ValueError('Invalid extracted manifest')
        for name, expected in hashes.items():
            if digest((replay / name).read_bytes()) != expected:
                raise ValueError(f'Invalid extracted file: {name}')

        checks = FAST_CHECKS + (FULL_EXTRA_CHECKS if full else ())

        def check(args):
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = ''
            run = subprocess.run([sys.executable, *args], cwd=replay, env=env, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f'{args}: {run.returncode}\n{run.stdout}\n{run.stderr}')
            print(' '.join(args), 'exit', run.returncode, flush=True)
            if args[0] == '-m':
                print(run.stderr.split('-----')[-1].strip(), flush=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check, checks))
        data = staging.read_bytes()
        with target.open('xb') as f:
            f.write(data)
        print(len(hashes), 'files plus SHA256SUMS, SHA-256', digest(data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('--temp-dir', type=Path, default=Path(os.environ['TEMP']))
    parser.add_argument('--full', action='store_true', help='Also replay slow full-history ablation and table verifiers')
    args = parser.parse_args()
    package(args.target, args.temp_dir, full=args.full)
