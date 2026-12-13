"""Create a deterministic public v5 ZIP after replaying all checks in a fresh directory."""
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
from verify_v5_paper import INDEX, PDF, RECEIPT, ROOT, SOURCES, digest


CHECKS = (
    ('scripts/verify_leduc_study.py', '--check-sources'),
    ('scripts/verify_mechanism.py',),
    ('scripts/verify_search_tables.py',),
    ('scripts/verify_replanning.py',),
    ('scripts/verify_interaction_rank.py',),
    ('scripts/verify_mccfr_local.py',),
    ('scripts/verify_adaptive.py', 'pilot', 'development', 'sensitivity'),
    ('scripts/verify_upgrade_diagnosis.py',),
    ('-m', 'unittest', 'discover', '-s', 'tests', '-v'),
    ('scripts/verify_v5_paper.py',),
)
THEORY_TEST = 'tests/test_interaction_and_mccfr_nanami.py'
TEST_HASH = '8b487d2006cb149130f8f9a0af4d4a89a6b04bd4078714e2a9416534edf6c110'


def contents():
    names = set(earlier_files()) | set(SOURCES) | {
        PDF.relative_to(ROOT).as_posix(), RECEIPT.relative_to(ROOT).as_posix(),
        'paper/manuscript-v4-2026-12-14.pdf', 'results/paper_v4_2026-12-14.json',
        'scripts/package_v5_paper.py', 'src/leduc_shrinkage_em_nanami.py', THEORY_TEST,
    }
    with INDEX.open(encoding='utf8', newline='') as f:
        names.update('results/' + name for name, _ in csv.reader(f))
    for name in sorted(names):
        data = (ROOT / name).read_bytes()
        if not name.endswith(('.pdf', '.zip')):
            data = data.replace(b'\r\n', b'\n')
        # Publish the reviewed suite, even if the shared checkout has new local tests.
        if name == THEORY_TEST and digest(data) != TEST_HASH:
            data = subprocess.check_output(['git', 'show', f'21a9aec:{name}'], cwd=ROOT)
            if digest(data) != TEST_HASH:
                raise ValueError('Unexpected theory test revision')
        yield name, data


def package(target, temp_dir):
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=temp_dir) as work:
        staging = Path(work) / 'v5.zip'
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

        def check(args):
            run = subprocess.run([sys.executable, *args], cwd=replay, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f'{args}: {run.returncode}\n{run.stdout}\n{run.stderr}')
            print(' '.join(args), 'exit', run.returncode, flush=True)
            if args[0] == '-m':
                print(run.stderr.split('-----')[-1].strip(), flush=True)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(check, CHECKS))
        data = staging.read_bytes()
        with target.open('xb') as f:
            f.write(data)
        print(len(hashes), 'files plus SHA256SUMS, SHA-256', digest(data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('--temp-dir', type=Path, default=Path(os.environ['LOCALAPPDATA']) / 'Temp/opencode')
    args = parser.parse_args()
    package(args.target, args.temp_dir)
