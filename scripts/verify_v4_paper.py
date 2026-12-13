"""Compile the v4 working paper in memory and verify its public evidence manifest."""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'paper/manuscript.typ'
PDF = ROOT / 'paper/manuscript-v4-2026-12-14.pdf'
RECEIPT = ROOT / 'results/paper_v4_2026-12-14.json'
STAMP = 1797206400


def binding():
    if not importlib.util.find_spec('typst') and 'LOCALAPPDATA' in os.environ:
        cache = Path(os.environ['LOCALAPPDATA']) / 'uv/cache'
        for path in sorted(cache.glob('archive-v*/*/typst-0.15.2.dist-info')):
            if (path.parent / 'typst/__init__.py').is_file():
                sys.path.insert(0, str(path.parent))
                break
    import typst
    if typst.__version__ != '0.15.2':
        raise RuntimeError('Use the Typst 0.15.2 binding')
    return typst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    compiler = binding()
    inputs = {SOURCE, Path(__file__).resolve()}
    for name in re.findall(r'json\("(.*?)"\)', SOURCE.read_text(encoding='utf8')):
        inputs.add((SOURCE.parent / name).resolve())
    for name in ('paper/interaction-priority.md', 'paper/interaction-proofs.md',
                 'docs/mccfr-local-design.md', 'docs/mccfr-local-results.md', 'docs/adaptive-budget-v4.md',
                 'scripts/verify_interaction_rank.py', 'scripts/verify_mccfr_local.py', 'src/leduc_mccfr_local.py'):
        inputs.add(ROOT / name)
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
              for p in sorted(inputs)}
    pdf, warnings = compiler.compile_with_warnings(str(SOURCE), root=str(ROOT), timestamp=STAMP)
    if warnings:
        raise ValueError([str(warning) for warning in warnings])
    record = dict(status='DEVELOPMENT_ONLY', typst=compiler.__version__, timestamp=STAMP,
                  inputs_sha256_lf=hashes, pdf=PDF.name, pdf_sha256=sha256(pdf).hexdigest())
    raw = (json.dumps(record, indent=2, sort_keys=True)+'\n').encode()
    if args.write:
        if PDF.exists() or RECEIPT.exists():
            raise FileExistsError('Use default mode to verify existing artifacts')
        with PDF.open('xb') as f:
            f.write(pdf)
        with RECEIPT.open('xb') as f:
            f.write(raw)
    if PDF.read_bytes() != pdf or RECEIPT.read_bytes() != raw:
        raise ValueError('Paper or manifest changed')
    print(len(inputs), 'inputs, PDF', record['pdf_sha256'], 'receipt', sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
