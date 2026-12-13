"""Verify the v5 evidence index, then reproduce the PDF and its build receipt."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

from verify_v4_paper import binding, STAMP


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'paper/manuscript.typ'
INDEX = ROOT / 'paper/v5-evidence.csv'
PDF = ROOT / 'paper/manuscript-v5-2026-12-14.pdf'
RECEIPT = ROOT / 'results/paper_v5_2026-12-14.json'
STAGES = ('pilot', 'development', 'sensitivity')
SECTIONS = ('1', '2', '3', '4', '5', '6', 'References', 'A', 'B', 'C', 'D', 'E', 'end')
SOURCES = (
    'paper/manuscript.typ', 'paper/v5-data.typ', 'paper/v5-evidence.csv',
    'paper/v5-methods.bib', 'references/references.bib',
    'paper/interaction-proofs.md', 'paper/interaction-priority.md',
    'docs/extended-literature-audit-nanami.md', 'docs/proofs-adversarial-review-nanami.md',
    'docs/v5-manuscript-blueprint-nanami.md', 'docs/mccfr-local-design.md',
    'docs/mccfr-local-results.md', 'docs/adaptive-budget-v4.md', 'docs/adaptive-budget-run.md',
    'docs/adaptive-budget-results.md', 'docs/adaptive-budget-pilot.md', 'PREREG.md',
    'scripts/verify_v4_paper.py', 'scripts/verify_v5_paper.py', 'scripts/verify_interaction_rank.py',
    'scripts/verify_mccfr_local.py', 'scripts/verify_adaptive.py', 'scripts/summarize_adaptive.py',
    'scripts/diagnose_adaptive.py', 'scripts/verify_upgrade_diagnosis.py',
    'src/leduc_adaptive.py', 'src/leduc_adaptive_run.py', 'src/leduc_mccfr_local.py',
)


def digest(data):
    return sha256(data).hexdigest()


def verify_inputs():
    sources = {s: digest((ROOT / s).read_bytes().replace(b'\r\n', b'\n')) for s in SOURCES}
    with INDEX.open(encoding='utf8', newline='') as f:
        pairs = list(csv.reader(f))
    hashes = dict(pairs)
    if len(hashes) != len(pairs) or len(hashes) != 29:
        raise ValueError('Missing or duplicate receipt in the evidence index')
    # The 22 inputs reviewed for v4 are also pinned by the archived manifest.
    prior = (ROOT / 'results/paper_v4_2026-12-14.json').read_bytes()
    if digest(prior) != '8a21de8964fe74eebcc48f3a47cd8e2b0c0a1b264e77d4f1c3ae2fa62f210639':
        raise ValueError('Archived v4 manifest changed')
    original = {k.removeprefix('results/'): v for k, v in json.loads(prior)['inputs_sha256_lf'].items()
                if k.startswith('results/') and k.endswith('.json')}
    runs = {s: f'adaptive_{s}_2026-12-14.json' for s in STAGES}
    summaries = {f'adaptive_{s}_summary_2026-12-14.json': s for s in STAGES}
    audit = 'adaptive_diagnosis_2026-12-14.json'
    if hashes.keys() != original.keys() | set(runs.values()) | summaries.keys() | {audit}:
        raise ValueError('Unexpected evidence list')
    if any(hashes[name] != expected for name, expected in original.items()):
        raise ValueError('Evidence index conflicts with the v4 manifest')
    cpu = 0.0
    for name, expected in hashes.items():
        raw = (ROOT / 'results' / name).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f'Input digest mismatch for {name}')
        data = json.loads(raw)
        if name in summaries:
            stage = summaries[name]
            if (data['stage'] != stage or data['input_sha256'] != hashes[runs[stage]]
                    or data['source_sha256'] != sources['scripts/summarize_adaptive.py']):
                raise ValueError(f'Unbound summary {name}')
            continue
        if data['status'] != 'DEVELOPMENT_ONLY' or data.get('sealed_opponents_touched', False) is not False:
            raise ValueError(f'Invalid development provenance for {name}')
        if name in runs.values() and (runs.get(data['stage']) != name or
                                     data['namespace'] != 'adaptive-v4-' + data['stage']):
            raise ValueError(f'Unexpected experimental stage in {name}')
        if name == audit and (data['input_sha256'] != hashes[runs['development']] or
                              data['source_sha256'] != sources['scripts/diagnose_adaptive.py']):
            raise ValueError('Unbound upgrade replay')
        # Phase timings and within-run precomputation are already in the process totals.
        cpu += (data.get('cpu_seconds', 0) + data.get('python_cpu_seconds', 0)
                + data.get('worker_cpu_seconds', 0) + data.get('worker', {}).get('worker_cpu_seconds', 0))
    return sources, {'results/' + k: v for k, v in hashes.items()}, digest(prior), cpu


def build():
    sources, evidence, previous, cpu = verify_inputs()
    typst = binding()
    options = dict(root=str(ROOT), ignore_system_fonts=True)
    pdf, warnings = typst.compile_with_warnings(str(SOURCE), timestamp=STAMP, **options)
    if warnings:
        raise ValueError([w.diagnostic for w in warnings])
    entries = json.loads(typst.query(str(SOURCE), 'metadata', field='value', **options))
    if tuple(entry['name'] for entry in entries) != SECTIONS:
        raise ValueError('Unexpected section or appendix order')
    pages = {entry['name']: entry['page'] for entry in entries}
    count = pages.pop('end')
    if (list(pages.values()) != sorted(set(pages.values())) or pages['1'] != 1
            or pages['6'] - pages['5'] != 1 or count < pages['E']):
        raise ValueError(f'Unexpected pagination {pages}')
    body = SOURCE.read_text(encoding='utf8')
    if (len(re.findall(r'^= ', body, re.M)) != 11 or
            re.findall(r'\*Theorem (\d+) \(', body) != list('1234') or
            re.findall(r'\*Lemma B\.(\d+) \(', body) != list('12345')):
        raise ValueError('Expected six sections, five appendices, four theorems and five lemmas')
    record = dict(status='DEVELOPMENT_ONLY', sealed_opponents_touched=False, typst=typst.__version__,
                  timestamp=STAMP, ignore_system_fonts=True, warnings=[], inputs_sha256_lf=sources,
                  evidence_sha256=evidence, archived_v4_manifest_sha256=previous,
                  recorded_experiment_cpu_seconds=cpu, section_pages=pages, pages=count,
                  pdf=PDF.name, pdf_sha256=digest(pdf))
    return pdf, (json.dumps(record, indent=2, sort_keys=True) + '\n').encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Exclusively create the release pair once')
    args = parser.parse_args()
    if args.write and (PDF.exists() or RECEIPT.exists()):
        raise FileExistsError('Run without --write to verify the existing release')
    pdf, receipt = build()
    if args.write:
        with PDF.open('xb') as f:
            f.write(pdf)
        with RECEIPT.open('xb') as f:
            f.write(receipt)
    if PDF.read_bytes() != pdf or RECEIPT.read_bytes() != receipt:
        raise ValueError('The PDF or the build receipt differs from the reproducible build')
    r = json.loads(receipt)
    print(r['status'], r['pages'], 'pages,', len(r['evidence_sha256']), 'evidence files,',
          len(r['inputs_sha256_lf']), 'source files, no warnings')
    print('PDF', digest(pdf))
    print('Receipt', digest(receipt))


if __name__ == '__main__':
    main()
