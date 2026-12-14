"""Verify the v5.1 evidence index, then reproduce the PDF and its build receipt."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

from verify_v4_paper import binding, STAMP


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'paper/manuscript.typ'
INDEX = ROOT / 'paper/v51-evidence.csv'
INDEX5 = ROOT / 'paper/v5-evidence.csv'
PDF = ROOT / 'paper/manuscript-v5.1-2026-12-14.pdf'
RECEIPT = ROOT / 'results/paper_v5_1_2026-12-14.json'
ARCHIVE = ROOT / 'results/paper_v5_2026-12-14.json'
SECTIONS = ('1', '2', '3', '4', '5', '6', 'References', 'A', 'B', 'C', 'D', 'E', 'end')
RESULTS = ('Theorem 1', 'Proposition 1', 'Proposition 2', 'Theorem 2', 'Proposition 3')
SOURCES = (
    'paper/manuscript.typ', 'paper/v51-data.typ', 'paper/v5-data.typ',
    'paper/v51-evidence.csv', 'paper/v5-evidence.csv',
    'paper/v5-methods.bib', 'paper/interaction-proofs.md', 'paper/v51-literature-audit.md',
    'references/references.bib', 'references/v5_references.bib',
    'docs/v51-design.md', 'docs/v51-results.md',
    'scripts/verify_v5_1_paper.py', 'scripts/verify_v51_ablation.py',
    'scripts/summarize_v51.py', 'src/leduc_v51_ablation.py', 'tests/test_v51_ablation.py',
)


def digest(data):
    return sha256(data).hexdigest()


def verify_inputs():
    sources = {s: digest((ROOT / s).read_bytes().replace(b'\r\n', b'\n')) for s in SOURCES}
    with INDEX.open(encoding='utf8', newline='') as f:
        pairs = list(csv.reader(f))
    hashes = dict(pairs)
    if len(hashes) != len(pairs) or len(hashes) != 4:
        raise ValueError('Missing or duplicate receipt in the v5.1 evidence index')

    receipts = {}
    cpu_new = 0.0
    for name, expected in hashes.items():
        raw = (ROOT / 'results' / name).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f'Input digest mismatch for {name}')
        data = json.loads(raw)
        if data['status'] != 'DEVELOPMENT_ONLY' or data.get('sealed_opponents_touched') is not False:
            raise ValueError(f'Invalid development provenance for {name}')
        cpu_new += data.get('cpu_seconds', 0)
        receipts[name] = data

    summary_name = 'v51_summary_2026-12-14.json'
    summary = receipts[summary_name]
    if summary['replicates'] != 10000 or summary['bootstrap_seed'] != 105:
        raise ValueError('Unexpected summary bootstrap settings')
    for name, data in receipts.items():
        if name == summary_name:
            continue
        if summary['inputs_sha256'].get(name) != hashes[name]:
            raise ValueError(f'Summary does not bind {name}')
    if summary['status'] != 'DEVELOPMENT_ONLY' or summary['sealed_opponents_touched'] is not False:
        raise ValueError('Summary provenance is not development-only')

    archive = json.loads(ARCHIVE.read_bytes())
    if archive['status'] != 'DEVELOPMENT_ONLY' or archive['sealed_opponents_touched'] is not False:
        raise ValueError('Archived v5 manifest is not development-only')
    with INDEX5.open(encoding='utf8', newline='') as f:
        prior_pairs = dict(csv.reader(f))
    prior = {k.removeprefix('results/'): v for k, v in archive['evidence_sha256'].items()}
    if prior_pairs != prior or len(prior) != 29:
        raise ValueError('v5 evidence index conflicts with the archived v5 manifest')
    for name, expected in prior.items():
        if digest((ROOT / 'results' / name).read_bytes().replace(b'\r\n', b'\n')) != expected:
            raise ValueError(f'Archived v5 digest mismatch for {name}')

    cpu = archive['recorded_experiment_cpu_seconds'] + cpu_new
    if cpu != 11323.359375:
        raise ValueError(f'Unexpected cumulative CPU total {cpu}')
    return sources, {'results/' + k: v for k, v in hashes.items()}, digest(ARCHIVE.read_bytes()), cpu


def build():
    sources, evidence, archived, cpu = verify_inputs()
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
            or count < pages['E'] or pages['6'] <= pages['5']):
        raise ValueError(f'Unexpected pagination {pages}')

    body = SOURCE.read_text(encoding='utf8')
    results = re.findall(r'\*(Theorem|Proposition) (\d+) \(', body)
    if [' '.join(pair) for pair in results] != list(RESULTS):
        raise ValueError('Unexpected theorem and proposition hierarchy')
    if '#pagebreak' in body or 'pagebreak(' in body:
        raise ValueError('Manual page break survived the publication layout')
    if (len(re.findall(r'^= ', body, re.M)) != 11 or
            re.findall(r'\*Lemma B\.(\d+) \(', body) != list('12')):
        raise ValueError('Expected six sections, five appendices and two supporting lemmas')
    if 'PREREG.md' in body or re.search(r'Prop\. \d+ on p\.', body):
        raise ValueError('Draft protocol or page-bound citation survived')

    record = dict(status='DEVELOPMENT_ONLY', sealed_opponents_touched=False, typst=typst.__version__,
                  timestamp=STAMP, ignore_system_fonts=True, warnings=[], inputs_sha256_lf=sources,
                  evidence_sha256=evidence, archived_v5_manifest_sha256=archived,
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
    print(r['status'], r['pages'], 'pages,', len(r['evidence_sha256']), 'new evidence files,',
          len(r['inputs_sha256_lf']), 'source files, no warnings')
    print('Recorded CPU seconds', r['recorded_experiment_cpu_seconds'])
    print('PDF', digest(pdf))
    print('Receipt', digest(receipt))


if __name__ == '__main__':
    main()
