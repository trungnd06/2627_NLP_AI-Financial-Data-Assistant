"""Export the reviewed company candidate manifest; no network or training."""

import argparse
import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlparse


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path,
                        default=root / 'configs/universes/risk_candidates_20261130.json')
    parser.add_argument('--output', type=Path,
                        default=root / 'data/metadata/risk_screen_20261130/risk_candidates_100.csv')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    rows = manifest['companies']
    sources = manifest['sources']
    if len(rows) != 100 or len({row['ticker'] for row in rows}) != 100:
        raise ValueError('Expected exactly 100 distinct company tickers.')
    if set(row['primary_evidence'] for row in rows) - set(manifest['evidence_types']):
        raise ValueError('Unknown evidence type.')
    for row in rows:
        date.fromisoformat(row['document_date'])
        if row['document_date'] > manifest['reviewed_on']:
            raise ValueError('Evidence after review date.')
        if not row['company_name'] or not row['reason_summary']:
            raise ValueError('Missing company name or screening reason.')
        for sid in row['source_ids']:
            if urlparse(sources[sid]['url']).hostname not in {
                'www.hnx.vn', 'hnx.vn', 'owa.hnx.vn', 'staticfile.hsx.vn',
                'ssc.gov.vn', 'www.ssc.gov.vn',
            }:
                raise ValueError('Expected an official source.')
    columns = ['rank', 'ticker', 'company_name', 'priority', 'primary_evidence',
               'reason_summary', 'document_date', 'date_meaning', 'reference_period',
               'delisting_evidence', 'source_location', 'source_urls', 'reviewed_on',
               'financial_data_status', 'fraud_label', 'shell_company_status']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for rank, row in enumerate(rows, 1):
            output = {key: row.get(key, '') for key in columns}
            output.update(rank=rank,
                          source_urls=' | '.join(sources[sid]['url'] for sid in row['source_ids']),
                          reviewed_on=manifest['reviewed_on'],
                          financial_data_status='not_collected_for_this_universe',
                          fraud_label='not_assigned', shell_company_status='not_established')
            writer.writerow(output)
    print(json.dumps({'companies': len(rows), 'primary_evidence': dict(Counter(
        row['primary_evidence'] for row in rows)), 'output': str(args.output)},
        ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
