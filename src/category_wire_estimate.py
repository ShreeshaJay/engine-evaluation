"""Offline stratified JSON-wire estimate; no provider calls or payload output."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from managed import PineconeIndex, TurbopufferIndex


def estimate(inputs, embeddings):
    totals = {}
    for provider, cls in [('pinecone', PineconeIndex), ('turbopuffer', TurbopufferIndex)]:
        for phase in ['baseline', 'category']:
            wire, documents, sampled = 0., 0, 0
            for shard in sorted(inputs.glob('corpus-*.parquet')):
                frame = pd.read_parquet(shard)
                positions = np.linspace(0, len(frame)-1, min(256, len(frame)), dtype=int)
                vectors = np.load(embeddings / shard.with_suffix('.npy').name, mmap_mode='r')
                sample = frame.iloc[positions]
                if phase == 'baseline':
                    sample = sample.drop(columns=['category', 'category_key'])
                rows = sample.astype(object).where(pd.notna(sample), None).to_dict('records')
                # Bypass constructors, authentication, sessions and metering. Only
                # the unchanged adapter's payload construction is exercised.
                adapter = cls.__new__(cls)
                adapter.path = '/offline/'
                adapter.category_extension = True
                sizes = []
                adapter.request = lambda method, path, body: sizes.append(
                    len(json.dumps(body, allow_nan=False).encode('utf-8')))
                adapter.upsert(rows, vectors[positions])
                wire += sum(sizes) * len(frame) / len(sample)
                documents += len(frame)
                sampled += len(sample)
            totals[provider+'_'+phase] = {'estimated_request_body_bytes': wire,
                'documents': documents, 'sampled_documents': sampled}
    total = sum(x['estimated_request_body_bytes'] for x in totals.values())
    return {'scope': 'offline estimate, not measured network traffic or invoice',
            'method': 'Up to 256 evenly spaced rows per shard, actual JSON payload construction; scale each shard separately. No HTTP requests.',
            'builds': totals, 'estimated_total_bytes': total,
            'with_25_percent_margin_gib': total * 1.25 / 2**30,
            'with_margin_at_012_usd_per_gib': total * 1.25 / 2**30 * .12}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--embeddings', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(estimate(args.inputs, args.embeddings), indent=2))
