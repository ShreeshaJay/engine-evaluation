"""Extract aggregate control verification without copying query vectors or IDs."""
import argparse
import hashlib
import json
from pathlib import Path


def matching_nodes(value):
    if isinstance(value,dict):
        if 'filter_first_upper_limit' in value:
            yield value
        for item in value.values():
            yield from matching_nodes(item)
    elif isinstance(value,list):
        for item in value:
            yield from matching_nodes(item)


def summarize(folder):
    attempt=folder/'short-return-v2'
    diagnostic=json.loads((attempt/'diagnostic.json').read_text())
    records=[]
    fields=['target_hits','adjusted_target_hits','filter_first_upper_limit',
            'filter_first_exploration','algorithm','filter_first_heuristic_used',
            'distances_computed','nodes_visited']
    for number,observation in enumerate(diagnostic['observations']):
        path=attempt/f"{number:02d}-{observation['variant']}-response.json"
        data=path.read_bytes()
        nodes=list(matching_nodes(json.loads(data)))
        assert len(nodes)==1, 'Ambiguous trace matching configuration'
        effective={key:nodes[0][key] for key in fields if key in nodes[0]}
        variant=observation['variant']
        verified=None
        if variant=='filter_first_disabled':
            verified=effective['filter_first_upper_limit']==0 and effective['filter_first_heuristic_used'] is False
        elif variant=='filter_first_exploration_one':
            verified=effective['filter_first_exploration']==1.0
        elif variant=='exact_filtered':
            verified=effective['algorithm']=='exact'
        records.append({'case':observation['case'],
                        'frozen_query_ordinal':observation['frozen_query_ordinal'],
                        'variant':variant,'requested_overrides':observation['overrides'],
                        'requested_control_verified':verified,'effective_trace':effective,
                        'response_sha256':hashlib.sha256(data).hexdigest()})
    replay=folder/'replay-v2.log'
    replay_bytes=replay.read_bytes()
    text=replay_bytes.decode(errors='replace')
    assert 'transactionlog.replay.progress' in text and '"first":1' in text
    earlier=folder/'short-return-v1'
    assert not list(earlier.glob('*-request.json'))
    return {'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'unique_query_ordinals':len({r['frozen_query_ordinal'] for r in records}),
            'selected_category_cases':len({r['case'] for r in records}),
            'records':records,
            'unverified_control_interpretation':'The requested filterFirstExploration=1.0 still reports effective exploration 0.01 in all three traces. This is an unverified control; it does not test the effect of an effective value of 1.0.',
            'state_interpretation':'The retained volume replayed its full transaction log from serial 1. Identical physical ANN graph state to the frozen run is not established. The within-diagnostic substitutions describe this replayed state; the original empty-list counts were reproduced before and after them.',
            'replay_log_sha256':hashlib.sha256(replay_bytes).hexdigest(),
            'earlier_setup_attempt':'The 180-second readiness window expired before any diagnostic variant request. Its files and journal are retained. Attempt 2 allowed up to 600 seconds for replay, with the same selected cases and query variants.',
            'latency_interpretation':'Trace-enabled post-hoc requests are not a latency benchmark. Disabling the heuristic recovered candidates with substantially more recorded graph traversal; no optimal-setting claim.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists(), 'Preserve previous analysis'
    result=summarize(args.folder)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({key:value for key,value in result.items() if key!='records'}))
