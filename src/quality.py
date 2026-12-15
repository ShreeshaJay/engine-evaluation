"""Dev-only ANN/fusion selection, then frozen official held-out scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from msearch.metrics import query_metrics
from msearch.run import Run
from retrieval_math import fuse,recall_at_k,ordered
from serve import create_index


def main(args):
    root=args.root
    out=root/'results'
    index=create_index(args.engine,args.endpoint)
    queries=pd.read_parquet(root/'inputs/queries.parquet')
    vectors=np.load(root/'embeddings/queries.npy')
    qvectors=dict(zip(queries.query_id.astype(str),vectors))
    refs=[json.loads(p.read_text()) for p in sorted((root/args.references).glob('*.json'))]
    assert len(refs)==10
    tune_ids=set(queries[queries.query_set=='dev_tune'].query_id.astype(str))
    ann=[]
    selected=None
    frozen=None
    if args.frozen_selection:
        if args.rescore or args.search_settings:
            raise ValueError('Frozen confirmation cannot rescore cached selection or tune an effort grid')
        frozen=json.loads(args.frozen_selection.read_text())
        if frozen.get('engine')!=args.engine:
            raise ValueError('Frozen selection belongs to another engine')
        previous_gate=frozen.get('recall_target_met_validation')
        if not isinstance(previous_gate,bool):
            raise ValueError('Frozen source must retain its original validation gate')
        selected=frozen['selected_ef_search']
        weight=frozen['linear_weight_lexical']
        if not isinstance(selected,int) or isinstance(selected,bool) or selected<=0:
            raise ValueError('Frozen effort must be a positive integer')
        if not isinstance(weight,(int,float)) or isinstance(weight,bool) or not np.isfinite(weight) or not 0<=weight<=1:
            raise ValueError('Frozen fusion weight must be finite and within [0,1]')
        ignored={'endpoint','count','ef_search'}
        previous={k:v for k,v in frozen['index'].items() if k not in ignored}
        current={k:v for k,v in index.config().items() if k not in ignored}
        if previous!=current:
            raise ValueError('Frozen confirmation requires the same engine/index/model configuration')
    settings=[100,200,400,800,1600] if hasattr(index,'ef_search') else [100]
    if args.engine=='postgres':
        settings=[100,200,400,800,1000]
    if args.search_settings:
        if args.rescore or not hasattr(index,'ef_search'):
            raise ValueError('Explicit effort grid requires a fresh exposed-effort selection')
        settings=args.search_settings
        if settings!=sorted(set(settings)) or min(settings)<=0:
            raise ValueError('Effort grid must be positive, unique and ascending')
    if frozen is not None:
        settings=[selected]
    if args.rescore:
        saved=json.loads((out/(args.engine+'-selected.json')).read_text())
        selected=saved['selected_ef_search']
        ann=pd.read_csv(out/(args.engine+'-recall.csv')).to_dict('records')
        settings=[]
        if hasattr(index,'ef_search'):
            index.ef_search=selected
    exposed=hasattr(index,'ef_search')
    for setting_number,ef in enumerate(settings):
        if hasattr(index,'ef_search'):
            index.ef_search=ef
        if hasattr(index,'configure_search'):
            index.configure_search()
        means=[]
        for ref in refs:
            scores=[]
            elapsed=[]
            for qid in ref['query_ids']:
                if qid not in tune_ids:
                    continue
                start=time.perf_counter()
                hits=ordered(index.vector(qvectors[qid],100,ref['case']['filter']))
                elapsed.append(1000*(time.perf_counter()-start))
                recall=recall_at_k(hits,ref['hits'][qid],10)
                if recall is not None:
                    scores.append(recall)
            mean=float(np.mean(scores)) if scores else None
            means.append(mean)
            ann.append({'engine':args.engine,'split':'dev_tune','case':ref['case']['name'],'synthetic':ref['case']['synthetic'],'ef_search':ef if exposed else None,'recall_at_10':mean,'p50_single_client_ms':float(np.median(elapsed)),'p95_single_client_ms':float(np.percentile(elapsed,95)),'queries':len(scores),'note':'single-client tuning probe; not serving benchmark' if exposed else 'provider-controlled search; no exposed effort parameter or effort curve'})
            if frozen is not None:
                ann[-1]['note']='Previously frozen configuration confirmation; no selection or retuning; not serving latency'
        print(json.dumps({'engine':args.engine,'ef_search':ef if exposed else None,'minimum_case_mean_recall':min(x for x in means if x is not None)}),flush=True)
        if selected is None and all(x is None or x>=args.tuning_target for x in means):
            selected=ef
        if selected is not None and (not exposed or setting_number>=2):
            break
    if selected is None:
        selected=settings[-1]
    if exposed:
        index.ef_search=selected
    if hasattr(index,'configure_search'):
        index.configure_search()
    # Validate selected setting without any further tuning on validation data.
    for ref in ([] if args.rescore else refs):
        scores=[]
        for qid in ref['query_ids']:
            if qid in tune_ids:
                continue
            score=recall_at_k(ordered(index.vector(qvectors[qid],100,ref['case']['filter'])),ref['hits'][qid],10)
            if score is not None:
                scores.append(score)
        ann.append({'engine':args.engine,'split':'dev_validate','case':ref['case']['name'],'synthetic':ref['case']['synthetic'],'ef_search':selected if exposed else None,'recall_at_10':float(np.mean(scores)) if scores else None,'queries':len(scores)})
    pd.DataFrame(ann).to_csv(out/(args.engine+'-recall.csv'),index=False)
    qrels=pd.read_parquet(root/'inputs/qrels.parquet')
    judgments={str(q):dict(zip(group.product_id,group.grade)) for q,group in qrels.groupby('query_id')}
    branches={}
    external_bm25=None
    if getattr(index,'external_bm25',False):
        from msearch.retrievers.bm25 import BM25Retriever
        external_bm25=BM25Retriever.load(root/'bm25')
    raw=out/(args.engine+'-branches.jsonl')
    # A resumed run must use the same retrieval configuration and query vectors.
    # Refuse stale branch files rather than mixing configurations silently.
    signature={'index':index.config(),'candidate_depth':100,'returned_candidate_tie_break':'product ID ascending',
               'queries_sha256':hashlib.sha256((root/'inputs/queries.parquet').read_bytes()).hexdigest(),
               'query_vectors_sha256':hashlib.sha256((root/'embeddings/queries.npy').read_bytes()).hexdigest()}
    signature_path=out/(args.engine+'-branches-config.json')
    if raw.exists() and (not signature_path.exists() or json.loads(signature_path.read_text())!=signature):
        raise RuntimeError('Existing branches have a different or missing configuration; preserve and rename before rerunning')
    signature_path.write_text(json.dumps(signature,indent=2))
    if raw.exists():
        for line in raw.read_text().splitlines():
            record=json.loads(line)
            branches[record['query_id']]=record
    if args.rescore and set(branches)!=set(queries.query_id.astype(str)):
        raise RuntimeError('Rescoring requires a complete cached candidate set')
    with raw.open('a') as stream:
        for q in queries.itertuples():
            qid=str(q.query_id)
            if qid in branches:
                continue
            lexical=external_bm25.search({qid:q.query},100)[qid] if external_bm25 else index.lexical(q.query,100)
            record={'query_id':qid,'lexical':ordered(lexical),'vector':ordered(index.vector(qvectors[qid],100))}
            branches[qid]=record
            stream.write(json.dumps(record)+'\n')
            stream.flush()
    def metric(qid,hits):
        labels=judgments[qid]
        if not any(g>=3 for g in labels.values()):
            return None
        return query_metrics([d for d,s in hits],labels,[10],{0:0.,1:1.,2:2.,3:3.},3)
    tuning=[]
    for weight in ([] if frozen is not None else [0.,.25,.5,.75,1.]):
        values=[metric(qid,fuse([branches[qid]['lexical'],branches[qid]['vector']],'linear',weight)) for qid in sorted(tune_ids)]
        tuning.append({'weight_lexical':weight,'ndcg_at_10':float(np.mean([x['ndcg@10'] for x in values if x is not None]))})
    # Deterministic tie break: choose weight closest to .5, then smaller weight.
    best=frozen['linear_weight_lexical'] if frozen is not None else sorted(tuning,key=lambda x:(-x['ndcg_at_10'],abs(x['weight_lexical']-.5),x['weight_lexical']))[0]['weight_lexical']
    config={'engine':args.engine,'index':index.config(),'selected_ef_search':selected,'linear_weight_lexical':best,'selection_split':'dev_tune','tuning':tuning,'ann_tuning_target':args.tuning_target,'ann_reference_directory':args.references,'recall_target_met_validation':all(x['recall_at_10'] is None or x['recall_at_10']>=.95 for x in ann if x['split']=='dev_validate')}
    config['fusion_constant_branch']='zero contribution; missing candidates zero; zero-weight branch omitted'
    config['declared_search_settings']=args.search_settings or ([100,200,400,800,1000] if args.engine=='postgres' else [100,200,400,800,1600])
    if frozen is not None:
        current_gate=config['recall_target_met_validation']
        config.update(selection_split='previously_frozen_configuration_no_retuning',
                      current_run_recall_target_met_validation=current_gate,
                      previous_run_recall_target_met_validation=previous_gate,
                      recall_target_met_validation=current_gate and previous_gate,
                      recall_gate_scope='Conservative cross-generation eligibility: both recorded index generations must pass. Per-run recall values remain separate; no favorable rebuild selection.',
                      frozen_selection_sha256=hashlib.sha256(args.frozen_selection.read_bytes()).hexdigest(),
                      declared_search_settings=[selected],
                      confirmation_note='Fresh candidates and scores on a rebuilt index; ANN effort and fusion weight reused exactly. Dev probes are confirmation, not a new selection.')
    config['ann_search_control']='adapter search-effort parameter; see index configuration' if exposed else 'provider controlled; selected_ef_search is an ignored harness compatibility placeholder'
    if getattr(index,'search_control_name',None):
        config['search_effort_parameter']=index.search_control_name
        config['ann_search_control']=index.params()['ann_search_control']
    config['constant_nonempty_branch_counts']={name:sum(bool(b[name]) and len({score for doc,score in b[name]})==1 for b in branches.values()) for name in ['lexical','vector']}
    (out/(args.engine+'-selected.json')).write_text(json.dumps(config,indent=2))
    rows=[]
    for q in queries.itertuples():
        qid=str(q.query_id)
        b=branches[qid]
        for name,hits in [('lexical',b['lexical']),('vector',b['vector']),('hybrid_rrf',fuse([b['lexical'],b['vector']],'rrf')),('hybrid_linear',fuse([b['lexical'],b['vector']],'linear',best))]:
            values=metric(qid,hits)
            rows.append({'engine':args.engine,'query_id':qid,'set':q.query_set,'mode':name,'excluded_no_exact':values is None,**(values or {})})
    frame=pd.DataFrame(rows)
    frame.to_csv(out/(args.engine+'-quality-per-query.csv'),index=False)
    summary=frame[~frame.excluded_no_exact].groupby(['engine','set','mode'])[['ndcg@10','judged@10']].mean().reset_index()
    summary.to_csv(out/(args.engine+'-quality.csv'),index=False)
    print(summary.to_json(orient='records'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--references',default='references-confirmation')
    parser.add_argument('--tuning-target',type=float,default=.99)
    parser.add_argument('--search-settings',type=int,nargs='+',help='Explicit predeclared development-only effort grid; record any amendment before use')
    parser.add_argument('--rescore',action='store_true',help='Reuse frozen ANN selection and all cached candidates; recompute only fusion and relevance metrics')
    parser.add_argument('--frozen-selection',type=Path,help='Confirm a rebuilt index using a previously archived effort and fusion weight, with no retuning')
    main(parser.parse_args())
