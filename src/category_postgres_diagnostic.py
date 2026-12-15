"""Read-only, post-hoc scan-limit diagnosis; never replace the frozen run.

Run only on the idle category VM, using the restored category index. Three
distinct category cases are selected by largest observed candidate shortfall.
Fresh unprepared SQL makes the displayed plans transparent; this differs from
the main adapter's default prepared-statement lifecycle. No latency comparison.
"""
import os
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector

REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'adapters'),str(REPO),str(REPO/'src')]
from postgres_adapter import predicate
from retrieval_math import recall_at_k


def save(path,value):
    path.write_text(json.dumps(value,indent=2),encoding='utf-8')


def nodes(plan):
    yield plan
    for child in plan.get('Plans',[]):
        yield from nodes(child)


def main(root):
    if socket.gethostname() != os.environ.get("ENGINE_EVAL_DEDICATED_HOST"):
        raise RuntimeError("Set ENGINE_EVAL_DEDICATED_HOST to the dedicated evaluation VM hostname")
    assert subprocess.run(['systemctl','is-active','--quiet','cat-queue']).returncode!=0,'Wait for an idle queue'
    assert (root/'results/postgres/complete').exists()
    assert (root/'results/next-engine-at-session-boundary.txt').exists()
    out=root/'results/postgres-diagnostics/short-return-v1'
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,out/'runner.py')
    signal.alarm(900)
    contract=json.loads((root/'cases.json').read_text())
    refs=json.loads((root/'references.json').read_text())
    records=[json.loads(line) for line in (root/'results/postgres/category/measurements.jsonl').read_text().splitlines()]
    failures=sorted((r for r in records if r.get('short_return',0)>0),key=lambda r:(-r['short_return'],r['case'],r['query_id']))
    selected=[]
    for row in failures:
        if row['case'] not in {r['case'] for r in selected}:
            selected.append(row)
        if len(selected)==3:
            break
    assert len(selected)==3
    case_map={c['name']:c for c in contract['cases']}
    query_rows={str(q):i for i,q in enumerate(pd.read_parquet(root/'inputs/queries.parquet',columns=['query_id']).query_id)}
    vectors=np.load(root/'embeddings/queries.npy',mmap_mode='r')
    settings=['work_mem','shared_buffers','hnsw.ef_search','hnsw.iterative_scan',
              'hnsw.max_scan_tuples','hnsw.scan_mem_multiplier','enable_indexscan','plan_cache_mode','transaction_read_only']
    variants=[('original_limits',{}),('memory_only',{'hnsw.scan_mem_multiplier':'128'}),
              ('scan_limit_only',{'hnsw.max_scan_tuples':'2000000'}),
              ('both_limits',{'hnsw.scan_mem_multiplier':'128','hnsw.max_scan_tuples':'2000000'}),
              ('exact_control',{'enable_indexscan':'off'}),('original_limits_again',{})]
    evidence={'generated_utc':datetime.now(timezone.utc).isoformat(),
              'post_hoc':True,'not_a_latency_benchmark':True,
              'index_state':'Reopened category index after the frozen run and successful synthetic restoration; no rebuild or writes in this diagnostic.',
              'selection':'Largest shortfall in each of three distinct cases, selected after outcomes; not a representative sample.',
              'driver_difference':'Fresh SQL with prepare_threshold=None; main adapter uses psycopg default preparation. Baseline reproduction must be checked before attribution.',
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'references_sha256':hashlib.sha256((root/'references.json').read_bytes()).hexdigest(),
              'selected_original_observations':selected,'observations':[]}
    save(out/'diagnostic.json',evidence)
    with psycopg.connect('postgresql://postgres@127.0.0.1:5432/postgres',autocommit=True,prepare_threshold=None) as connection:
        register_vector(connection)
        connection.read_only=True
        assert connection.execute('SELECT vector_dims(%s)',(vectors[0],)).fetchone()[0]==768
        evidence['server_version']=connection.execute('SHOW server_version').fetchone()[0]
        evidence['vector_version']=connection.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
        evidence['defaults']=connection.execute('SELECT name,setting,unit,source FROM pg_settings WHERE name=ANY(%s) ORDER BY name',(settings,)).fetchall()
        indexes=connection.execute("SELECT indexname,indexdef FROM pg_indexes WHERE tablename='eng_esci'").fetchall()
        evidence['indexes']=indexes
        hnsw_names={name for name,definition in indexes if ' USING hnsw ' in definition}
        for field in ['category','category_key']:
            actual=dict(connection.execute(f'SELECT {field},count(*) FROM eng_esci GROUP BY {field}').fetchall())
            expected={r['key']:r['doc_count'] for r in refs['synthetic_update_expected']['restore'][field]['buckets']}
            assert actual==expected,'Restored metadata state differs'
        for number,original in enumerate(selected):
            case=case_map[original['case']]
            vector=vectors[query_rows[original['query_id']]]
            expected=refs['topk'][original['case']][contract['query_ids'].index(original['query_id'])]
            where,parameters=predicate(case['filters'])
            assert connection.execute('SELECT count(*) FROM eng_esci WHERE '+where,parameters).fetchone()[0]==case['eligible_count']
            sql='SELECT id,-(vector <#> %s) FROM eng_esci WHERE '+where+' ORDER BY vector <#> %s LIMIT %s'
            params=[vector,*parameters,vector,100]
            for name,overrides in variants:
                row={'case_number':number,'case':original['case'],'variant':name}
                try:
                    with connection.transaction():
                        assert connection.execute('SHOW transaction_read_only').fetchone()[0]=='on'
                        chosen={'hnsw.ef_search':'1000','hnsw.iterative_scan':'strict_order',
                                'hnsw.max_scan_tuples':'200000','statement_timeout':'30s',**overrides}
                        for key,value in chosen.items():
                            connection.execute('SELECT set_config(%s,%s,true)',(key,value))
                        row['effective_settings']=connection.execute('SELECT name,setting,unit FROM pg_settings WHERE name=ANY(%s) ORDER BY name',(settings,)).fetchall()
                        hits=connection.execute(sql,params).fetchall()
                        plan=connection.execute('EXPLAIN (ANALYZE,BUFFERS,SETTINGS,TIMING OFF,FORMAT JSON) '+sql,params).fetchone()[0]
                        save(out/f'plan-{number}-{name}.json',plan)
                        if name=='exact_control':
                            assert not any(n.get('Index Name') in hnsw_names for n in nodes(plan[0]['Plan']))
                        row.update(returned=len(hits),recall_at_100=recall_at_k(hits,expected,100),error=None)
                except Exception as error:
                    row['error']=type(error).__name__+': '+str(error)[:300]
                evidence['observations'].append(row)
                save(out/'diagnostic.json',evidence)
                print(json.dumps({k:v for k,v in row.items() if k!='effective_settings'}),flush=True)
    evidence['completed']=True
    save(out/'diagnostic.json',evidence)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
