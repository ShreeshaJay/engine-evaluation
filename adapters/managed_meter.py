"""Durable request reservations for the full study's two managed services.

SQLite WAL/NORMAL transactions serialize reservations across serving threads and
processes. Unknown outcomes retain their upper-bound charge. No payloads, URLs,
headers, product text, or credentials are recorded. Meter overhead is included
in managed pipeline latency and reported as harness overhead.
"""
import json
import math
from pathlib import Path
import sqlite3
import time


class Meter:
    def __init__(self,directory,provider):
        self.directory=Path(directory)
        self.provider=provider
        config=json.loads((self.directory/'admission.json').read_text())
        self.cap=config[provider]['usage_cap_usd']
        self.namespace_gb=config['namespace_gb_upper_bound']
        self.max_record=config['maximum_record_bytes_upper_bound']
        self.max_text=config['maximum_text_bytes_upper_bound']
        self.db=sqlite3.connect(self.directory/'usage.sqlite',timeout=30)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY,provider TEXT,operation TEXT,started REAL,charged REAL,status INTEGER,usage TEXT,overhead_ms REAL,performance TEXT,request_bytes INTEGER,response_bytes INTEGER)')
        self.db.execute('CREATE TABLE IF NOT EXISTS totals (provider TEXT PRIMARY KEY,charged REAL)')
        self.db.execute('INSERT OR IGNORE INTO totals VALUES (?,0)',(provider,))
        self.db.commit()

    def reserve(self,path,body,initial=False,hint=None):
        start=time.perf_counter()
        body=body or {}
        operation=path.rsplit('/',1)[-1]
        if self.provider=='pinecone':
            if operation=='search' or path=='/namespaces/catalog':
                cost=max(1,math.ceil(self.namespace_gb))*.000020+.000001
            elif operation=='rerank':
                assert len(body['documents'])<=100 and body['model']=='bge-reranker-v2-m3'
                cost=.002
            elif operation in {'upsert','update','delete'}:
                documents=body.get('documents',body.get('ids',[]))
                if operation=='upsert':
                    sizes=[len(json.dumps({k:v for k,v in d.items() if k!='embedding'},ensure_ascii=False).encode())+4*len(d.get('embedding',[])) for d in documents]
                    amount=sum(sizes)+(0 if initial else self.max_record*len(documents))
                else:
                    amount=self.max_record*len(documents)*(2 if operation=='update' else 1)
                cost=max(5,math.ceil(amount/1000))*.0000045
            else:
                raise ValueError('Unmetered Pinecone operation refused')
        else:
            if operation in {'metadata','hint_cache_warm'}:
                cost=max(1.28,self.namespace_gb)*1e9/1e15
            elif operation=='query':
                count=len(body.get('queries',[body]))
                cost=count*max(1.28,self.namespace_gb)*1e9/1e15
                responses=body.get('queries',[body])
                for query in responses:
                    row_bytes=self.max_record+128 if query.get('group_by') or query.get('include_attributes') else 128
                    cost+=query.get('top_k',10)*row_bytes*.1/1e9
                if body.get('rerank_by'):
                    assert body['rerank_by']['model']=='voyage/rerank-3-lite'
                    # Deliberately budget one token per UTF-8 byte plus framing,
                    # at $0.05/M (above the selected lite model's rate).
                    assert hint and hint['rerank_input_byte_bound']>=0
                    cost+=hint['rerank_input_byte_bound']*.05/1e6
            elif any(k in body for k in ['upsert_rows','patch_rows','deletes']):
                if body.get('upsert_rows'):
                    amount=sum(4*len(d.get('vector',[]))+len(json.dumps({k:v for k,v in d.items() if k!='vector'},ensure_ascii=False).encode()) for d in body['upsert_rows'])
                else:
                    amount=self.max_record*len(body.get('patch_rows',body.get('deletes',[])))
                # The provider imposes a 10 KB minimum per write request.
                # Ignore batch discounts for conservative admission.
                cost=max(10000,amount)*2/1e9
                if body.get('patch_rows'):
                    cost+=max(1.28,self.namespace_gb)*1e9/1e15
                operation='write'
            else:
                raise ValueError('Unmetered turbopuffer operation refused')
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            used=self.db.execute('SELECT charged FROM totals WHERE provider=?',(self.provider,)).fetchone()[0]
            if used+cost>self.cap:
                raise RuntimeError('Managed admission cap reached; request not sent')
            self.db.execute('UPDATE totals SET charged=charged+? WHERE provider=?',(cost,self.provider))
            cursor=self.db.execute('INSERT INTO requests(provider,operation,started,charged,overhead_ms) VALUES(?,?,?,?,?)',(self.provider,operation,time.time(),cost,1000*(time.perf_counter()-start)))
        return cursor.lastrowid

    def finish(self,request_id,status,usage,performance=None,request_bytes=None,response_bytes=None):
        # Keep the conservative reservation even when reported usage is lower.
        # This also covers failed requests that may still be billable.
        with self.db:
            self.db.execute('UPDATE requests SET status=?,usage=?,performance=?,request_bytes=?,response_bytes=? WHERE id=?',(status,json.dumps(usage or {}),json.dumps(performance or {}),request_bytes,response_bytes,request_id))
