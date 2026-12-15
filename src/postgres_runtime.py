"""Record the running SQL stack and reject a version drift before measurement."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


def main(args):
    import psycopg
    with psycopg.connect(args.endpoint,autocommit=True) as connection:
        connection.execute('CREATE EXTENSION IF NOT EXISTS vector')
        connection.execute("SELECT '[1,0,0]'::vector")
        version,number=connection.execute("SELECT version(),current_setting('server_version_num')").fetchone()
        extension=connection.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
        names=['shared_buffers','effective_cache_size','max_connections','max_parallel_workers',
               'max_parallel_maintenance_workers','maintenance_work_mem','work_mem','fsync',
               'synchronous_commit','full_page_writes','wal_level','hnsw.ef_search',
               'hnsw.iterative_scan','hnsw.max_scan_tuples','hnsw.scan_mem_multiplier']
        settings=[dict(zip(['name','setting','unit','source'],r)) for r in connection.execute(
            'SELECT name,setting,unit,source FROM pg_settings WHERE name=ANY(%s) ORDER BY name',(names,)).fetchall()]
    result={'engine':'postgres','captured_utc':datetime.now(timezone.utc).isoformat(),
            'runtime_version':version,'server_version_num':number,'pgvector_version':extension,
            'expected_postgres':'19.0','expected_pgvector':'0.8.7',
            'versions_match':number=='190000' and extension=='0.8.7','settings':settings,
            'scope':'Idle pre-ingest connection defaults. Adapter separately sets build memory and transaction-local HNSW effort/iterative-scan limits; this is not an EXPLAIN or a query performance measurement.'}
    target=args.root/'results/postgres-runtime.json'
    if target.exists():
        raise RuntimeError('Preserve the previous runtime evidence explicitly before retrying')
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    if not result['versions_match']:
        raise RuntimeError('Running PostgreSQL/pgvector versions differ from frozen pins; inspect before ingestion')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--endpoint',default='postgresql://postgres@127.0.0.1:5432/postgres')
    main(parser.parse_args())
