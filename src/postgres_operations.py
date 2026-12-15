"""Two-document PostgreSQL/pgvector SQL workflows, separate from catalog timing."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path


def main(args):
    import psycopg
    conn=psycopg.connect(args.endpoint,autocommit=True)
    output=args.root/'results/postgres-operations-fixture.json'
    report={'engine':'postgres','version':'19.0 / pgvector 0.8.7','synthetic':True,'scale':'two documents per table; workflow evidence only','started_utc':datetime.now(timezone.utc).isoformat(),'checks':[],'cleanup':{}}
    created=False
    def save(): output.write_text(json.dumps(report,indent=2))
    def check(name,condition,**details):
        assert condition,name
        report['checks'].append({'capability':name,'passed':True,**details})
        save()
    try:
        assert conn.execute("SELECT to_regnamespace('eng_ops')").fetchone()[0] is None,'Pre-existing fixture schema'
        created=True
        conn.execute('CREATE SCHEMA eng_ops')
        conn.execute('CREATE TABLE eng_ops.v1 (id text PRIMARY KEY,text text,embedding vector(3),synthetic_value integer)')
        conn.execute("INSERT INTO eng_ops.v1 VALUES ('a','running cotton shirt','[1,0,0]',1),('b','cotton shirt','[0,1,0]',99)")
        conn.execute('ALTER TABLE eng_ops.v1 ADD COLUMN second vector(4), ADD COLUMN added_field text')
        conn.execute("UPDATE eng_ops.v1 SET second=CASE WHEN id='a' THEN '[1,0,0,0]'::vector ELSE '[0,1,0,0]'::vector END,added_field='synthetic_added'")
        conn.execute('CREATE INDEX ON eng_ops.v1 USING hnsw (second vector_ip_ops)')
        check('online_vector_column_addition_and_backfill',conn.execute("SELECT id FROM eng_ops.v1 ORDER BY second <#> '[1,0,0,0]' LIMIT 1").fetchone()[0]=='a')
        check('original_vector_retained',conn.execute("SELECT id FROM eng_ops.v1 ORDER BY embedding <#> '[1,0,0]' LIMIT 1").fetchone()[0]=='a')
        check('scalar_field_addition',conn.execute("SELECT count(*) FROM eng_ops.v1 WHERE added_field='synthetic_added'").fetchone()[0]==2)
        conn.execute("ALTER TABLE eng_ops.v1 ADD COLUMN terms tsvector GENERATED ALWAYS AS (to_tsvector('simple',text)) STORED")
        conn.execute('CREATE INDEX ON eng_ops.v1 USING gin (terms)')
        check('simple_dictionary_does_not_stem',conn.execute("SELECT count(*) FROM eng_ops.v1 WHERE terms @@ plainto_tsquery('simple','run')").fetchone()[0]==0)
        conn.execute('ALTER TABLE eng_ops.v1 DROP COLUMN terms')
        conn.execute("ALTER TABLE eng_ops.v1 ADD COLUMN terms tsvector GENERATED ALWAYS AS (to_tsvector('english',text)) STORED")
        conn.execute('CREATE INDEX ON eng_ops.v1 USING gin (terms)')
        check('dictionary_change_and_index_rebuild',conn.execute("SELECT id FROM eng_ops.v1 WHERE terms @@ plainto_tsquery('english','run')").fetchone()[0]=='a',qualification='PostgreSQL tsvector stemming, not BM25. DDL locks and full-table recomputation are not measured at catalog scale.')
        check('synthetic_numeric_sql_boost',conn.execute("SELECT id FROM eng_ops.v1 ORDER BY -(embedding <#> '[1,0,0]')+synthetic_value DESC LIMIT 1").fetchone()[0]=='b',synthetic=True)
        conn.execute('CREATE TABLE eng_ops.v2 (LIKE eng_ops.v1 INCLUDING ALL)')
        conn.execute("INSERT INTO eng_ops.v2 (id,text,embedding,synthetic_value) VALUES ('c','synthetic replacement','[1,0,0]',1)")
        conn.execute('CREATE VIEW eng_ops.live AS SELECT id,text,embedding FROM eng_ops.v1')
        with conn.transaction():
            conn.execute('CREATE OR REPLACE VIEW eng_ops.live AS SELECT id,text,embedding FROM eng_ops.v2')
        check('transactional_blue_green_read_view',[r[0] for r in conn.execute('SELECT id FROM eng_ops.live').fetchall()]==['c'],qualification='Read view swap, with writes routed to concrete tables. PostgreSQL transaction/lock behavior applies; no concurrent availability measurement.')
        report['checks'].append({'capability':'bm25_in_core','classification':'client-side','qualification':'Common study uses external bm25s. This fixture demonstrates PostgreSQL text dictionaries, not a BM25 extension.'})
    except Exception as exc:
        report['failure']={'type':type(exc).__name__,'detail':str(exc)[:800]}
        raise
    finally:
        if created:
            conn.execute('DROP SCHEMA eng_ops CASCADE')
            assert conn.execute("SELECT to_regnamespace('eng_ops')").fetchone()[0] is None
            report['cleanup']['eng_ops']='deleted_absence_verified'
        save()
        conn.close()
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--endpoint',default='postgresql://postgres@127.0.0.1:5432/postgres')
    main(parser.parse_args())
