"""Tiny embedded LanceDB schema/analyzer/versioning fixtures on the CPU VM."""
import os
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import socket


def main(args):
    if socket.gethostname() != os.environ.get("ENGINE_EVAL_DEDICATED_HOST"):
        raise RuntimeError("Set ENGINE_EVAL_DEDICATED_HOST to the dedicated evaluation VM hostname")
    import lancedb
    import pyarrow as pa
    db=lancedb.connect(str(args.root/'lancedb-operations'))
    name='eng_ops'
    assert name not in db.table_names(),'Pre-existing fixture; refuse ownership'
    output=args.root/'results/lancedb-operations-fixture.json'
    report={'engine':'lancedb','version':'0.41.0','synthetic':True,'scale':'two synthetic documents, exact unindexed vectors; not performance evidence','started_utc':datetime.now(timezone.utc).isoformat(),'checks':[],'cleanup':{}}
    created=False
    def save(): output.write_text(json.dumps(report,indent=2))
    def check(capability,condition,**details):
        assert condition,capability
        report['checks'].append({'capability':capability,'passed':True,**details})
        save()
    try:
        schema=pa.schema([pa.field('id',pa.string()),pa.field('text',pa.string()),pa.field('vector',pa.list_(pa.float32(),3)),pa.field('synthetic_value',pa.int64())])
        data=pa.Table.from_pylist([{'id':'a','text':'running cotton shirt','vector':[1.,0.,0.],'synthetic_value':1},{'id':'b','text':'cotton shirt','vector':[0.,1.,0.],'synthetic_value':99}],schema=schema)
        created=True
        table=db.create_table(name,data)
        table.add_columns(pa.field('second',pa.list_(pa.float32(),4)))
        table.update(where="id = 'a'",values={'second':[1.,0.,0.,0.]})
        table.update(where="id = 'b'",values={'second':[0.,1.,0.,0.]})
        second=table.search([1.,0.,0.,0.],vector_column_name='second').metric('dot').limit(1).to_list()
        check('online_vector_column_addition_and_backfill',second[0]['id']=='a')
        check('original_vector_retained',table.search([1.,0.,0.],vector_column_name='vector').metric('dot').limit(1).to_list()[0]['id']=='a')
        table.add_columns({'added_field':"'synthetic_added'"})
        check('scalar_field_addition',table.count_rows("added_field = 'synthetic_added'")==2)
        table.create_fts_index('text',stem=False,remove_stop_words=False,ascii_folding=False)
        check('unstemmed_query_does_not_match_run',not table.search('run',query_type='fts',fts_columns='text').limit(2).to_list())
        table.create_fts_index('text',replace=True,stem=True,remove_stop_words=False,ascii_folding=False)
        check('analyzer_index_rebuild_to_stemming',table.search('run',query_type='fts',fts_columns='text').limit(2).to_list()[0]['id']=='a',qualification='Pinned SDK documents replacement as non-atomic; no availability guarantee measured.')
        version=table.version
        table.update(where="id = 'a'",values={'synthetic_value':77})
        check('synthetic_update_visible',table.count_rows('synthetic_value = 77')==1,synthetic=True)
        table.checkout(version)
        check('historical_snapshot_read',table.count_rows('synthetic_value = 1')==1)
        table.restore()
        check('restore_creates_current_version',table.count_rows('synthetic_value = 1')==1)
        report['checks'].append({'capability':'native_read_alias','status':'not_demonstrated','qualification':'Historical versions and restore are demonstrated; these are not collection aliases or application routing swaps.'})
    except Exception as exc:
        report['failure']={'type':type(exc).__name__,'detail':str(exc)[:800]}
        raise
    finally:
        if created:
            db.drop_table(name)
            assert name not in db.table_names()
            report['cleanup'][name]='deleted_absence_verified'
        save()
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    main(parser.parse_args())
