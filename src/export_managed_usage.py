"""Take a consistent SQLite backup and export payload-free usage aggregates.

The live meter directory is outside results so checkpoint.py never copies a
partially committed WAL database. Its consistent backup remains outside git.
"""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import sqlite3


def main(directory,output):
    output.mkdir(parents=True,exist_ok=True)
    source=sqlite3.connect(directory/'usage.sqlite',timeout=30)
    backup=sqlite3.connect(output/'managed-usage-backup.sqlite')
    source.backup(backup)
    source.close()
    # Read every aggregate from that same snapshot, even if another process
    # continues to reserve requests in the live WAL database.
    source=backup
    rows=source.execute('SELECT provider,operation,status,COUNT(*),SUM(charged),AVG(overhead_ms),MAX(overhead_ms) FROM requests GROUP BY provider,operation,status').fetchall()
    columns=['provider','operation','http_status','requests','reserved_usd','reservation_mean_ms','reservation_max_ms']
    usage=defaultdict(lambda:defaultdict(float))
    def add(provider,value,prefix=''):
        if not isinstance(value,dict):
            return
        for key,item in value.items():
            label=prefix+key
            if isinstance(item,dict):
                add(provider,item,label+'.')
            elif isinstance(item,(int,float)) and not isinstance(item,bool):
                usage[provider][label]+=item
    for provider,reported in source.execute('SELECT provider,usage FROM requests WHERE usage IS NOT NULL'):
        add(provider,json.loads(reported))
    wire=[{'provider':provider,'request_body_bytes':sent,'response_body_bytes':received} for provider,sent,received in source.execute('SELECT provider,SUM(request_bytes),SUM(response_bytes) FROM requests GROUP BY provider')]
    report={'at_utc':datetime.now(timezone.utc).isoformat(),'request_groups':[dict(zip(columns,row)) for row in rows],'provider_reported_unit_sums':dict(usage),'reserved_usd':dict(source.execute('SELECT provider,charged FROM totals')),'note':'Upper-bound request reservations are not invoices. Unknown outcomes retain reservations. Provider units are summed by field, without silently converting to cash charges.'}
    report['wire_body_bytes']=wire
    source.close()
    (output/'managed-usage-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=Path('/data/engine-evaluation/managed-meter'))
    parser.add_argument('--output',type=Path,default=Path('/data/engine-evaluation/results'))
    args=parser.parse_args()
    main(args.directory,args.output)
