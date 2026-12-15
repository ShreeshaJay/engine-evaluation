"""Conservative logical-byte sizing from official prepared rows, no API calls."""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from opensearch import tokens

parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
total=maximum=documents=0
for path in sorted((args.root/'inputs').glob('corpus-*.parquet')):
    frame=pd.read_parquet(path)
    rows=frame.astype(object).where(pd.notna(frame),None).to_dict('records')
    for row in rows:
        metadata={**{k:v for k,v in row.items() if v is not None},'lexical_tokens':tokens(row['text'])}
        # Includes key/JSON punctuation overhead, deliberately above providers'
        # logical string-value accounting. Float32 vector costs 768*4 bytes.
        size=3072+len(json.dumps(metadata,ensure_ascii=False).encode('utf-8'))
        total+=size
        maximum=max(maximum,size)
        documents+=1
assert documents==1215854
report={'documents':documents,'logical_bytes_upper_bound':total,'logical_gb_upper_bound':total/1e9,'maximum_record_bytes_upper_bound':maximum,'vector_bytes_per_document':3072,'basis':'float32 vectors plus UTF-8 JSON of every indexed/stored field and canonical tokens; includes conservative JSON overhead','synthetic_fields_included':True,'pricing_scope':'one vector per document; no embedded model calls'}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
