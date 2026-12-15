"""Audit official staged strings and verify the narrow Vespa feed conversion."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from vespa_adapter import INVALID_TEXT,compatible_text,VespaIndex


def main(args):
    fields=Counter(); points=Counter(); affected=set(); examples=[]; count=0
    for path in sorted((args.root/'inputs').glob('corpus-*.parquet')):
        frame=pd.read_parquet(path); count+=len(frame)
        for field in frame:
            for product_id,value in zip(frame.id,frame[field]):
                if isinstance(value,str) and INVALID_TEXT.search(value):
                    codes=[f'U+{ord(c):04X}' for c in INVALID_TEXT.findall(value)]
                    fields[field]+=1; points.update(codes); affected.add(product_id)
                    if len(examples)<20:
                        examples.append({'id':product_id,'field':field,'codepoints':sorted(set(codes))})
    assert count==1215854
    assert not (set(fields)-{'text'}),'Non-text fields need a distinct lossless representation; do not silently alter facets'
    report={'documents_scanned':count,'affected_documents':len(affected),'fields':dict(fields),
            'codepoints':dict(points),'examples':examples,
            'conversion':'Replace forbidden code points by spaces in Vespa stored lexical text only.',
            'canonical_inputs_unchanged':True,'shared_embeddings_unchanged':True,
            'reranker_document_tokens_from_original_text':True,
            'source':'https://docs.vespa.ai/en/linguistics/troubleshooting-encoding.html'}
    if args.endpoint:
        index=VespaIndex(args.endpoint)
        doc_id='eng_text_compatibility_fixture'
        text='red\x02 shirt\x06 shoe\x18\t\n😀'
        expected=compatible_text(text)
        assert expected=='red  shirt  shoe \t\n😀'
        vector=np.zeros((1,768),dtype=np.float32); vector[0,0]=1
        try:
            index.upsert([{'id':doc_id,'text':text,'synthetic_value':10}],vector)
            data=index.request('GET','/document/v1/eng/product/docid/'+doc_id)['fields']
            assert data['text']==expected
            original=index.tokenizer([text],add_special_tokens=False,padding='max_length',truncation=True,max_length=512)['input_ids'][0]
            assert np.array_equal(data['doc_tokens']['values'],original)
            report['synthetic_feed_fixture']={'passed':True,'stored_text_matches':True,'original_token_ids_preserved':True}
        finally:
            index.delete([doc_id]); index.close()
    (args.root/'results/vespa-text-compatibility-audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--endpoint')
    main(parser.parse_args())
