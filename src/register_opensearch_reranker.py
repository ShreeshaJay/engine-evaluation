"""Register and validate the locally exported pinned cross-encoder inside OpenSearch."""
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from opensearch import OpenSearchIndex

root=Path('/data/engine-evaluation')
model_dir=root/'models/cross-encoder'
manifest=json.loads((model_dir/'manifest.json').read_text())
index=OpenSearchIndex()
index.request('PUT','/_cluster/settings',{'persistent':{'plugins.ml_commons.allow_registering_model_via_url':True,'plugins.ml_commons.only_run_on_ml_node':False,'plugins.ml_commons.trusted_url_regex':'^http://10\\.128\\.0\\.2:8099/model\\.zip$'}})
server=ThreadingHTTPServer((f'{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}',8099),partial(SimpleHTTPRequestHandler,directory=str(model_dir)))
thread=threading.Thread(target=server.serve_forever,daemon=True)
thread.start()

def wait(task_id):
    start=time.monotonic()
    while time.monotonic()-start<240:
        response=index.request('GET','/_plugins/_ml/tasks/'+task_id)
        if response.get('state')=='COMPLETED':
            return response
        if response.get('state') in {'FAILED','COMPLETED_WITH_ERROR'}:
            raise RuntimeError(json.dumps(response)[:1000])
        time.sleep(2)
    raise RuntimeError('model task timed out')

try:
    created=index.request('POST','/_plugins/_ml/models/_register',{'name':'eng-cross-encoder','version':'1.0.0','function_name':'TEXT_SIMILARITY','model_format':'ONNX','model_content_size_in_bytes':manifest['zip_bytes'],'model_content_hash_value':manifest['zip_sha256'],'model_config':manifest['model_config'],'url':f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:8099/model.zip'})
    registered=wait(created['task_id'])
finally:
    server.shutdown()
model_id=registered['model_id']
deployment=index.request('POST','/_plugins/_ml/models/'+model_id+'/_deploy')
wait(deployment['task_id'])
query='red cotton shirt'
texts=['red cotton shirt','blue cotton shirt','leather running shoe']
predicted=index.request('POST','/_plugins/_ml/models/'+model_id+'/_predict',{'query_text':query,'text_docs':texts})
actual=np.asarray([x['output'][0]['data'][0] for x in predicted['inference_results']])
tokenizer=AutoTokenizer.from_pretrained(model_dir)
inputs=tokenizer([query]*len(texts),texts,return_tensors='np',padding=True,truncation=True,max_length=512)
options=ort.SessionOptions()
options.intra_op_num_threads=4
runtime=ort.InferenceSession(str(model_dir/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
expected=runtime.run(None,dict(inputs))[0].reshape(-1)
error=float(np.max(np.abs(actual-expected)))
assert error<1e-3,{'max_error':error,'actual':actual.tolist(),'expected':expected.tolist()}
index.request('PUT','/_search/pipeline/eng-rerank',{'response_processors':[{'rerank':{'ml_opensearch':{'model_id':model_id},'context':{'document_fields':['text']}}}]})
result={'model_id':model_id,'location':'inside engine, ML Commons ONNX','pipeline':'eng-rerank','model':manifest['model'],'revision':manifest['revision'],'zip_sha256':manifest['zip_sha256'],'opensearch_onnx_max_abs_error':error,'fixture':'three synthetic documents','model_metadata':index.request('GET','/_plugins/_ml/models/'+model_id)}
(root/'results/opensearch-reranker-registration.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
