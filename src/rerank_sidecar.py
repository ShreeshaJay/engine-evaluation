"""Shared CPU ONNX model behind documented Weaviate/TEI-compatible protocols.

This is a study-owned engine-orchestrated local sidecar, never labelled inference
inside the database process or a vendor-hosted model. No external account needed.
"""
import os
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import threading
import onnxruntime as ort
from transformers import AutoTokenizer


def main(args):
    manifest=json.loads((args.model/'manifest.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    options.inter_op_num_threads=1
    model=ort.InferenceSession(str(args.model/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    lock=threading.Semaphore(1)
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):
            pass
        def respond(self,value,status=200):
            data=json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            if self.path in {'/.well-known/ready','/health'}:
                self.respond({'ready':True})
            elif self.path in {'/meta','/info'}:
                self.respond({'model_id':manifest['model'],'model':manifest['model'],'revision':manifest['revision'],'model_type':'reranker','max_input_length':512,'threads':4,'parallel_model_calls':1,'location':'engine-orchestrated local CPU sidecar'})
            else:
                self.respond({'error':'not_found'},404)
        def do_POST(self):
            try:
                length=int(self.headers.get('Content-Length','0'))
                if self.path!='/rerank' or not 0<length<4*1024*1024:
                    raise ValueError('invalid request')
                body=json.loads(self.rfile.read(length))
                query=body['query']
                documents=body.get('documents',body.get('texts'))
                if not isinstance(documents,list) or not 0<len(documents)<=1000:
                    raise ValueError('document bound exceeded')
                with lock:
                    encoded=tokenizer([query]*len(documents),documents,padding=True,truncation=True,max_length=512,return_tensors='np')
                    scores=model.run(None,dict(encoded))[0].reshape(-1).tolist()
                if 'documents' in body:
                    result={'query':query,'scores':[{'document':d,'score':s} for d,s in zip(documents,scores)]}
                else:
                    result=sorted([{'index':i,'score':s,**({'text':documents[i]} if body.get('return_text') else {})} for i,s in enumerate(scores)],key=lambda r:(-r['score'],r['index']))
                self.respond(result)
            except Exception as exc:
                self.respond({'error':type(exc).__name__},500)
    print(json.dumps({'ready':True,'model':manifest['model'],'revision':manifest['revision'],'threads':4,'port':args.port}),flush=True)
    ThreadingHTTPServer((args.bind,args.port),Handler).serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,default=Path('/data/engine-evaluation/models/cross-encoder'))
    parser.add_argument('--bind',default=f'{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}')
    parser.add_argument('--port',type=int,default=8098)
    main(parser.parse_args())
