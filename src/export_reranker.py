"""Export the pinned shared cross-encoder on the CPU VM and verify its logits."""
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer

MODEL='cross-encoder/ms-marco-MiniLM-L6-v2'
REVISION='233902d25c440f23af6f7d6e94d2946bac0bee0a'
root=Path('/data/engine-evaluation')
os.environ['HF_HOME']=str(root/'hf-cache')
out=root/'models/cross-encoder'
out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4)
model=AutoModelForSequenceClassification.from_pretrained(MODEL,revision=REVISION,attn_implementation='eager').eval()
tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
tokenizer.backend_tokenizer.enable_truncation(max_length=512)
tokenizer.save_pretrained(out)

class Exportable(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,input_ids,attention_mask,token_type_ids):
        return self.model(input_ids=input_ids,attention_mask=attention_mask,token_type_ids=token_type_ids).logits

wrapped=Exportable(model).eval()
inputs=tokenizer(['red shirt','running shoe'],['cotton red shirt','leather boot'],return_tensors='pt',padding=True,truncation=True,max_length=512)
names=['input_ids','attention_mask','token_type_ids']
onnx_path=out/'model.onnx'
torch.onnx.export(wrapped,tuple(inputs[k] for k in names),str(onnx_path),input_names=names,output_names=['logits'],dynamic_axes={**{k:{0:'batch',1:'sequence'} for k in names},'logits':{0:'batch'}},opset_version=17,dynamo=False)
options=ort.SessionOptions()
options.intra_op_num_threads=4
session=ort.InferenceSession(str(onnx_path),sess_options=options,providers=['CPUExecutionProvider'])
documents=pd.read_parquet(root/'inputs/pilot.parquet').text.iloc[:32].tolist()
queries=['red cotton shirt','running shoes','portable charger','coffee cup']*8
test=tokenizer(queries,documents,return_tensors='pt',padding=True,truncation=True,max_length=512)
assert not model.training and not wrapped.training
with torch.inference_mode():
    expected=model(**test).logits.numpy()
actual=session.run(None,{k:test[k].numpy() for k in names})[0]
error=float(np.max(np.abs(expected-actual)))
assert error<1e-4,error
with zipfile.ZipFile(out/'model.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
    for name in ['model.onnx','tokenizer.json']:
        archive.write(out/name,arcname=name)
manifest={'model':MODEL,'revision':REVISION,'onnx_opset':17,'pooling':'classification logits','max_length':512,'dtype':'float32','threads':4,'python_onnx_max_abs_error':error,'zip_sha256':hashlib.sha256((out/'model.zip').read_bytes()).hexdigest(),'onnx_sha256':hashlib.sha256(onnx_path.read_bytes()).hexdigest(),'zip_bytes':(out/'model.zip').stat().st_size,'model_config':{'model_type':'bert','embedding_dimension':384,'framework_type':'huggingface_transformers','all_config':model.config.to_json_string()}}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
(root/'results/reranker-export.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({k:v for k,v in manifest.items() if k!='model_config'},indent=2))
