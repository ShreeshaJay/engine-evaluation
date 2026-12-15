"""Export official judgments only for frozen study IDs; outputs stay outside git."""
import argparse
from pathlib import Path
import hashlib
import json
import pandas as pd
import pyarrow.parquet as pq

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    root = args.inputs
    if root.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Use an input directory outside the repository")
    source = args.data_root / "raw/esci/shopping_queries_dataset_examples.parquet"
    queries=pd.read_parquet(root/'queries.parquet')
    frame=pq.read_table(source,columns=['query_id','product_id','esci_label'],filters=[('product_locale','=','us'),('large_version','=',1)]).to_pandas()
    frame.query_id=frame.query_id.astype(str)
    frame=frame[frame.query_id.isin(set(queries.query_id.astype(str)))].copy()
    frame['grade']=frame.esci_label.map({'E':3,'S':2,'C':1,'I':0})
    assert frame.grade.notna().all() and not frame.duplicated(['query_id','product_id']).any()
    target=root/'qrels.parquet'
    frame[['query_id','product_id','grade']].to_parquet(target,index=False)
    print(json.dumps({'rows':len(frame),'queries':frame.query_id.nunique(),'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
