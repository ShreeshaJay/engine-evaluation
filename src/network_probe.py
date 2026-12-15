"""TCP/TLS setup and metadata HTTP timing from the study's server VM.

TCP connect time is a network-path diagnostic, not pure ICMP RTT. TLS includes
handshake CPU. Authenticated metadata time also includes provider processing.
These are reported separately from end-to-end search; never subtract them from
query latency. Run outside timed load, with 3 x 30 probes per service.
"""
import argparse
import csv
import json
from pathlib import Path
import socket
import ssl
import time
from urllib.parse import urlparse
import numpy as np
from serve import create_index


def main(args):
    index=create_index(args.engine,args.endpoint)
    host=urlparse(args.endpoint).hostname
    context=ssl.create_default_context()
    rows=[]
    for repeat in range(3):
        for probe in range(30):
            started=time.perf_counter()
            # Resolve separately: OS and resolver caches are not forcibly cold.
            address=socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)[0]
            dns=time.perf_counter()-started
            started=time.perf_counter()
            with socket.socket(address[0],address[1],address[2]) as raw:
                raw.settimeout(10)
                raw.connect(address[4])
                tcp=time.perf_counter()-started
                started=time.perf_counter()
                with context.wrap_socket(raw,server_hostname=host):
                    tls=time.perf_counter()-started
            started=time.perf_counter()
            path='/v1/namespaces/'+index.name+'/metadata' if args.engine=='turbopuffer' else '/namespaces/catalog'
            index.request('GET',path)
            rows.append({'engine':args.engine,'repeat':repeat,'probe':probe,'dns_ms':dns*1000,'tcp_connect_ms':tcp*1000,'tls_handshake_ms':tls*1000,'metadata_http_ms':(time.perf_counter()-started)*1000})
            time.sleep(.2)
    out=args.root/'results'
    with (out/(args.engine+'-network.csv')).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={'engine':args.engine,'host':host,'source':socket.gethostname(),'probes':len(rows),'tcp_note':'Fresh TCP connection; network path plus connect overhead, not pure ICMP RTT','metadata_note':'Persistent HTTP session; includes provider processing and durable cost meter','quantiles_ms':{key:dict(zip(['p50','p95','p99'],np.quantile([r[key] for r in rows],[.5,.95,.99]).tolist())) for key in ['dns_ms','tcp_connect_ms','tls_handshake_ms','metadata_http_ms']}}
    (out/(args.engine+'-network.json')).write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',choices=['turbopuffer','pinecone'],required=True)
    parser.add_argument('--endpoint',required=True)
    main(parser.parse_args())
