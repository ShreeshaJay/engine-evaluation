"""Read-only five-second VM/container memory and CPU evidence; no command/env logs."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time


def numbers(path):
    values={}
    for line in path.read_text().splitlines():
        parts=line.replace(':','').split()
        if len(parts)>1 and parts[1].isdigit():
            values[parts[0]]=int(parts[1])
    return values


def cgroup_metrics(base,name):
    current=int((base/'memory.current').read_text())
    peak=int((base/'memory.peak').read_text()) if (base/'memory.peak').exists() else None
    pss=rss=0
    for p in (base/'cgroup.procs').read_text().split():
        try:
            mem=numbers(Path('/proc')/p/'smaps_rollup')
            pss+=mem.get('Pss',0)
            rss+=mem.get('Rss',0)
        except (FileNotFoundError,ProcessLookupError):
            pass
    return {'name':name,'cgroup_memory_bytes':current,'cgroup_lifetime_peak_bytes':peak,'process_pss_kib':pss,'process_rss_kib':rss,'cpu':numbers(base/'cpu.stat')}


def docker_container_metrics(name):
    pid=int(subprocess.check_output(['docker','inspect','--format','{{.State.Pid}}',name],text=True))
    if pid<=0:
        raise ProcessLookupError('Container stopped after enumeration')
    rel=(Path('/proc')/str(pid)/'cgroup').read_text().strip().split(':')[-1].lstrip('/')
    return cgroup_metrics(Path('/sys/fs/cgroup')/rel,name)


def sample_docker_containers():
    containers=[]
    warnings=[]
    result=subprocess.run(['docker','ps','--format','{{.ID}} {{.Names}}'],capture_output=True,text=True,check=True)
    for line in result.stdout.splitlines():
        short,name=line.split()
        if not name.startswith('eng-'):
            continue
        try:
            containers.append(docker_container_metrics(name))
        except (FileNotFoundError,ProcessLookupError,subprocess.CalledProcessError) as exc:
            # Cold tests deliberately stop containers between enumeration and
            # sampling. Preserve the gap instead of terminating all telemetry.
            warnings.append({'name':name,'reason':'container_changed_during_sample','error_type':type(exc).__name__})
    return containers,warnings


def sample():
    containers,warnings=sample_docker_containers()
    sidecars=[]
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command=(entry/'cmdline').read_bytes()
            if command.split(b'\0')[0].endswith(b'/weaviate'):
                rel=(entry/'cgroup').read_text().strip().split(':')[-1].lstrip('/')
                containers.append(cgroup_metrics(Path('/sys/fs/cgroup')/rel,'eng-weaviate-kubernetes'))
            if any(('/engine-evaluation/src/'+script).encode() in command for script in ['serve.py','rerank_sidecar.py']):
                mem=numbers(entry/'smaps_rollup')
                sidecars.append({'pid':int(entry.name),'pss_kib':mem.get('Pss',0),'rss_kib':mem.get('Rss',0)})
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            pass
    orchestration=Path('/sys/fs/cgroup/system.slice/eng-eval-k3s.service')
    try:
        orchestration_sample=cgroup_metrics(orchestration,'eng-eval-k3s') if orchestration.exists() else None
    except (FileNotFoundError,ProcessLookupError) as exc:
        orchestration_sample=None
        warnings.append({'name':'eng-eval-k3s','reason':'orchestration_changed_during_sample','error_type':type(exc).__name__})
    return {'utc':datetime.now(timezone.utc).isoformat(),'host_memory_kib':numbers(Path('/proc/meminfo')),'containers':containers,'study_serving_processes':sidecars,'orchestration':orchestration_sample,'sampling_warnings':warnings}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--duration',type=int,default=14400)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with args.output.open('a') as stream:
        while time.monotonic()-start<args.duration:
            stream.write(json.dumps(sample())+'\n')
            stream.flush()
            time.sleep(5)
