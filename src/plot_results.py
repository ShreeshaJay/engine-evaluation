"""Small standalone scientific plots, generated only for available evidence.

No missing engine is drawn as zero. Every synthetic workload is visibly labelled.
Run after compile_results.py, then inspect the PNG files before publication.
"""
import argparse
import json
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from compare_results import ENGINES

COLORS=dict(zip(ENGINES,plt.get_cmap('tab10').colors))


def main(args):
    result=args.results
    output=result.parent/'plots'
    output.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150,'figure.dpi':100})
    def read(name):
        path=result/name
        return pd.read_csv(path) if path.exists() else None
    def save(fig,name,note):
        if name=='serving-rate-latency' and (result/'postgres-connection-diagnostic.json').exists():
            note+=' PostgreSQL uses external BM25 and an unpooled wrapper; dedicated lexical/hybrid runs reached its connection limit (ENG-071).'
        confirmation=result/'weaviate-clean-orchestration-confirmation.json'
        clean=confirmation.exists() and json.loads(confirmation.read_text()).get('complete') is True
        if (result/'weaviate-orchestration-background.json').exists() and not clean:
            note+=' Original Weaviate timings overlap unrelated Kubernetes installer retries; clean confirmation pending (ENG-055).'
        note=textwrap.fill(note,width=int(fig.get_figwidth()*15))
        fig.text(.02,.01,note,fontsize=8,va='bottom')
        bottom=max(.065,(len(note.splitlines())*.14+.14)/fig.get_figheight())
        fig.tight_layout(rect=(0,bottom,1,1))
        fig.savefig(output/(name+'.png'),facecolor='white')
        plt.close(fig)
        print(str(output/(name+'.png')))
    ann=read('approximate-search.csv')
    if ann is not None:
        data=ann[(ann['split']=='dev_tune')&(ann['case']=='unfiltered')]
        overfetch=read('turbopuffer-overfetch-recall.csv')
        if overfetch is not None:
            probe=overfetch[(overfetch['split']=='dev_tune')&(overfetch['case']=='unfiltered')]
            data=pd.concat([data[data.engine!='turbopuffer'],probe],ignore_index=True)
        if len(data):
            fig,ax=plt.subplots(figsize=(8,5))
            for engine,group in data.groupby('engine',sort=False):
                ax.plot(group.p50_single_client_ms,group.recall_at_10,'o-' if len(group)>1 else 'o',color=COLORS[engine],label=engine)
                for position,row in enumerate(group.itertuples()):
                    if pd.notna(row.ef_search) and position in {0,len(group)-1}:
                        # Label the effort endpoints; every intermediate point
                        # remains plotted and its exact setting is in the CSV.
                        below = (engine == 'lancedb' and position == len(group)-1) or (engine == 'qdrant' and position == 0)
                        offset = (-26, 12) if engine == 'weaviate' else ((4, -13) if below else (4, 4))
                        ax.annotate(str(int(row.ef_search)),(row.p50_single_client_ms,row.recall_at_10),xytext=offset,textcoords='offset points',fontsize=8,color=COLORS[engine])
            ax.axhline(.95,color='#555',ls='--',lw=1,label='Confirmation target')
            ax.set(xlabel='Median serial development-query latency (ms)',ylabel='Mean exact top-10 recall',title='Unfiltered ANN development probes')
            ax.legend(fontsize=8)
            frozen = ['PostgreSQL']
            confirmation=result/'weaviate-clean-orchestration-confirmation.json'
            if confirmation.exists() and json.loads(confirmation.read_text()).get('complete') is True:
                frozen.append('Weaviate')
            save(fig,'recall-versus-latency','Development probes, not open-loop serving latency. Frozen rebuild confirmations: '+ ' and '.join(frozen)+'. These are not new sweeps. Labels show effort endpoints; intermediate settings remain in the recall CSVs. Turbopuffer uses ANN pool size before truncation to 100; Pinecone has one provider-controlled point, with no exposed effort parameter; self-hosted engines use adapter effort. Different recall and region placement preclude an equal-recall speed ranking.')
    filtering=read('filtering.csv')
    if filtering is not None:
        data=filtering[filtering['case'].str.startswith('synthetic_lt_')]
        fig,ax=plt.subplots(figsize=(8,5))
        for engine,group in data.groupby('engine',sort=False):
            group=group.sort_values('selectivity')
            y=group.strict_recall_at_10
            ax.errorbar(100*group.selectivity,y,yerr=np.vstack([y-group.bootstrap_95_low,group.bootstrap_95_high-y]),fmt='o-',color=COLORS[engine],label=engine,capsize=3)
        ax.axhline(.95,color='#555',ls='--',lw=1)
        ax.set(xscale='log',xlabel='Eligible fraction of catalog (%)',ylabel='Mean exact top-10 recall',title='Filtered ANN recall — synthetic numeric ranges')
        ax.legend(fontsize=8)
        save(fig,'filtered-recall','After contention restoration and cold/idle diagnostics, before standalone bulk/freshness mutations; frozen settings, 200 validation queries/stratum. Individual 95% query-bootstrap intervals; synthetic seed 20261126.')
    facets=read('faceting.csv')
    filtered_latency=read('filtered-latency.csv')
    if filtered_latency is not None and filtering is not None:
        data=filtered_latency.merge(filtering[['engine','case','selectivity']],on=['engine','case'],validate='many_to_one')
        data=data[data['case'].str.startswith('synthetic_lt_')]
        fig,ax=plt.subplots(figsize=(10,5))
        for (engine,repeat),group in data.groupby(['engine','repeat'],sort=False):
            group=group.sort_values('selectivity')
            ax.plot(100*group.selectivity,group.p95_ms,marker=['o','s','^'][repeat],
                    color=COLORS[engine],alpha=.7)
        ax.set(xscale='log',yscale='log',xlabel='Eligible fraction of catalog (%)',ylabel='Conditional-success serial p95 (ms)',
               title='Filtered latency — synthetic numeric ranges')
        handles=[Line2D([],[],color=COLORS[e],label=e) for e in data.engine.unique()]
        handles += [Line2D([],[],color='#555',marker=m,linestyle='none',label=f'Repeat {r+1}') for r,m in enumerate(['o','s','^'])]
        ax.legend(handles=handles,fontsize=8,loc='upper left',bbox_to_anchor=(1.02,1))
        save(fig,'filtered-latency','After standalone synthetic mutations and restoration; 200 queries/stratum/repeat. Both axes are logarithmic. Same-request recall is in filtered-latency.csv; earlier audit intervals describe a different index state. Vespa uses the ENG-107 replacement graph. Turbopuffer is cross-region and fails the recall gate. Not equal-recall speed or capacity rankings.')
    if facets is not None:
        fig,axes=plt.subplots(1,2,figsize=(10,5),sharey=True)
        for ax,(facet,group) in zip(axes,facets.groupby('facet',sort=True)):
            engines=list(group.engine.unique())
            for x,engine in enumerate(engines):
                repeats=group[group.engine==engine].groupby('repeat').added_ms.median()
                ax.scatter([x]*len(repeats),repeats,color=COLORS[engine],s=25)
            ax.axhline(0,color='#888',lw=.8)
            ax.set_xticks(range(len(engines)),engines,rotation=45,ha='right')
            ax.set_title(facet.replace('_',' '))
            ax.set_ylabel('Median added facet latency per repeat (ms)')
        fig.suptitle('Full-result facets with synthetic numeric ranges')
        save(fig,'facet-latency','Paired serial diagnostic with the same lexical gate on both sides; dots retain each repeat. Includes client assembly where needed. Turbopuffer uses cross-region sequential API calls.')
    ranking=read('ranking.csv')
    if ranking is not None:
        fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
        for ax,query_set in zip(axes,['golden','short']):
            for (engine,depth),group in ranking[ranking['set']==query_set].groupby(['engine','depth'],sort=False):
                ax.scatter(group.added_p95_ms,group.ndcg_gain,marker='o' if depth==50 else '^',color=COLORS[engine],label=f'{engine}, {depth}')
            ax.axhline(0,color='#888',lw=.8)
            ax.set(xlabel='Added serial rerank p95 per repeat (ms)',ylabel='Mean nDCG@10 gain',title=query_set)
            ax.set_xscale('log')
        axes[1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1.02,1))
        note='Fixed first-stage candidates. Dots retain three repeats. Managed hosted models differ from the shared MiniLM CPU model; see ranking.csv.'
        if 'vespa' in set(ranking.engine):
            note+=' Vespa uses fixed 512-token tensors and byte-preserved continuation across server generations; client ONNX batches pad to their longest input. Shared weights do not imply equal inference efficiency.'
        if 'pinecone' in set(ranking.engine):
            note+=' Pinecone API latency excludes quota-admission wait and conditions on success: one 429 was retained and explicitly reattempted (7,801 measured attempts). Failed-call duration is unavailable. No concurrent reranking capacity is measured.'
        save(fig,'reranking-gain-latency',note)
    ingest=read('ingest.csv')
    updates=read('updates.csv')
    if ingest is not None:
        fig,axes=plt.subplots(1,2,figsize=(11,5))
        engines=list(ingest.engine)
        axes[0].bar(engines,ingest.documents/ingest.seconds_including_refresh,color=[COLORS[e] for e in engines])
        axes[0].set(title='Full-corpus ingest including explicit readiness',ylabel='Documents per second')
        if updates is not None:
            positions={engine:i for i,engine in enumerate(engines)}
            for number,(operation,group) in enumerate(updates.groupby('operation',sort=True)):
                axes[1].scatter([positions[e]+.15*(number-1) for e in group.engine],
                                group.documents_per_second_ack,marker=['o','s','^'][number],label=operation)
            axes[1].set_xticks(range(len(engines)),engines)
            axes[1].legend(title='Operation',loc='upper left',bbox_to_anchor=(1.02,1))
            axes[1].set(title='Synthetic bulk mutations: acknowledgment',ylabel='Documents per second (log scale)',yscale='log',xlabel='')
        else:
            axes[1].text(.5,.5,'Bulk mutation results pending',ha='center',va='center',transform=axes[1].transAxes)
        for ax in axes:
            ax.tick_params(axis='x',rotation=45)
        note='Ingest bars and mutation dots are single full-workload observations; mutation throughput uses a logarithmic scale. Freshness has separate repeats. No re-embedding during synthetic mutations.'
        if 'vespa' in set(ingest.engine):
            note+=' Vespa ingestion includes preparing its stored 512-token document tensors for native reranking.'
        if updates is not None and 'pinecone' in set(updates.engine):
            note+=' Pinecone dots count fully acknowledged batches over all attempt time; rejected batches remain in updates.csv. Partly accepted split batches make throughput a lower bound.'
        save(fig,'ingest-update-throughput',note)
    freshness_parts=[read(e+'-freshness.csv') for e in ENGINES]
    freshness_parts=[f[f.arrival_seed==20261128] for f in freshness_parts if f is not None and 'arrival_seed' in f]
    freshness=pd.concat(freshness_parts,ignore_index=True) if freshness_parts else None
    if freshness is not None:
        fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for ax,operation in zip(axes,['patch','upsert','delete']):
            for engine,group in freshness[freshness.operation==operation].groupby('engine',sort=False):
                values=np.sort(group.write_to_searchable_upper_ms.dropna().to_numpy())
                if len(values): ax.step(np.maximum(values,.001),np.arange(1,len(values)+1)/len(group),where='post',color=COLORS[engine],label=engine)
            ax.set(xscale='log',ylim=(0,1.01),xlabel='Observed upper bound (ms)',title=operation)
        axes[0].set_ylabel('Fraction of all probes')
        axes[-1].legend(fontsize=7)
        save(fig,'write-to-searchable','Synthetic mutations, 3 × 100 probes with seeded arrival pauses. Includes acknowledgment and polling; censored probes remain in denominator.')
    serving=read('serving.csv')
    if serving is not None:
        measured=serving[(serving.phase=='measured') & (serving.workload=='blend') & (serving.concurrency==128)]
        if len(measured):
            fig,axes=plt.subplots(1,2,figsize=(11,5))
            for engine,group in measured.groupby('engine',sort=False):
                label=engine
                if 'recall_target_met_validation' in group and not group.recall_target_met_validation.eq(True).all():
                    label+=' (recall gate not met)'
                for ax,column,scale in [(axes[0],'latency_ms_successes.p95',1),(axes[1],'error_fraction',100)]:
                    ax.scatter(group.offered_qps,scale*group[column],label=label,color=COLORS[engine],alpha=.7)
                    ax.set_xscale('log')
                    ax.set_xlabel('Offered queries per second')
            axes[0].axhline(200,color='#555',ls='--',lw=1)
            axes[1].axhline(1,color='#555',ls='--',lw=1)
            axes[0].set(title='Conditional-success p95',ylabel='End-to-end latency (ms; log scale)',yscale='log')
            axes[1].set(title='All scheduled measured arrivals',ylabel='Timeouts, rejections and errors (%)')
            axes[1].legend(fontsize=8)
            fig.suptitle('Warm serving: declared synthetic blend, concurrency 128')
            save(fig,'serving-rate-latency','Each dot is one repeat; coincident dots overlap. Warmup discarded. Dashed lines are the declared SLO. Unequal-recall results are qualified, not speed rankings. Turbopuffer includes cross-region API calls. Coarse rate grid, not maximum capacity.')
    costs=read('monthly-cost.csv')
    if costs is not None:
        costs=costs[costs.offered_qps==300]
        fig,ax=plt.subplots(figsize=(11,max(5,len(costs)*.4)))
        labels=costs.engine+' / '+costs.scenario.str.replace('_',' ')
        positions=np.arange(len(costs))
        ax.scatter(costs.monthly_usd,positions,color=[COLORS[e] for e in costs.engine],s=50)
        ax.set_yticks(positions,labels)
        for x,y in zip(costs.monthly_usd,positions):
            ax.annotate(f'${x:,.0f}',(x,y),xytext=(6,5),textcoords='offset points',fontsize=9)
        ax.set(xlabel='USD/month, list-price scenario at 300 QPS',title='Cost arithmetic — capacity qualifications in table')
        ax.set_xscale('log')
        ax.margins(x=.2,y=.3)
        ax.grid(axis='x',color='#ddd',ls=':')
        save(fig,'cost-comparison','Synthetic blend; unvalidated scale-out from a coarse rate grid. Excludes query encoding and staff. Dots show arithmetic, not capacity or HA proof. Both managed configurations fail the recall gate; their points are measured usage plus a one-host lower bound, not equivalent capacity. Provider quotas and alternative native fusion paths are not modeled.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    main(parser.parse_args())
