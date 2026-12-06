"""All quantitative results; no manual scores or fabricated structural success rates."""
import json
import pandas as pd
from config import OUT, METHODS, CONDITIONS, FINGERPRINT, jobs, complete, record_path, SETTINGS

def load_results():
    rows=[]
    for j in jobs():
        if not complete(j): raise RuntimeError('Missing generation: '+j['id'])
        r=json.loads(record_path(j).read_text())
        c=json.loads((OUT/'clip_records'/(j['id']+'.json')).read_text())
        if c['fingerprint']!=FINGERPRINT or c['id']!=j['id'] or c['clip_model']!=SETTINGS['clip_model']:
            raise RuntimeError('Mismatched CLIP record: '+j['id'])
        r['clip_score']=c['clip_score']
        rows.append(r)
    df=pd.DataFrame(rows).drop(columns='fingerprint')
    if len(df)!=90 or df.id.nunique()!=90: raise RuntimeError('Expected exactly 90 unique generated samples')
    if df[['clip_score','latency_sec']].isna().any().any(): raise RuntimeError('Missing numerical results')
    df['method_label']=df.method.map(METHODS)
    return df

def summarize(df, keys):
    s=df.groupby(keys,sort=False).agg(n=('id','size'), clip_mean=('clip_score','mean'),
        clip_std=('clip_score','std'), latency_mean_sec=('latency_sec','mean'),
        latency_std_sec=('latency_sec','std'), safety_flagged_n=('safety_flagged',lambda v: sum(x is True or x==True for x in v))).reset_index()
    other=[k for k in keys if k!='method']
    b=s[s.method=='baseline'][other+['latency_mean_sec']].rename(columns={'latency_mean_sec':'baseline_latency'})
    if other: s=s.merge(b,on=other,how='left',validate='many_to_one')
    else: s['baseline_latency']=b.iloc[0].baseline_latency
    s['speedup_vs_baseline']=s.baseline_latency/s.latency_mean_sec
    s['method_label']=s.method.map(METHODS)
    return s.drop(columns='baseline_latency')

def main():
    df=load_results()
    out=OUT/'metrics'; out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'raw_results.csv',index=False)
    df[['id','method','scene','condition','seed','clip_score']].to_csv(out/'clip_scores.csv',index=False)
    summarize(df,['method']).to_csv(out/'summary_results.csv',index=False,float_format='%.6f')
    summarize(df,['condition','method']).to_csv(out/'condition_results.csv',index=False,float_format='%.6f')
    summarize(df,['scene','condition','method']).to_csv(out/'scene_results.csv',index=False,float_format='%.6f')
    # Paired contrasts: same scene/condition/seed. Positive delta CLIP = higher for B;
    # negative delta latency = faster for B.
    pairs=[]
    for a,b in [('baseline','raunet'),('raunet','hidiffusion'),('baseline','hidiffusion')]:
        for (scene,condition,seed),g in df.groupby(['scene','condition','seed'],sort=False):
            g=g.set_index('method'); x,y=g.loc[a],g.loc[b]
            pairs.append(dict(method_a=a,method_b=b,scene=scene,condition=condition,seed=seed,
                delta_clip_b_minus_a=y.clip_score-x.clip_score,
                delta_latency_b_minus_a=y.latency_sec-x.latency_sec,
                speedup_a_over_b=x.latency_sec/y.latency_sec))
    p=pd.DataFrame(pairs); p.to_csv(out/'paired_differences.csv',index=False,float_format='%.6f')
    p.groupby(['method_a','method_b','condition'],sort=False).agg(n=('seed','size'),
        mean_delta_clip=('delta_clip_b_minus_a','mean'),mean_delta_latency=('delta_latency_b_minus_a','mean'),
        mean_pair_speedup=('speedup_a_over_b','mean')).reset_index().to_csv(out/'paired_summary.csv',index=False,float_format='%.6f')
    # Local vs long-range descriptive differences (different prompts, not aligned images).
    q=summarize(df,['condition','method']).set_index(['method','condition'])
    delta=[]
    for m in METHODS:
        l,r=q.loc[(m,'local')],q.loc[(m,'long_range')]
        delta.append(dict(method=m,local_clip=l.clip_mean,long_range_clip=r.clip_mean,
            delta_clip_long_minus_local=r.clip_mean-l.clip_mean,local_latency_sec=l.latency_mean_sec,
            long_range_latency_sec=r.latency_mean_sec))
    pd.DataFrame(delta).to_csv(out/'local_vs_long_range.csv',index=False,float_format='%.6f')
    print(summarize(df,['method']).to_string(index=False))

if __name__=='__main__': main()
