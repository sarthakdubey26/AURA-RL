"""Create numerical tables and plots from saved evaluation and training CSVs."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import ROOT,write_csv
from simulator import REGIMES
METHODS=['fixed','rule','ppo_blind','ppo_health']; LABELS=['Fixed','Rule','PPO blind','AURA-RL']; COLORS=['#64748b','#d97706','#2563eb','#0d9488']
R=ROOT/'results'
def aggregate(rows):
    n=len(rows); successes=[float(x['seconds']) for x in rows if x['outcome']=='success']; acts=np.array([[int(x[k]) for k in ('pause','slow','normal')] for x in rows]).sum(0)
    return dict(n=n,success_pct=round(100*len(successes)/n,2),collision_pct=round(100*sum(x['outcome']=='collision' for x in rows)/n,2),timeout_pct=round(100*sum(x['outcome']=='timeout' for x in rows)/n,2),mean_success_seconds=round(float(np.mean(successes)),2) if successes else '',mean_reward=round(float(np.mean([float(x['reward']) for x in rows])),2),pause_pct=round(100*acts[0]/acts.sum(),2),slow_pct=round(100*acts[1]/acts.sum(),2),normal_pct=round(100*acts[2]/acts.sum(),2))
def main():
    rows=list(csv.DictReader((R/'episodes.csv').open())); cfg=json.loads((R/'config.json').read_text()); out=[]; seedrows=[]
    for regime in REGIMES:
        for method in METHODS:
            selected=[x for x in rows if x['method']==method and x['regime']==regime]; out.append(dict(regime=regime,method=method,**aggregate(selected)))
            expected=cfg['episodes_per_condition']*(len(cfg['seeds']) if method.startswith('ppo') else 1); assert len(selected)==expected,(method,regime,len(selected),expected)
            for seed in sorted({x['train_seed'] for x in selected}):
                one=[x for x in selected if x['train_seed']==seed]; seedrows.append(dict(regime=regime,method=method,train_seed=seed,**aggregate(one)))
    write_csv(R/'summary.csv',out); write_csv(R/'per_seed.csv',seedrows)
    x=np.arange(4); w=.19
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ax,metric,title in zip(axs,['success_pct','collision_pct'],['Goal success','Collision rate']):
        for i,(m,label,color) in enumerate(zip(METHODS,LABELS,COLORS)):
            vals=[next(z[metric] for z in out if z['regime']==r and z['method']==m) for r in REGIMES]; ax.bar(x+(i-1.5)*w,vals,w,label=label,color=color)
        ax.set_title(title); ax.set_xticks(x,['Clean','LiDAR 30%','Odometry','Combined 50%'],rotation=15); ax.set_ylim(0,100); ax.set_ylabel('Percent of episodes'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    axs[0].legend(fontsize=8,loc='upper right'); fig.savefig(R/'outcomes.png',dpi=180); plt.close(fig)
    log=list(csv.DictReader((R/'training.csv').open())); fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained')
    for dim,label,color in [('15','PPO blind',COLORS[2]),('18','AURA-RL',COLORS[3])]:
        allcurves=[]
        for seed in cfg['seeds']:
            v=[z for z in log if z['dim']==dim and z['seed']==str(seed)]; steps=np.array([int(z['steps']) for z in v]); ret=np.array([float(z['mean_return']) if z['mean_return'] else np.nan for z in v]); allcurves.append(ret); ax.plot(steps,ret,color=color,alpha=.22)
        mean=np.nanmean(allcurves,axis=0); ax.plot(steps,mean,color=color,lw=2,label=label)
    ax.set(xlabel='Environment interactions per model',ylabel='Mean recent episode return',title='Training curves (three seeds; thin lines are individual runs)'); ax.grid(alpha=.25); ax.legend(); fig.savefig(R/'learning.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained'); positions=np.arange(len(out)); bottom=np.zeros(len(out))
    for metric,label,color in [('pause_pct','Pause','#64748b'),('slow_pct','Cautious','#d97706'),('normal_pct','Nominal','#0d9488')]:
        values=np.array([z[metric] for z in out]); ax.bar(positions,values,bottom=bottom,label=label,color=color); bottom+=values
    ax.set_xticks(positions,[z['method'].replace('ppo_','') for z in out],rotation=60,fontsize=8); ax.set_ylabel('Action frequency (%)'); ax.set_title('Action selection: clean | LiDAR 30% | odometry | combined 50%'); ax.legend(ncols=3); ax.set_ylim(0,100); fig.savefig(R/'actions.png',dpi=180); plt.close(fig)
if __name__=='__main__': main()
