"""Replay the first paired severe-fault test episode, with seed 11 policies."""
import json,csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from run import ROOT,ActorCritic,write_csv
from simulator import Arena,rule,LIMIT

def main():
    torch.set_num_threads(1); cfg=json.loads((ROOT/'results/config.json').read_text()); seed=cfg['seeds'][0]; traces=[]
    fig,ax=plt.subplots(figsize=(6,6),layout='constrained')
    for method,dim,color in [('fixed',18,'#64748b'),('rule',18,'#d97706'),('ppo_blind',15,'#2563eb'),('ppo_health',18,'#0d9488')]:
        e=Arena(cfg['episodes_per_condition'],cfg['test_seed'],'combined50'); obs=e.observe(); points=[e.pos[0].copy()]
        if method=='fixed':
            for c,r in zip(e.centers[0],e.rad[0]):
                if r: ax.add_patch(Circle(c,r,color='#cbd5e1',ec='#64748b'))
            ax.scatter(*e.pos[0],marker='o',color='black',label='Start'); ax.scatter(*e.goal[0],marker='*',s=130,color='black',label='Goal')
        if method.startswith('ppo'):
            model=ActorCritic(dim); model.load_state_dict(torch.load(ROOT/'models'/f'ppo_{dim}_{seed}.pt',weights_only=True))
        for t in range(LIMIT):
            if method=='fixed': a=np.full(e.n,2)
            elif method=='rule': a=rule(obs,cfg['chosen_thresholds'])
            else:
                with torch.no_grad(): a=model(torch.from_numpy(obs[:,:dim]))[0].logits.argmax(1).numpy()
            obs,r,d,o=e.step(a); points.append(e.pos[0].copy()); traces.append(dict(method=method,step=t+1,x=e.pos[0,0],y=e.pos[0,1],action=int(a[0]),outcome=int(o[0])))
            if d[0]: break
        pts=np.array(points); ax.plot(pts[:,0],pts[:,1],label=method,color=color,alpha=.9)
    ax.set(xlim=(0,10),ylim=(0,10),aspect='equal',xlabel='x (m)',ylabel='y (m)',title='Combined 50%: test episode 0 (seed 9901)'); ax.legend(fontsize=8); fig.savefig(ROOT/'results'/'trajectory.png',dpi=180); plt.close(fig); write_csv(ROOT/'results'/'trajectory.csv',traces)
if __name__=='__main__': main()
