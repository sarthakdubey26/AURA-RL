"""Run native PyTorch PPO and paired evaluation, with disjoint dev/test seeds."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from simulator import Arena,REGIMES,LIMIT,DT,rule
ROOT=Path(__file__).resolve().parent
class ActorCritic(nn.Module):
    def __init__(self,dim):
        super().__init__(); self.actor=nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,3)); self.critic=nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
    def forward(self,x): return Categorical(logits=self.actor(x)),self.critic(x).squeeze(-1)

def train(dim,seed,steps):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); env=Arena(32,seed); model=ActorCritic(dim); opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    obs=env.observe(); logs=[]; returns=np.zeros(env.n); completed=[]; H=64; N=env.n
    for update in range(math.ceil(steps/(H*N))):
        X=[]; A=[]; P=[]; V=[]; R=[]; D=[]
        for _ in range(H):
            x=torch.from_numpy(obs[:,:dim])
            with torch.no_grad(): dist,val=model(x); a=dist.sample(); lp=dist.log_prob(a)
            obs,r,d,_=env.step(a.numpy(),True); X.append(x); A.append(a); P.append(lp); V.append(val.numpy()); R.append(r); D.append(d)
            returns+=r; completed.extend(returns[d].tolist()); returns[d]=0
        with torch.no_grad(): next_v=model(torch.from_numpy(obs[:,:dim]))[1].numpy()
        adv=np.zeros((H,N),np.float32); gae=np.zeros(N)
        for t in reversed(range(H)):
            mask=1-np.asarray(D[t],float); delta=R[t]+.99*next_v*mask-V[t]; gae=delta+.99*.95*mask*gae; adv[t]=gae; next_v=V[t]
        target=torch.from_numpy((adv+np.asarray(V)).reshape(-1)); adv=torch.from_numpy(adv.reshape(-1)); adv=(adv-adv.mean())/(adv.std()+1e-8)
        x=torch.cat(X); a=torch.cat(A); p=torch.cat(P)
        for _ in range(4):
            for ids in np.array_split(rng.permutation(H*N),H*N//64):
                dist,val=model(x[ids]); ratio=(dist.log_prob(a[ids])-p[ids]).exp(); loss=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()+.5*(val-target[ids]).square().mean()-.01*dist.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),.5); opt.step()
        logs.append(dict(dim=dim,seed=seed,steps=(update+1)*H*N,episodes=len(completed),mean_return=float(np.mean(completed[-100:])) if completed else ''))
        if update%5==0: print('train',logs[-1],flush=True)
    torch.save(model.state_dict(),ROOT/'models'/f'ppo_{dim}_{seed}.pt'); return model,logs

def evaluate(method,regime,seed,n,model=None,dim=18,thresholds=None,train_seed=''):
    env=Arena(n,seed,regime); obs=env.observe(); done=np.zeros(n,bool); rewards=np.zeros(n); outcomes=np.zeros(n,int); lengths=np.zeros(n,int); actions=np.zeros((n,3),int)
    for t in range(LIMIT):
        if method=='fixed': a=np.full(n,2)
        elif method=='rule': a=rule(obs,thresholds)
        else:
            with torch.no_grad(): a=model(torch.from_numpy(obs[:,:dim]))[0].logits.argmax(1).numpy()
        active=~done; actions[np.arange(n)[active],a[active]]+=1; obs,r,d,o=env.step(a); rewards[active]+=r[active]; lengths[active]+=1; outcomes[active&d]=o[active&d]; done|=d
        if done.all(): break
    assert done.all()
    return [dict(method=method,regime=regime,train_seed=train_seed,scenario_seed=seed,episode=i,outcome=['none','success','collision','timeout'][outcomes[i]],reward=round(rewards[i],5),seconds=round(lengths[i]*DT,2),pause=int(actions[i,0]),slow=int(actions[i,1]),normal=int(actions[i,2])) for i in range(n)]

def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=300000); p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); p.add_argument('--episodes',type=int,default=100); p.add_argument('--dev-episodes',type=int,default=24); a=p.parse_args(); torch.set_num_threads(1)
    candidates=[(.30,.65,.20,.55),(.45,.75,.35,.65),(.25,.50,.10,.45),(.50,1.,.35,.75)]
    scores=[]
    for th in candidates:
        rows=sum([evaluate('rule',r,6501,a.dev_episodes,thresholds=th) for r in ['clean','lidar30','odom','combined_train']],[]); scores.append(float(np.mean([x['reward'] for x in rows])))
    th=candidates[int(np.argmax(scores))]; print('dev',th,scores,flush=True)
    metadata=dict(requested_steps=a.steps,actual_steps=math.ceil(a.steps/2048)*2048,seeds=a.seeds,episodes_per_condition=a.episodes,dev_episodes=a.dev_episodes,dev_seed=6501,test_seed=9901,threshold_candidates=candidates,dev_scores=scores,chosen_thresholds=th,implementation='native PyTorch PPO; vectorized NumPy simulator; 4 epochs, GAE .95, entropy .01')
    (ROOT/'results'/'config.json').write_text(json.dumps(metadata,indent=2)); logs=[]; allrows=[]
    for r in REGIMES:
        for m in ['fixed','rule']: allrows+=evaluate(m,r,9901,a.episodes,thresholds=th)
    write_csv(ROOT/'results'/'episodes.csv',allrows)
    for seed in a.seeds:
        for dim in [15,18]:
            model,log=train(dim,seed,a.steps); logs+=log; write_csv(ROOT/'results'/'training.csv',logs)
            for r in REGIMES: allrows+=evaluate('ppo_health' if dim==18 else 'ppo_blind',r,9901,a.episodes,model,dim,train_seed=seed)
            write_csv(ROOT/'results'/'episodes.csv',allrows)
    print('COMPLETE',len(allrows),flush=True)
if __name__=='__main__': main()
