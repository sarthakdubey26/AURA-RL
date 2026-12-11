"""Vectorized 2D mobile robot simulator; metric units."""
import numpy as np
SPEEDS=np.array([0.,.10,.25]); ANGLES=np.linspace(-np.pi,np.pi,36,endpoint=False)
REGIMES=('clean','lidar30','odom','combined50'); DT=.2; LIMIT=300; RADIUS=.18

def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi

class Arena:
    def __init__(self,n,seed,regime='train'):
        self.n=n; self.rng=np.random.default_rng(seed); self.regime=regime
        self.pos=np.zeros((n,2)); self.est=self.pos.copy(); self.goal=self.pos.copy(); self.heading=np.zeros(n)
        self.centers=np.zeros((n,10,2)); self.rad=np.zeros((n,10)); self.t=np.zeros(n,int); self.onset=self.t.copy()
        self.loss=np.zeros(n); self.bias=np.zeros(n); self.freeze=np.zeros(n); self.prev=np.zeros(n); self.disagree=np.zeros(n)
        self.scan=np.ones((n,36))*3; self.valid=np.ones((n,36),bool); self.age=np.zeros(n)
        self.reset(np.arange(n)); self.observe(True)
    def reset(self,ids):
        for i in ids:
            p=self.rng.uniform(.6,9.4,2)
            while True:
                g=self.rng.uniform(.6,9.4,2)
                if 2<=np.linalg.norm(g-p)<=5: break
            self.pos[i]=self.est[i]=p; self.goal[i]=g; self.heading[i]=self.rng.uniform(-np.pi,np.pi)
            count=self.rng.integers(6,11); self.rad[i]=0; self.centers[i]=100
            for j in range(count):
                while True:
                    c=self.rng.uniform(.6,9.4,2); r=self.rng.uniform(.25,.60)
                    if min(np.linalg.norm(c-p),np.linalg.norm(c-g))>r+.45 and (j==0 or np.all(np.linalg.norm(self.centers[i,:j]-c,axis=1)>self.rad[i,:j]+r+.1)): break
                self.centers[i,j]=c; self.rad[i,j]=r
            regime=self.rng.choice(['clean','lidar30','odom','combined_train']) if self.regime=='train' else self.regime
            self.loss[i]={'clean':0,'lidar30':.30,'odom':0,'combined_train':self.rng.uniform(.15,.40),'combined50':.50}[regime]
            self.bias[i]=self.rng.uniform(.15,.45)*self.rng.choice([-1,1]) if regime in ('odom','combined_train','combined50') else 0
            self.freeze[i]=.25 if regime in ('combined_train','combined50') else 0
            self.onset[i]=self.rng.integers(5,31); self.t[i]=0; self.prev[i]=0; self.disagree[i]=0; self.age[i]=0; self.scan[i]=3; self.valid[i]=True
    def observe(self,update=False,fresh=None):
        if update:
            ang=self.heading[:,None]+ANGLES; dx=np.cos(ang); dy=np.sin(ang); delta=self.centers-self.pos[:,None,:]
            proj=dx[:,:,None]*delta[:,None,:,0]+dy[:,:,None]*delta[:,None,:,1]
            disc=proj**2-np.sum(delta**2,axis=2)[:,None,:]+self.rad[:,None,:]**2
            hit=proj-np.sqrt(np.maximum(disc,0)); hit=np.where((disc>=0)&(hit>=0)&(self.rad[:,None,:]>0),hit,3.)
            with np.errstate(divide='ignore',invalid='ignore'):
                wx=np.where(dx>0,(10-self.pos[:,0,None])/dx,-self.pos[:,0,None]/dx); wy=np.where(dy>0,(10-self.pos[:,1,None])/dy,-self.pos[:,1,None]/dy)
            raw=np.clip(np.minimum(hit.min(2),np.minimum(wx,wy)),0,3); active=self.t>=self.onset
            valid=self.rng.random((self.n,36))>=self.loss[:,None]*active[:,None]
            noise=self.rng.normal(0,.03,(self.n,36))*((self.loss>0)&active)[:,None]
            raw=np.where(valid,np.clip(raw+noise,0,3),3.); frozen=(self.rng.random(self.n)<self.freeze)&active
            if fresh is not None: frozen[fresh]=False
            self.scan=np.where(frozen[:,None],self.scan,raw); self.valid=np.where(frozen[:,None],self.valid,valid); self.age=np.where(frozen,self.age+DT,0.)
        d=self.goal-self.est; bearing=wrap(np.arctan2(d[:,1],d[:,0])-self.heading)
        return np.column_stack([self.scan.reshape(self.n,12,3).min(2)/3,np.clip(np.linalg.norm(d,axis=1)/10,0,1),bearing/np.pi,self.prev/.25,self.valid.mean(1),np.clip(self.age,0,1),np.clip(self.disagree/.25,0,1)]).astype(np.float32)
    def step(self,actions,auto_reset=False):
        old=np.linalg.norm(self.goal-self.pos,axis=1); bearing=self.observe()[:,13]*np.pi
        rep=np.clip((.9-self.scan)/.9,0,1)*self.valid; turn=1.5*bearing-3*np.sum(rep*np.sin(ANGLES),axis=1)/36
        front=np.abs(ANGLES)<=.36; left=(ANGLES>.2)&(ANGLES<1.5); right=(ANGLES<-.2)&(ANGLES>-1.5)
        danger=self.scan[:,front].min(1)<.65; side=np.where(self.scan[:,left].mean(1)>=self.scan[:,right].mean(1),1.,-1.)
        omega=np.clip(np.where(danger,side,turn),-1,1); v=SPEEDS[np.asarray(actions)]
        self.heading=wrap(self.heading+DT*omega); direction=np.column_stack([np.cos(self.heading),np.sin(self.heading)])
        self.pos+=DT*v[:,None]*direction; measured=v*(1+self.bias*(self.t>=self.onset)); self.est+=DT*measured[:,None]*direction
        self.disagree=np.abs(measured-v); self.prev=v; self.t+=1; dist=np.linalg.norm(self.goal-self.pos,axis=1)
        collision=np.any((np.linalg.norm(self.centers-self.pos[:,None,:],axis=2)<self.rad+RADIUS)&(self.rad>0),axis=1)|np.any((self.pos<RADIUS)|(self.pos>10-RADIUS),axis=1)
        success=(dist<=.3)&~collision; timeout=(self.t>=LIMIT)&~collision&~success; done=collision|success|timeout
        reward=4*(old-dist)-.05+80*success-80*collision-20*timeout; outcome=np.where(success,1,np.where(collision,2,np.where(timeout,3,0)))
        ids=np.flatnonzero(done) if auto_reset else np.array([],int)
        if len(ids): self.reset(ids)
        return self.observe(True,ids),reward.astype(np.float32),done,outcome

def rule(obs,thresholds):
    near,slow,valid_pause,valid_slow=thresholds; front=3*obs[:,5:7].min(1)
    pause=(front<near)|(obs[:,15]<valid_pause)|(obs[:,16]>.6)
    cautious=(front<slow)|(obs[:,15]<valid_slow)|(obs[:,16]>.1)|(obs[:,17]>.25)
    return np.where(pause,0,np.where(cautious,1,2))
