"""Courier delay risk engine.
Learns from the CN-level history (the 45-column data file) and scores a new consignment
for every courier that serves the pincode: chance of pickup delay, delivery delay vs TAT, and overall
lateness counted from manifestation, plus the reasons behind the risk.
Only numpy and pandas are needed."""
import numpy as np, pandas as pd, pickle, datetime as dt

COLMAP = {'CN number':'CN','Courier':'Cr','Delivery week':'Week','Origin hub':'Orig','Destination hub':'Dest',
 'Origin zone':'OZ','Destination zone':'DZ','Consignee pincode':'Pin','Consignee city':'City',
 'Previous courier (filled = CN was re-assigned)':'Prev','Manifestation date and time':'Man','Pickup completed (date and time)':'Pick',
 'First attempt delivery date':'FA','Promised TAT (days)':'TAT','Picked up late? (1 = yes, 0 = no)':'PLate','Late vs TAT? (1 = yes, 0 = no)':'Late',
 'Re-assigned? (1 = yes)':'Resg','Order creation (date and time)':'Crt','Manifested late? (1 = yes, 0 = no)':'IntLate',
 'Chargeable weight':'Wt','Late vs TAT, counted from manifestation? (1 = yes, 0 = no)':'MLate'}
COURIERS = ['Courier A','Courier A Express','Courier B','Courier B Express']
WD = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
WBANDS = [(1,'Up to 1 kg'),(5,'Over 1 to 5 kg'),(20,'Over 5 to 20 kg'),(100,'Over 20 to 100 kg'),(1e12,'Over 100 kg')]
DEFAULT_HOLIDAYS = {'2026-11-08':'Diwali'}

def mode1(s):
    m=s.dropna().mode(); return m.iat[0] if len(m) else None
def wband(w):
    if w is None or (isinstance(w,float) and np.isnan(w)): return 'Unknown'
    for lim,lab in WBANDS:
        if w<=lim: return lab
def sig(z): return 1/(1+np.exp(-np.clip(z,-30,30)))
def logit(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))

# ---------------------------------------------------------------- data
def load_history(path):
    usecols=list(COLMAP)
    D=pd.read_csv(path,usecols=lambda c:c in COLMAP,dtype={'Consignee pincode':str,'CN number':str,'Origin zone':str,'Destination zone':str},keep_default_na=False,na_values=[''],low_memory=False).rename(columns=COLMAP)
    for c in ['OZ','DZ']: D[c]=D[c].fillna('None')
    for c in ['TAT','PLate','Late','Resg','IntLate','Wt','MLate']: D[c]=pd.to_numeric(D[c],errors='coerce')
    D['Prev']=D.Prev.replace('',np.nan)
    for c in ['Man','Pick','FA','Crt']: D[c]=pd.to_datetime(D[c],errors='coerce')
    D['Pin']=D.Pin.astype(str).str.replace(r'\.0$','',regex=True)
    D['wk']=D.Week.str.extract(r'(\d+)').astype(int)[0]
    return D

def add_plan_features(D, holidays, cutoff=16):
    """Features known at allocation time. D needs Cr, Orig, Pin, Man, TAT (+ optional Wt, Crt)."""
    hol=set(pd.to_datetime(list(holidays)).normalize())
    halo=hol|{h+pd.Timedelta(days=k) for h in hol for k in (1,2)}
    mins=D.Man.dt.hour*60+D.Man.dt.minute
    D['after_cut']=(mins>cutoff*60).astype(float)
    D['ExpP']=D.Man.dt.normalize()+pd.to_timedelta(D.after_cut,unit='D')
    D['pwd']=D.ExpP.dt.weekday
    tat=D.TAT.fillna(4).astype(int)
    D['DueFA']=D.ExpP+pd.to_timedelta(tat,unit='D')
    D['twd']=D.DueFA.dt.weekday
    D['hol_pick']=D.ExpP.isin(hol).astype(float)
    win=np.zeros(len(D))
    e=D.ExpP.values; t=tat.values
    hv=np.array(sorted(halo),dtype='datetime64[ns]')
    if len(hv):
        for h in hv:
            win+=((h>e)&(h<=e+t.astype('timedelta64[D]'))).astype(float)
    D['hol_win']=(win>0).astype(float)
    D['WB']=[wband(x) for x in D.Wt] if 'Wt' in D else 'Unknown'
    return D

# ---------------------------------------------------------------- encodings
class Enc:
    """Weighted, shrunk rate table: rate(keys) = (sum w*y + m*prior) / (sum w + m)."""
    def __init__(self,keys,m=20): self.keys=keys; self.m=m; self.t={}
    def fit(self,df,y,w):
        g=pd.DataFrame({k:df[k].values for k in self.keys}); g['sy']=y*w; g['sw']=w; g['n']=1
        a=g.groupby(self.keys)[['sy','sw','n']].sum()
        self.t={k:(r.sy,r.sw,r.n) for k,r in zip(a.index,a.itertuples())}
        return self
    def rate(self,df,prior):
        ks=list(zip(*[df[k].values for k in self.keys])) if len(self.keys)>1 else list(df[self.keys[0]].values)
        sy=np.array([self.t.get(k,(0,0,0))[0] for k in ks]); sw=np.array([self.t.get(k,(0,0,0))[1] for k in ks])
        return (sy+self.m*prior)/(sw+self.m)
    def count(self,df):
        ks=list(zip(*[df[k].values for k in self.keys])) if len(self.keys)>1 else list(df[self.keys[0]].values)
        return np.array([self.t.get(k,(0,0,0))[2] for k in ks])

def fit_logit(X,y,w,l2=1.0,it=30):
    X=np.column_stack([np.ones(len(X)),X]); b=np.zeros(X.shape[1])
    R=l2*np.eye(X.shape[1]); R[0,0]=0
    for _ in range(it):
        p=sig(X@b); W=w*p*(1-p)
        H=X.T@(X*W[:,None])+R; g=X.T@(w*(y-p))-R@b
        step=np.linalg.solve(H,g); b+=step
        if np.abs(step).max()<1e-7: break
    return b
def pred_logit(b,X): return sig(np.column_stack([np.ones(len(X)),X])@b)

def auc(y,p):
    y=np.asarray(y); p=np.asarray(p); o=np.argsort(p); r=np.empty(len(p)); r[o]=np.arange(1,len(p)+1)
    # average ranks for ties
    s=pd.Series(p); r=s.rank().values
    n1=y.sum(); n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0) if n1 and n0 else np.nan

# ---------------------------------------------------------------- model
PICK_SPECS=[('p_hub',['Cr','Orig']),('p_wd',['Cr','pwd']),('p_hubwd',['Cr','Orig','pwd']),('p_hubcut',['Cr','Orig','after_cut']),('p_hwc',['Cr','Orig','pwd','after_cut'])]
DEL_SPECS=[('d_city',['Cr','City']),('d_pin',['Cr','Pin']),('d_dest',['Cr','Dest']),('d_tat',['Cr','TAT']),
           ('d_twd',['Cr','twd']),('d_hub',['Cr','Orig']),('d_wb',['Cr','WB'])]

class RiskModel:
    def __init__(self,holidays=None,half_life=3.0,m=20):
        self.holidays=dict(holidays or DEFAULT_HOLIDAYS); self.hl=half_life; self.m=m

    # priors chain so small groups fall back to larger ones
    def _pick_rates(self,df,E,base):
        p0=base['PLate'].reindex(df.Cr.values).fillna(base['PLate'].mean()).values
        r_hub=E['p_hub'].rate(df,p0); r_wd=E['p_wd'].rate(df,p0)
        r_hubwd=E['p_hubwd'].rate(df,r_hub); r_cut=E['p_hubcut'].rate(df,r_hub); r_hwc=E['p_hwc'].rate(df,r_hubwd)
        return dict(p_cr=p0,p_hub=r_hub,p_wd=r_wd,p_hubwd=r_hubwd,p_hubcut=r_cut,p_hwc=r_hwc)
    def _del_rates(self,df,E,base):
        d0=base['Late'].reindex(df.Cr.values).fillna(base['Late'].mean()).values
        r_city=E['d_city'].rate(df,d0); r_pin=E['d_pin'].rate(df,r_city)
        out=dict(d_cr=d0,d_city=r_city,d_pin=r_pin)
        for k in ['d_dest','d_tat','d_twd','d_hub','d_wb']: out[k]=E[k].rate(df,d0)
        return out
    def _X_pick(self,df,r):
        return np.column_stack([logit(r['p_hub']),logit(r['p_wd'])-logit(r['p_cr']),logit(r['p_hubwd'])-logit(r['p_hub']),
                                logit(r['p_hubcut'])-logit(r['p_hub']),logit(r['p_hwc'])-logit(r['p_hubwd']),df.hol_pick.values,np.log(df.load_ratio.values)])
    def _X_del(self,df,r):
        c=logit(r['d_cr'])
        return np.column_stack([logit(r['d_pin']),logit(r['d_dest'])-c,logit(r['d_tat'])-c,logit(r['d_twd'])-c,
                                logit(r['d_hub'])-c,logit(r['d_wb'])-c,(df.Lane.values=='Cross-zone').astype(float),df.hol_win.values])
    def _fit_encoders(self,df,w):
        nh=(df.hol_pick==0).values&(df.hol_win==0).values
        E={}; base={}
        for tgt,specs in (('PLate',PICK_SPECS),('Late',DEL_SPECS)):
            k=df[tgt].notna().values&nh
            y=df[tgt].values[k].astype(float); ww=w[k]; sub=df[k]
            base[tgt]=pd.Series(y*ww).groupby(sub.Cr.values).sum()/pd.Series(ww).groupby(sub.Cr.values).sum()
            for name,keys in specs: E[name]=Enc(keys,self.m).fit(sub,y,ww)
        return E,base

    def prepare_history(self,D,cutoff=16):
        D=D[D.Man.notna()].copy()
        D=add_plan_features(D,self.holidays,cutoff)
        D['Lane']=np.where(D.OZ.isin(['None','(not available)'])|D.DZ.isin(['None','(not available)'])|D.OZ.isna()|D.DZ.isna(),'Zone not available',np.where(D.OZ==D.DZ,'Same zone','Cross-zone'))
        vol=D.groupby(['Cr','Orig','ExpP']).CN.transform('size'); med=D.groupby(['Cr','Orig','ExpP']).CN.size().groupby(level=[0,1]).median()
        D['hub_med']=[med.get((a,b),1.0) for a,b in zip(D.Cr,D.Orig)]
        D['load_ratio']=np.clip(vol/D.hub_med,0.2,5)
        D['TAT']=D.TAT.astype(float)
        return D

    def fit(self,D,folds=5,seed=7,verbose=print):
        """D = prepared history. Out-of-fold encodings for the regression, full encodings for scoring."""
        last=D.wk.max(); w=0.5**((last-D.wk.values)/self.hl)
        rng=np.random.default_rng(seed); fold=rng.integers(0,folds,len(D))
        oofP=np.zeros((len(D),7)); oofD=np.zeros((len(D),8))
        for f in range(folds):
            tr=fold!=f; te=~tr
            E,base=self._fit_encoders(D[tr],w[tr])
            sub=D[te]
            oofP[te]=self._X_pick(sub,self._pick_rates(sub,E,base)); oofD[te]=self._X_del(sub,self._del_rates(sub,E,base))
        kP=D.PLate.notna().values; kD=D.Late.notna().values
        self.bP=fit_logit(oofP[kP],D.PLate.values[kP].astype(float),w[kP])
        self.bD=fit_logit(oofD[kD],D.Late.values[kD].astype(float),w[kD])
        # overall (customer view: manifestation date to first attempt vs TAT) stacked on stage logits
        kM=D.MLate.notna().values
        Z=np.column_stack([logit(pred_logit(self.bP,oofP)),logit(pred_logit(self.bD,oofD))])
        self.bM=fit_logit(Z[kM],D.MLate.values[kM].astype(float),w[kM])
        self.E,self.base=self._fit_encoders(D,w)
        self._fit_lookups(D,w)
        return self

    def _fit_lookups(self,D,w):
        L={}
        L['hubs']=sorted(D.Orig.unique()); L['couriers']=[c for c in COURIERS if c in set(D.Cr)]+sorted(set(D.Cr)-set(COURIERS))
        pc=D.groupby('Pin').City.agg(mode1); L['pin_city']=pc.to_dict()
        L['pins']=sorted(pc.index, key=lambda x:int(x) if str(x).isdigit() else 0)
        L['hub_zone']=D.groupby('Orig').OZ.agg(mode1).to_dict()
        L['dest_zone']=D.groupby('Dest').DZ.agg(mode1).to_dict()
        L['dest_crpin']=D.groupby(['Cr','Pin']).Dest.agg(mode1).to_dict()
        L['dest_pin']=D.groupby('Pin').Dest.agg(mode1).to_dict()
        def mode_tat(keys,minn):
            g=D[D.TAT.notna()].groupby(keys).TAT
            a=g.agg(mode1); n=g.size(); return a[n>=minn].to_dict()
        L['tat']=[mode_tat(['Cr','Orig','Pin'],3),mode_tat(['Cr','Pin'],3),mode_tat(['Cr','Orig','City'],3),mode_tat(['Cr','City'],3),mode_tat(['Cr'],1)]
        L['n_crpin']=D.groupby(['Cr','Pin']).size().to_dict()
        L['n_crcity']=D.groupby(['Cr','City']).size().to_dict()
        L['hub_med']=D.groupby(['Cr','Orig','ExpP']).CN.size().groupby(level=[0,1]).median().to_dict()
        nr=D[(D.Prev.isna())&D.IntLate.notna()]
        last=D.wk.max(); ww=0.5**((last-nr.wk.values)/self.hl)
        crc=nr.Crt.dt.hour*60+nr.Crt.dt.minute<=14*60
        g=pd.DataFrame({'h':nr.Orig.values,'y':nr.IntLate.values*ww,'w':ww}).groupby('h')[['y','w']].sum()
        allr=(nr.IntLate.values*ww).sum()/ww.sum()
        L['int_hub']={h:(r.y+20*allr)/(r.w+20) for h,r in g.iterrows()}; L['int_all']=allr
        # recent-week stage rates for reason text
        L['last_week']=int(last); L['period']=(str(D.ExpP.min().date()),str(D.ExpP.max().date()))
        L['crrates']={c:dict(pick=float(self.base['PLate'].get(c,np.nan)),late=float(self.base['Late'].get(c,np.nan))) for c in L['couriers']}
        self.L=L

    # ------------------------------------------------------------ scoring
    def lookup_tat(self,cr,hub,pin,city):
        for t,k in zip(self.L['tat'],[(cr,hub,pin),(cr,pin),(cr,hub,city),(cr,city),cr]):
            if k in t: return float(t[k])
        return 4.0
    def expand(self,inp,couriers=None,min_cn=10,cutoff=16):
        """inp: DataFrame with Orig, Pin, Man, Proposed (+ Crt, Wt optional). Returns one row per (input, candidate courier)."""
        rows=[]
        for i,r in inp.reset_index(drop=True).iterrows():
            pin=str(r.Pin); city=self.L['pin_city'].get(pin,'Unknown')
            cands=[c for c in (couriers or self.L['couriers']) if self.L['n_crpin'].get((c,pin),0)>=min_cn]
            if r.Proposed not in cands: cands=[r.Proposed]+cands
            for c in cands:
                dest=self.L['dest_crpin'].get((c,pin),self.L['dest_pin'].get(pin,'Unknown'))
                oz=self.L['hub_zone'].get(r.Orig,'None'); dz=self.L['dest_zone'].get(dest,'None')
                lane='Zone not available' if 'None' in (str(oz),str(dz)) else ('Same zone' if oz==dz else 'Cross-zone')
                rows.append(dict(row=i,Cr=c,is_prop=(c==r.Proposed),Orig=r.Orig,Pin=pin,City=city,Man=r.Man,Crt=r.get('Crt',pd.NaT),
                                 Wt=r.get('Wt',np.nan),Dest=dest,Lane=lane,TAT=self.lookup_tat(c,r.Orig,pin,city),
                                 n_pin=self.L['n_crpin'].get((c,pin),0),n_city=self.L['n_crcity'].get((c,city),0),load_ratio=r.get('load_ratio',1.0)))
        X=pd.DataFrame(rows); X['Man']=pd.to_datetime(X.Man); X['Crt']=pd.to_datetime(X.Crt)
        X=add_plan_features(X,self.holidays,cutoff)
        X['load_ratio']=np.clip(X.load_ratio.fillna(1.0).astype(float),0.2,5)
        return X
    def score(self,X):
        rp=self._pick_rates(X,self.E,self.base); rd=self._del_rates(X,self.E,self.base)
        pp=pred_logit(self.bP,self._X_pick(X,rp)); pdl=pred_logit(self.bD,self._X_del(X,rd))
        pm=pred_logit(self.bM,np.column_stack([logit(pp),logit(pdl)]))
        X=X.copy(); X['p_pick']=pp; X['p_del']=pdl; X['p_all']=pm
        for k,v in {**rp,**rd}.items(): X['r_'+k]=np.asarray(v)
        X['int_hub']=[self.L['int_hub'].get(h,self.L['int_all']) for h in X.Orig]
        due=X.Crt.dt.normalize()+pd.to_timedelta(np.where(X.Crt.dt.hour*60+X.Crt.dt.minute<=14*60,0,1),unit='D')
        X['int_days']=(X.Man.dt.normalize()-due).dt.days.clip(lower=0)
        return X

    def save(self,path):
        """Saved as plain Python objects (lists, dicts, floats) so the file loads with any numpy / pandas version."""
        d=dict(self.__dict__)
        d['bP']=[float(x) for x in self.bP]; d['bD']=[float(x) for x in self.bD]; d['bM']=[float(x) for x in self.bM]
        d['base']={k:{str(i):float(v) for i,v in s.items()} for k,s in self.base.items()}
        d['E']={k:{'keys':e.keys,'m':e.m,'t':{kk:tuple(float(x) for x in vv) for kk,vv in e.t.items()}} for k,e in self.E.items()}
        d['L']=_plain(self.L)
        with open(path,'wb') as f: pickle.dump(d,f,protocol=4)
    @classmethod
    def load(cls,path):
        m=cls()
        with open(path,'rb') as f: d=pickle.load(f)
        for k in ('bP','bD','bM'): d[k]=np.array(d[k],dtype=float)
        d['base']={k:pd.Series(v,dtype=float) for k,v in d['base'].items()}
        E={}
        for k,v in d['E'].items():
            e=Enc(v['keys'],v['m']); e.t=v['t']; E[k]=e
        d['E']=E
        m.__dict__.update(d)
        return m

def _plain(o):
    """Recursively convert numpy / pandas scalars to plain Python."""
    if isinstance(o,dict): return {_plain(k):_plain(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return type(o)(_plain(v) for v in o)
    if isinstance(o,np.integer): return int(o)
    if isinstance(o,np.floating): return float(o)
    if isinstance(o,np.bool_): return bool(o)
    if isinstance(o,pd.Timestamp): return o.isoformat()
    return o
