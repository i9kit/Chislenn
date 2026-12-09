from dataclasses import dataclass
from pathlib import Path
import math
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'results'
C, R = 0.37, 0.4
RHO = (math.sqrt(5)-1)/2
METHODS = ('grid', 'dichotomy', 'golden', 'fibonacci')
NAMES = dict(grid='Сетка', dichotomy='Дихотомия', golden='Золотое сечение', fibonacci='Фибоначчи', brent='Брент')

class Oracle:
    def __init__(self, f, a, b, budget=None):
        self.f, self.cache, self.budget = f, {}, budget
        self(a); self(b)
    def __call__(self, x):
        if x not in self.cache:
            if self.budget is not None and len(self.cache) >= self.budget:
                raise RuntimeError('Бюджет исчерпан')
            self.cache[x] = float(self.f(x))
        return self.cache[x]
    def can(self, *xs):
        return self.budget is None or len(self.cache)+len(set(xs)-self.cache.keys()) <= self.budget-1
    @property
    def n(self): return len(self.cache)

@dataclass
class Result:
    x: float
    fx: float
    a: float
    b: float
    iterations: int
    nf: int
    reason: str
    history: list
    nodes: int = 0


def mid(a,b): return a+(b-a)/2

def finish(o,a,b,h,reason,nodes=0):
    x=mid(a,b)
    return Result(x,o(x),a,b,len(h),o.n,reason,h,nodes)

def stop(a,b,eps): return eps is not None and b-a <= 2*eps

def record(h,a,b,c,d,fc,fd,aa,bb,kind):
    h.append(dict(k=len(h)+1,a=a,b=b,c=c,d=d,fc=fc,fd=fd,new_a=aa,new_b=bb,kind=kind,comparison='<=' if fc<=fd else '>'))
    return aa,bb

def reduce(o,a,b,c,d,h,kind):
    fc,fd=o(c),o(d)
    aa,bb=(a,d) if fc<=fd else (c,b)
    return record(h,a,b,c,d,fc,fd,aa,bb,kind)


def grid(f,a,b,eps=None,budget=None):
    n=max(2,math.ceil((b-a)/eps)+1) if budget is None else budget-1
    if n>=100000 and budget is None:
        return Result(math.nan,math.nan,math.nan,math.nan,0,0,'превышен лимит',[],n)
    xs=np.linspace(a,b,n).tolist(); xs[0],xs[-1]=a,b
    if budget is None and (max((xs[min(n-1,i+1)]-xs[max(0,i-1)] for i in range(n)))>2*eps):
        n+=1
        if n>=100000: return Result(math.nan,math.nan,math.nan,math.nan,0,0,'превышен лимит',[],n)
        xs=np.linspace(a,b,n).tolist(); xs[0],xs[-1]=a,b
    o=Oracle(f,a,b,budget)
    if len(set(xs))!=n:
        return finish(o,a,b,[],'округление',n)
    fs=[o(x) for x in xs]
    i=min(range(n),key=lambda j:fs[j])
    aa,bb=xs[max(0,i-1)],xs[min(n-1,i+1)]
    h=[dict(k=1,a=a,b=b,new_a=aa,new_b=bb,kind='grid',best_index=i,points=xs,values=fs)]
    reason='точность' if stop(aa,bb,eps) else ('бюджет' if budget is not None else 'округление')
    return finish(o,aa,bb,h,reason,n)


def dichotomy(f,a,b,eps=None,budget=None,delta=None):
    if delta is None: delta=eps/4 if eps is not None else (b-a)*1e-12
    o=Oracle(f,a,b,budget); h=[]
    while not stop(a,b,eps):
        m=mid(a,b); c,d=m-delta,m+delta
        if not a<c<d<b: return finish(o,a,b,h,'округление/предел δ')
        if not o.can(c,d): return finish(o,a,b,h,'бюджет')
        a,b=reduce(o,a,b,c,d,h,'dichotomy')
    return finish(o,a,b,h,'точность')


def golden(f,a,b,eps=None,budget=None):
    o=Oracle(f,a,b,budget); h=[]
    c,d=b-RHO*(b-a),a+RHO*(b-a)
    while not stop(a,b,eps):
        if not a<c<d<b: return finish(o,a,b,h,'округление')
        if not o.can(c,d): return finish(o,a,b,h,'бюджет')
        left=o(c)<=o(d)
        a,b=reduce(o,a,b,c,d,h,'golden')
        if left: d,c=c,b-RHO*(b-a)
        else: c,d=d,a+RHO*(b-a)
    return finish(o,a,b,h,'точность')


def fibonacci(f,a,b,eps=None,budget=None):
    o=Oracle(f,a,b,budget); h=[]; F=[0,1,1]
    if budget is None:
        while len(F)<5 or F[-1]<(b-a)/eps: F.append(F[-1]+F[-2])
        n=len(F)-1
    else:
        n=budget-2
        while len(F)<=n: F.append(F[-1]+F[-2])
    if stop(a,b,eps): return finish(o,a,b,h,'точность')
    m=n
    c=a+(b-a)*F[m-2]/F[m]; d=a+(b-a)*F[m-1]/F[m]
    while m>3 and not stop(a,b,eps):
        if not a<c<d<b: return finish(o,a,b,h,'округление')
        if not o.can(c,d): return finish(o,a,b,h,'бюджет')
        left=o(c)<=o(d)
        a,b=reduce(o,a,b,c,d,h,'fibonacci'); m-=1
        if left: d,c=c,a+(b-a)*F[m-2]/F[m]
        else: c,d=d,a+(b-a)*F[m-1]/F[m]
        if m==3: p=d if left else c
    if stop(a,b,eps): return finish(o,a,b,h,'точность')
    if n==3: p=mid(a,b)
    q=p+0.01*(b-a)
    if not a<p<q<b: return finish(o,a,b,h,'округление')
    if not o.can(p,q): return finish(o,a,b,h,'бюджет')
    a,b=reduce(o,a,b,p,q,h,'fibonacci_final')
    return finish(o,a,b,h,'точность' if stop(a,b,eps) else ('бюджет' if budget is not None else 'план исчерпан'))


def parabola_vertex(x,fx,w,fw,v,fv):
    if len({x,w,v})<3: return None
    s1=(fw-fx)/(w-x); s2=(fv-fx)/(v-x)
    q=(s2-s1)/(v-w); s=s1-q*(w-x)
    if not math.isfinite(q) or q<=0: return None
    u=x-s/(2*q)
    return u if math.isfinite(u) else None


def brent(f,a,b,eps,budget=None):
    o=Oracle(f,a,b,budget); h=[]
    if stop(a,b,eps): return finish(o,a,b,h,'точность')
    x=a+(1-RHO)*(b-a)
    if not o.can(x): return finish(o,a,b,h,'бюджет')
    fx=o(x); w=v=x; fw=fv=fx; prev=b-a
    while not stop(a,b,eps):
        tol=max(eps/8,4*math.ulp(x)); u=parabola_vertex(x,fx,w,fw,v,fv)
        kind='parabolic'
        if u is None or not a+tol<u<b-tol or not tol<=abs(u-x)<=prev/2 or u in (w,v) or min(min(x,u)-a,b-max(x,u))<0.01*(b-a):
            kind='golden'
            side=b-x if x<mid(a,b) else a-x
            u=x+(1-RHO)*side
        if abs(u-x)<tol: u=x+math.copysign(tol,u-x if u!=x else mid(a,b)-x)
        if not a<u<b or u==x: return finish(o,a,b,h,'округление')
        if not o.can(u): return finish(o,a,b,h,'бюджет')
        fu=o(u); c,d=sorted((x,u)); fc,fd=(fx,fu) if x<u else (fu,fx)
        aa,bb=(a,d) if fc<=fd else (c,b)
        record(h,a,b,c,d,fc,fd,aa,bb,kind)
        better=fu<fx or (fu==fx and u<x)
        prev=abs(u-x)
        if better:
            v,fv=w,fw; w,fw=x,fx; x,fx=u,fu
        elif fu<=fw or w==x:
            v,fv=w,fw; w,fw=u,fu
        elif fu<=fv or v==x or v==w: v,fv=u,fu
        a,b=aa,bb
    return finish(o,a,b,h,'точность')

FUNCS={
 'f1': (lambda x:x,(-2,-2),-2), 'f2':(lambda x:-x,(2,2),-2),
 'f3':(lambda x:(x-C)**2,(C,C),0), 'f4':(lambda x:abs(x-C),(C,C),0),
 'f5':(lambda x:(x-C)**4,(C,C),0), 'f6':(lambda x:max(abs(x-C)-R,0)**2,(C-R,C+R),0),
 'f0':(lambda x:1.,(-2,2),1), 'boundary':(lambda x:(x-2)**2,(2,2),0),
 'g':(lambda x:min((x-1.2)**2,(x+0.8)**2+0.15),(1.2,1.2),0)}
SOLVERS=dict(grid=grid,dichotomy=dichotomy,golden=golden,fibonacci=fibonacci,brent=brent)

def errors(x,interval): return max(interval[0]-x,x-interval[1],0.) if math.isfinite(x) else math.nan

def row(name,method,result,eps=None,budget=None,interval=None,fstar=None):
    _,I,F=FUNCS[name]; I=I if interval is None else interval; F=F if fstar is None else fstar
    return dict(function=name,method=method,eps=eps,budget=budget,Nf=result.nf,L=result.b-result.a,x=result.x,fx=result.fx,Ex=errors(result.x,I),Ef=result.fx-F,a=result.a,b=result.b,iterations=result.iterations,reason=result.reason,theory_nodes=result.nodes or None)

def save_table(name,rows):
    df=pd.DataFrame(rows); df.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig'); return df

def savefig(name):
    plt.tight_layout(); plt.savefig(OUT/f'{name}.png',dpi=150); plt.close()

def main():
    OUT.mkdir(exist_ok=True); allhist={}
    def run(name,method,a=-2,b=2,eps=None,budget=None,tag='',f=None):
        result=SOLVERS[method](FUNCS[name][0] if f is None else f,a,b,eps,budget)
        key=f'{tag}/{name}/{method}/{eps}/{budget}/{a}/{b}'; allhist[key]=result.history
        if budget is not None: assert result.nf<=budget
        if result.reason=='точность': assert result.b-result.a<=2*eps
        return result
    plt.figure(figsize=(8,5))
    traces={}
    for m in METHODS[1:]:
        s=run('f3',m,eps=1e-6,tag='lengths'); L=[4]+[h['new_b']-h['new_a'] for h in s.history]; traces[m]=np.array(L)
        plt.semilogy(range(len(L)),L,'o-',ms=3,label=NAMES[m])
    plt.xlabel('k'); plt.ylabel('Lₖ'); plt.legend(); plt.grid(alpha=.3); savefig('01_lengths')
    plt.figure(figsize=(8,5))
    for m,L in traces.items(): plt.plot(range(len(L)-1),L[1:]/L[:-1],'o-',ms=3,label=NAMES[m])
    plt.axhline(RHO,ls='--',color='gray'); plt.xlabel('k'); plt.ylabel('Lₖ₊₁ / Lₖ'); plt.legend(); plt.grid(alpha=.3); savefig('02_ratios')
    rows=[]
    for name in ('f1','f2','f3','f4','f5','f6'):
        for eps in (1e-2,1e-4,1e-6):
            for m in METHODS: rows.append(row(name,m,run(name,m,eps=eps,tag='accuracy'),eps))
    acc=save_table('accuracy',rows)
    extra=save_table('special',[row(name,m,run(name,m,eps=1e-4,tag='special'),1e-4) for name in ('f0','boundary') for m in METHODS])
    rows=[]
    for name in ('f3','f6'):
        for N in (10,20,40):
            for m in METHODS: rows.append(row(name,m,run(name,m,budget=N,tag='budget'),budget=N))
    bud=save_table('budget',rows)
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True)
    for name,ax in zip(('f1','f2','f3','f4','f5','f6'),axes.flat):
        for m in METHODS:
            t=acc[(acc.function==name)&(acc.method==m)&(acc.Nf>0)]
            ax.loglog(t.eps,t.Nf,'o-',label=NAMES[m]); ax.set_title(name); ax.grid(alpha=.3); ax.invert_xaxis() if not ax.xaxis_inverted() else None
    fig.supxlabel('εx'); fig.supylabel('Nf'); axes[0,0].legend(fontsize=7); savefig('03_accuracy_cost')
    for metric in ('L','Ex','Ef'):
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for name,ax in zip(('f3','f6'),axes):
            for m in METHODS:
                t=bud[(bud.function==name)&(bud.method==m)]
                ax.plot(t.Nf,t[metric],'o-',label=NAMES[m])
            ax.set_yscale('symlog',linthresh=1e-15); ax.set_title(name); ax.set_xlabel('Nf'); ax.grid(alpha=.3)
        axes[0].set_ylabel(metric); axes[0].legend(fontsize=8); savefig('04_budget_'+metric)
    rows=[]; excluded=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for a,ax in zip((-2,.5),axes):
        xx=np.linspace(a,2,1000); ax.plot(xx,[FUNCS['g'][0](x) for x in xx]); ax.axvline(1.2,ls='--',color='gray'); ax.set_title(f'[{a}, 2]'); ax.grid(alpha=.3)
        for m in METHODS:
            s=run('g',m,a=a,eps=1e-4,tag='nonunimodal'); rr=row('g',m,s,1e-4); rr['domain_a']=a; rows.append(rr)
            if m!='grid':
                first=next((h for h in s.history if not h['new_a']<=1.2<=h['new_b']),None)
                excluded.append(dict(domain_a=a,method=m,**(first or dict(k=None))))
    savefig('05_nonunimodal'); save_table('nonunimodal',rows); save_table('excluded_steps',excluded)
    rows=[]; changes=[]
    for name in ('f3','f5'):
        f=FUNCS[name][0]; base=golden(f,-2,2,1e-6)
        for A in (1e-12,1.,1e12):
            for B in (0.,1e16):
                s=run(name,'golden',eps=1e-6,tag=f'scale_{A}_{B}',f=lambda x,A=A,B=B:A*f(x)+B)
                rr=row(name,'golden',s,1e-6,fstar=B); rr.update(A=A,B=B,Ef_original=f(s.x),same_history=[h['comparison'] for h in s.history]==[h['comparison'] for h in base.history]); rows.append(rr)
                for h in s.history:
                    fc,fd=f(h['c']),f(h['d']); exact='<' if fc<fd else '>' if fc>fd else '='; machine='<' if h['fc']<h['fd'] else '>' if h['fc']>h['fd'] else '='
                    if exact!=machine:
                        changes.append(dict(function=name,A=A,B=B,k=h['k'],c=h['c'],d=h['d'],original_c=fc,original_d=fd,scaled_c=h['fc'],scaled_d=h['fd'],original_comparison=exact,machine_comparison=machine,decision_changed=(fc<=fd)!=(h['fc']<=h['fd'])))
    save_table('scaling',rows); save_table('rounding_changes',changes)
    from decimal import Decimal, localcontext
    precise=[]
    with localcontext() as ctx:
        ctx.prec=80
        for name in ('f3','f5'):
            for A in (1e-12,1.,1e12):
                h=next((h for h in changes if h['function']==name and h['A']==A and h['B']==1e16 and h['decision_changed']),None)
                if h is None: continue
                power=2 if name=='f3' else 4
                def exact(t): return Decimal(str(A))*(Decimal.from_float(t)-Decimal('0.37'))**power+Decimal('1e16')
                fc,fd=exact(h['c']),exact(h['d']); precise.append(dict(function=name,A=A,B=1e16,k=h['k'],fc_80=str(fc),fd_80=str(fd),difference_80=str(fc-fd),float_c=h['scaled_c'],float_d=h['scaled_d']))
    save_table('high_precision',precise)
    rows=[]
    for name in ('f3','f4','f5'):
        for eps in (1e-4,1e-6):
            for m in ('golden','brent'):
                s=run(name,m,eps=eps,tag='brent'); rr=row(name,m,s,eps); rr['parabolic_steps']=sum(h['kind']=='parabolic' for h in s.history); rows.append(rr)
    save_table('brent',rows)
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for i,a in enumerate((-2,.5)):
        for j,m in enumerate(METHODS[1:]):
            ax=axes[i,j]; hist=allhist[f'nonunimodal/g/{m}/0.0001/None/{a}/2']; ax.axvline(1.2,color='gray',ls='--')
            ax.hlines(0,a,2); ax.hlines([h['k'] for h in hist],[h['new_a'] for h in hist],[h['new_b'] for h in hist]); ax.invert_yaxis(); ax.set_title(f'{NAMES[m]}, a={a}'); ax.set_xlabel('x'); ax.set_ylabel('k')
    savefig('06_interval_history')
    with (OUT/'history.json').open('w',encoding='utf-8') as fp: json.dump(allhist,fp,ensure_ascii=False,separators=(',',':'))
    print('Готово:',OUT)

if __name__=='__main__': main()
