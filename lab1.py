import csv
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

K = 500


def naive_pow(a, y, b):
    r = 1
    for _ in range(y):
        r = r * a % b
    return r


def count_naive(a: int, b: int, c: int) -> int:
    return sum(naive_pow(a, y, b) == c for y in range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    r, n = 1, 0
    for y in range(b):
        n += r == c
        if y != b - 1:
            r = r * a % b
    return n


def sparse_y(b):
    return {i * (b - 1) // (K - 1) for i in range(K)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    return sum(naive_pow(a, y, b) == c for y in sparse_y(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sparse_y(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    ys = sparse_y(b)
    r, n = 1, 0
    for y in range(b):
        if y in ys and r == c:
            n += 1
        if y != b - 1:
            r = r * a % b
    return n


def neighbors(a, b, c):
    for d in (-1, 1):
        yield f'a{d:+}', ((a+d)%b, b, c)
        yield f'c{d:+}', (a, b, (c+d)%b)
        if b+d >= 2:
            yield f'b{d:+}', (a%(b+d), b+d, c%(b+d))


def sensitivity(p, q, count=count_iter):
    d = max(abs(v-u)/max(abs(u),1) for u,v in zip(p,q))
    if d == 0:
        return None
    n = count(*p)
    return abs(count(*q)-n)/max(n,1)/d


def condition(p, count=count_iter):
    return max((sensitivity(p,q,count) for _,q in neighbors(*p) if q != p), default=0.0)


def measure(f, p):
    start = perf_counter()
    result = f(*p)
    t = perf_counter()-start
    if t < .02:
        repeats = min(100, max(3, int(.02/max(t,1e-9))))
        times=[]
        for _ in range(3):
            start=perf_counter()
            for _ in range(repeats):
                f(*p)
            times.append((perf_counter()-start)/repeats)
        t=median(times)
    return result,t


def save(out, name, headers, rows):
    with (out / (name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.writer(f, delimiter=';')
        w.writerow(headers)
        w.writerows(rows)


def experiments(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    full=[count_naive,count_fastpow,count_iter]
    sp=[count_sp_naive,count_sp_fastpow,count_sp_iter]
    checks=[]
    for a,b,c,expected in [(2,7,4,2),(2,7,3,0),(3,11,1,3),(0,7,0,6),(0,7,1,1)]:
        values=[f(a,b,c) for f in full]
        assert values==[expected]*3
        checks.append([a,b,c,*values])
    save(out,'checks',['a','b','c',*[f.__name__ for f in full]],checks)
    for b in range(2,13):
        for a in range(b):
            for c in range(b):
                assert len({f(a,b,c) for f in full})==1
    times=[]
    for b in (100,300,1000,3000,10000):
        measurements=[measure(f,(2,b,1)) for f in full]
        assert len({n for n,t in measurements})==1
        times.append([b,*[t for n,t in measurements]])
        print('full',times[-1],flush=True)
    save(out,'full_times',['b',*[f.__name__ for f in full]],times)
    fig,ax=plt.subplots(figsize=(8,5))
    for j,f in enumerate(full,1):
        ax.loglog([r[0] for r in times],[r[j] for r in times],'o-',label=f.__name__)
    ax.set(xlabel='b',ylabel='Время, с',title='Полный диапазон')
    ax.legend(); ax.grid(alpha=.3,which='both'); fig.tight_layout(); fig.savefig(out/'full_times.png',dpi=180); plt.close(fig)
    labels=['a-1','a+1','b-1','b+1','c-1','c+1']
    perturb=[]
    for b in (7,11,13,17):
        for a in (2,3,5):
            for c in range(b):
                p=(a,b,c)
                vals={l:count_iter(*q) for l,q in neighbors(*p)}
                perturb.append([*p,count_iter(*p),*[vals[l] for l in labels]])
    save(out,'perturbations',['a','b','c','N',*labels],perturb)
    def condition_row(p,count):
        s={l:sensitivity(p,q,count) for l,q in neighbors(*p)}
        return [*p,count(*p),condition(p,count),*[s.get(l) for l in labels]]
    selected=[(2,7,4),(2,7,3),(3,11,1),(0,7,0),(0,7,1),(1,7,1),(2,13,1),(3,17,5),(5,17,0),(5,11,1)]
    save(out,'conditions',['a','b','c','N','kappa',*labels],[condition_row(p,count_iter) for p in selected])
    zero=[]
    for p in [(2,7,3),(2,7,5),(2,7,6)]:
        for label,q in neighbors(*p):
            if count_iter(*q)>0:
                zero.append([*p,*q,count_iter(*p),count_iter(*q),label,sensitivity(p,q)])
                break
    save(out,'zero_examples',['a','b','c','a_new','b_new','c_new','N','N_new','change','S'],zero)
    # Кэшируем распределения остатков; b=51 нужен для соседей b=50.
    cache={(a,b):Counter(pow(a,y,b) for y in range(b)) for b in range(2,52) for a in range(b)}
    def cached(a,b,c):
        return cache[a,b][c]
    hist=Counter(); fractions=[]; best=(-1,None); stable=None
    for b in range(2,51):
        changed=0
        for a in range(b):
            for c in range(b):
                p=(a,b,c); hist[cached(*p)]+=1
                kap=condition(p,cached)
                if kap>best[0]: best=(kap,p)
                if kap>0: changed+=1
                elif stable is None and b>=3: stable=p
        fractions.append([b,changed,b*b,changed/(b*b)])
    save(out,'distribution',['N','frequency'],sorted(hist.items()))
    save(out,'changed_fraction',['b','changed','total','fraction'],fractions)
    summary=f'total={sum(hist.values())}\nzero={hist[0]}\nmultiple={sum(v for n,v in hist.items() if n>=2)}\nmaximum={best}\nstable={stable}\n'
    (out/'mini.txt').write_text(summary,encoding='utf-8'); print(summary,flush=True)
    fig,ax=plt.subplots(figsize=(8,5)); ax.bar(list(hist),list(hist.values())); ax.set(xlabel='N',ylabel='Число точек (лог. шкала)',title='Распределение N при b ≤ 50',yscale='log'); fig.tight_layout(); fig.savefig(out/'distribution.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot([r[0] for r in fractions],[r[3] for r in fractions]); ax.set(xlabel='b',ylabel='Доля точек',title='Доля точек с изменением N хотя бы у одного соседа',ylim=(0,1.05)); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out/'changed_fraction.png',dpi=180); plt.close(fig)
    sp_checks=[]
    for p in [(2,1000,1),(0,1000,0),(3,10000,7),(2,100000,1),(1,100000,1)]:
        vals=[f(*p) for f in sp]; assert len(set(vals))==1
        sp_checks.append([*p,*vals])
    save(out,'sparse_checks',['a','b','c',*[f.__name__ for f in sp]],sp_checks)
    save(out,'sparse_conditions',['a','b','c','N','kappa',*labels],[condition_row((2,b,1),count_sp_fastpow) for b in (10**6,10**9,10**12)])
    previous={}; sparse_times=[]
    for b in (10**3,10**5,10**7,10**9,10**12,10**15):
        row=[b]; values=[]
        for f in sp:
            estimate=None
            if f in previous and f!=count_sp_fastpow:
                old_b,old_t=previous[f]; estimate=old_t*b/old_b
            if estimate is not None and estimate>60:
                row.extend([estimate,'не выполнять (оценка)'])
            else:
                value,t=measure(f,(2,b,1)); values.append(value); previous[f]=(b,t)
                row.extend([t,'замер'])
        assert len(set(values))<=1
        sparse_times.append(row); print('sparse',row,flush=True)
        save(out,'sparse_times',['b',*[v for f in sp for v in (f.__name__,f.__name__+'_status')]],sparse_times)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('lab1_results'))
    experiments(parser.parse_args().output)
