# Paired re-analysis behind Table 4. Input: results/e9_core.csv from github.com/jhochenbaum/rlm-jev (fetched 2026-11-29).
# Run: python paired_reanalysis.py  (expects e9_core.csv in the working directory)
import csv,random
rows=list(csv.DictReader(open('e9_core.csv')))
S={(r['arm'],r['L'],r['id']):float(r['score']) for r in rows}
def paired(a,b,L,B=20000,seed=0):
    ids=sorted({i for (x,l,i) in S if x==a and l==L} & {i for (x,l,i) in S if x==b and l==L})
    d=[S[(a,L,i)]-S[(b,L,i)] for i in ids]; n=len(d); m=sum(d)/n
    rng=random.Random(seed); bs=sorted(sum(rng.choice(d) for _ in range(n))/n for _ in range(B))
    lo,hi=bs[int(.025*B)],bs[int(.975*B)-1]
    # exact-ish sign-flip permutation p-value
    obs=abs(m); cnt=0
    for _ in range(B):
        if abs(sum(x if rng.random()<.5 else -x for x in d)/n)>=obs-1e-12: cnt+=1
    return n,round(m,3),round(lo,3),round(hi,3),round(cnt/B,3)
for a,b,L in [('jev','llm','32768'),('jev','llm','131072'),('jev','llm','1048576'),('jev','direct','32768'),('jev','direct','131072'),('jev','direct_trunc','1048576')]:
    print(a,'vs',b,L,'n,mean,lo,hi,p =',paired(a,b,L))
