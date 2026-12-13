"""用归档预测比较原始 m 和融合方案的计数误差与目标命中情况。"""
import json, math, statistics, sys, zipfile
from pathlib import Path
from functools import lru_cache

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from citrus.metrics import match

def get(k,part):
    name=f'cloud_6000d_b16_v{k[0]}'
    with zipfile.ZipFile(root/'runs/downloads'/name/(name+'_results.zip')) as z:
        return json.loads(z.read(k[1:]+'/test/'+part+'.json'))

@lru_cache(maxsize=1)
def analysis():
    keys=('1m','4m_fused')
    metrics=[get(k,'metrics') for k in keys]
    ref,other=[get(k,'predictions') for k in keys]
    byname={Path(r['image']).name:r for r in other}
    if len(byname)!=len(ref) or len(ref)!=119:raise ValueError('Image correspondence')
    errors=[[],[]]
    bins=[[0]*4 for _ in range(3)] # 两组均命中、仅基线命中、仅融合命中、均漏检
    class_hits=[[0]*4 for _ in range(2)]
    shifts=[0,0,0]
    for a in ref:
        b=byname[Path(a['image']).name]
        if any(a[f]!=b[f] for f in ('targets','width','height')):raise ValueError('Different targets')
        gt=a['targets']
        selected=[[p for p in r['predictions'] if p[1]>=m['confidence']] for r,m in zip((a,b),metrics)]
        hits=[{t for _,t in match(pred,gt)} for pred in selected]
        for i,(cls,x1,y1,x2,y2) in enumerate(gt):
            size=math.sqrt((x2-x1)*(y2-y1))*1280/max(a['height'],a['width'])
            idx=int(i not in hits[1])+2*int(i not in hits[0])
            bins[int(size>=16)+int(size>=32)][idx]+=1
            class_hits[int(cls)][idx]+=1
        for k,preds in enumerate(selected):
            errors[k].append([sum(x[0]==c for x in preds)-sum(x[0]==c for x in gt) for c in (0,1)]+[len(preds)-len(gt)])
        ua,ub=[abs(v[-1][-1]) for v in errors]
        shifts[0 if ub<ua else 1 if ub==ua else 2]+=1
    for i,m in enumerate(metrics):
        for c,row in enumerate(m['rows']):
            group=class_hits[c] if c<2 else list(map(sum,zip(*bins)))
            if sum(group)!=row['targets'] or group[0]+group[i+1]!=row['tp'] or sum(r[c] for r in errors[i])!=row['fp']-row['fn']:
                raise ValueError('Paired analysis does not agree with official metrics')
    count=[]
    for name,rows in zip(('原始 m','原始 m＋融合'),errors):
        for label,values in zip(('树上果','地面果','全图'),zip(*rows)):
            ae=list(map(abs,values))
            count.append([name,label,f'{statistics.mean(values):+.2f}',f'{statistics.mean(ae):.2f}',str(statistics.median(ae)),str(max(ae))])
    overlap=[[label,*[f'{x:,}' for x in (sum(g),*g)]] for label,g in zip(('小于 16','16 至不足 32','32 及以上','全部'),bins+[list(map(sum,zip(*bins)))])]
    return dict(count=count,overlap=overlap,shifts=shifts,classes=class_hits)

if __name__=='__main__':
    print(json.dumps(analysis(),ensure_ascii=False))
