"""Deterministic manifests and decoded-pixel leakage checks."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from PIL import Image

EXT={'.jpg','.jpeg','.png','.webp','.bmp'}
GENERATORS=['sd14','midjourney','biggan','adm']
def scan(root,label,generator,split):
    paths=sorted(p for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in EXT)
    if not paths: raise ValueError(f'No images in {root}')
    return pd.DataFrame(dict(path=list(map(str,paths)),label=label,generator=generator,split=split))
def sample(df,n,rng):
    if len(df)<n: raise ValueError(f'Need {n} images, found {len(df)}')
    return df.iloc[rng.choice(len(df),n,replace=False)].copy()
def hash_image(path):
    with Image.open(path) as im:
        im=im.convert('RGB'); return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def audit(df):
    df=df.copy(); df['hash']=df.path.map(hash_image)
    # Remove duplicate images across training, validation and test, prioritizing training.
    # Shared real images across test generators are retained for paired comparisons.
    seen=set(); parts=[]
    for split in ['train','val','test']:
        d=df[df.split==split]; d=d[~d.hash.isin(seen)]
        if split=='test': d=d.drop_duplicates(['generator','hash'],keep=False)
        else: d=d.drop_duplicates('hash',keep=False)
        seen.update(d.hash); parts.append(d)
    out=pd.concat(parts,ignore_index=True)
    # Restore class balance after duplicate removal.
    groups=[]
    for _,g in out.groupby(['split','generator']):
        n=min(sum(g.label==0),sum(g.label==1))
        if not n: raise ValueError('Empty class after leakage audit')
        groups.extend([g[g.label==y].sample(n=n,random_state=42) for y in [0,1]])
    return pd.concat(groups,ignore_index=True)
def prepare_cifake(root,limit=None):
    root=Path(root); rng=np.random.default_rng(42); parts=[]
    for y,name in enumerate(['REAL','FAKE']):
        tr=scan(root/'train'/name,y,'cifake','train'); te=scan(root/'test'/name,y,'cifake','test')
        if limit: tr=sample(tr,min(limit,len(tr)),rng); te=sample(te,min(limit,len(te)),rng)
        tr=tr.iloc[rng.permutation(len(tr))]; n=max(1,round(len(tr)*.1)); va=tr.iloc[:n].copy(); va['split']='val'
        parts.extend([tr.iloc[n:],va,te])
    return audit(pd.concat(parts,ignore_index=True))
def prepare_genimage(roots,n=5000):
    rng=np.random.default_rng(42); parts=[]
    for g in GENERATORS:
        root=Path(roots[g])
        for y,folder in enumerate(['nature','ai']):
            if g=='sd14':
                tr=sample(scan(root/'train'/folder,y,g,'train'),int(n*.8),rng)
                nv=max(1,int(n*.1)); va=sample(tr,nv,rng); va['split']='val'; parts.extend([tr.drop(va.index),va])
                nt=n-int(n*.8)
            else: nt=n
            parts.append(sample(scan(root/'val'/folder,y,g,'test'),nt,rng))
    return audit(pd.concat(parts,ignore_index=True))
