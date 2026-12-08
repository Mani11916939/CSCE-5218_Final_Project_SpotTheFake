import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,random,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,precision_score,recall_score,confusion_matrix
import joblib
from models import build,degrade,features

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark=False; torch.use_deterministic_algorithms(True)
def worker(i):
    s=torch.initial_seed()%2**32; random.seed(s); np.random.seed(s)
class Images(Dataset):
    def __init__(self,df,transform,kind='clean',level=0,augment=False): self.df=df.reset_index(drop=True); self.transform=transform; self.kind=kind; self.level=level; self.augment=augment
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        with Image.open(r.path) as im: im=im.convert('RGB')
        im=degrade(im,self.kind,self.level)
        if self.augment and random.random()<.5: im=(degrade(im,'jpeg',random.choice([25,50,75])) if random.random()<.5 else degrade(im,'blur',random.choice([.5,1,2])))
        return self.transform(im),torch.tensor(r.label,dtype=torch.float32)
def loader(df,t,args,train=False,kind='clean',level=0):
    return DataLoader(Images(df,t,kind,level,train and args.augment),batch_size=args.batch,shuffle=train,num_workers=args.workers,worker_init_fn=worker,generator=torch.Generator().manual_seed(args.seed),pin_memory=torch.cuda.is_available())
def predict(model,dl,device):
    model.eval(); out=[]
    with torch.inference_mode():
        for x,y in dl: out.extend(model(x.to(device)).reshape(-1).sigmoid().cpu().tolist())
    return np.array(out)
def metrics(y,p):
    p=np.asarray(p)
    pred=(p>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),f1=f1_score(y,pred,zero_division=0),auroc=roc_auc_score(y,p),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
def run(a):
    seed_all(a.seed); df=pd.read_csv(a.manifest); tr=df[df.split=='train']; va=df[df.split=='val']; te=df[df.split=='test']; size=32 if a.dataset=='cifake' else 224
    out=Path(a.output)/a.dataset/f'{a.model}{"_aug" if a.augment else ""}'/str(a.seed); out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device,flush=True)
    if a.model=='majority':
        majority=int(tr.label.mean()>.5); infer=lambda d,k,l:np.full(len(d),majority,dtype=float)
    elif a.model=='svm':
        def extract(d,k='clean',l=0):
            rows=[]
            for path in d.path:
                with Image.open(path) as im: rows.append(features(degrade(im.convert('RGB'),k,l),size))
            return np.stack(rows)
        clf=CalibratedClassifierCV(make_pipeline(StandardScaler(),LinearSVC(random_state=a.seed,dual='auto')),cv=3); clf.fit(extract(tr),tr.label); joblib.dump(clf,out/'model.joblib'); infer=lambda d,k,l:clf.predict_proba(extract(d,k,l))[:,1]
    else:
        model,train_t,test_t=build(a.model,size); model.to(device); opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=a.lr); loss_fn=torch.nn.BCEWithLogitsLoss(); best=-1; history=[]
        train_dl=loader(tr,train_t,a,True); val_dl=loader(va,test_t,a)
        for epoch in range(a.epochs):
            model.train(); total=0
            for x,y in train_dl:
                x,y=x.to(device),y.to(device); opt.zero_grad(); loss=loss_fn(model(x).reshape(-1),y); loss.backward(); opt.step(); total+=loss.item()*len(y)
            p=predict(model,val_dl,device); score=accuracy_score(va.label,p>=.5); history.append(dict(epoch=epoch+1,loss=total/len(tr),val_accuracy=score)); print(history[-1],flush=True)
            if score>best: best=score; torch.save(model.state_dict(),out/'best.pt')
            pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)); infer=lambda d,k,l:predict(model,loader(d,test_t,a,kind=k,level=l),device)
    conditions=[('clean',0)]
    if a.robust: conditions += [('jpeg',q) for q in [75,50,25,10]]+[('blur',q) for q in [.5,1,2,3]]+[('resize',q) for q in [.75,.5,.25]]+[('screenshot',50)]
    rows=[]
    for g,d in te.groupby('generator'):
        for k,l in conditions:
            p=infer(d,k,l); row=dict(dataset=a.dataset,model=a.model,augment=a.augment,seed=a.seed,generator=g,condition=k,level=l,n=len(d),**metrics(d.label,p)); rows.append(row); print(row,flush=True)
            d.assign(probability=p,prediction=(p>=.5).astype(int)).to_csv(out/f'pred_{g}_{k}_{l}.csv',index=False); pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--dataset',choices=['cifake','genimage'],required=True); p.add_argument('--model',choices=['majority','svm','cnn','resnet','clip','resnet_random','resnet_frozen'],required=True); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=10); p.add_argument('--batch',type=int,default=32); p.add_argument('--workers',type=int,default=2); p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--output',default='outputs'); p.add_argument('--robust',action='store_true'); p.add_argument('--augment',action='store_true'); run(p.parse_args())
