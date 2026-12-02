#!/usr/bin/env python3
"""MCTS best_action policy imitation training with episode-safe train/validation/test splits."""
from __future__ import annotations
import argparse, glob, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED=42
CONTINUOUS=["state_progress_mean","state_matched_mean","state_bg_mean","state_bl_mean","state_score_mean"]
REQUIRED=CONTINUOUS+["resource_tier","goal_id","best_action","biscuit_id","state_samples","terminal_reason"]
ACTIONS={0:"GENERAL_REROLL",1:"LIGHT_REROLL_SLOT_0",2:"LIGHT_REROLL_SLOT_1",3:"LIGHT_REROLL_SLOT_2",4:"LIGHT_REROLL_SLOT_3",5:"STOP"}
HIDDEN=[256,128,64]

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def load_data(directory, chunksize):
    files=sorted(glob.glob(str(directory/"biscuit_tier_*_goal_*_merged.csv")))
    if len(files)!=50: raise RuntimeError(f"Expected 50 merged CSVs (5 tiers x 10 goals), found {len(files)}")
    frames=[]; raw=0
    for name in files:
        missing=set(REQUIRED)-set(pd.read_csv(name,nrows=0).columns)
        if missing: raise ValueError(f"{name}: missing columns {sorted(missing)}")
        for chunk in pd.read_csv(name,usecols=REQUIRED,chunksize=chunksize):
            raw+=len(chunk); frames.append(chunk)
    if not frames: raise RuntimeError("No CSV rows loaded")
    df=pd.concat(frames,ignore_index=True)
    for c in REQUIRED: df[c]=pd.to_numeric(df[c],errors="coerce")
    before=len(df)
    df=df.dropna(subset=REQUIRED)
    df=df[(df.state_samples>0)&(df.terminal_reason==0)&df.best_action.between(0,5)&df.resource_tier.between(0,4)&df.goal_id.between(0,9)].copy()
    df=df[np.isfinite(df[CONTINUOUS].to_numpy(dtype=np.float64)).all(axis=1)].copy()
    for c in ["best_action","resource_tier","goal_id","biscuit_id"]: df[c]=df[c].astype(np.int64)
    if df.empty or df.best_action.nunique()<2: raise RuntimeError("Insufficient valid decision rows/classes")
    # Keep repeated observations. All rows belonging to one biscuit episode stay in one split.
    df["episode_group"]=df.resource_tier.astype(str)+":"+df.goal_id.astype(str)+":"+df.biscuit_id.astype(str)
    print(f"Files={len(files)} raw_rows={raw:,} usable_rows={len(df):,} filtered={before-len(df):,}")
    return df

def split_data(df,seed):
    groups=df.episode_group.to_numpy(); ids=np.arange(len(df))
    a=GroupShuffleSplit(n_splits=1,test_size=.15,random_state=seed)
    trainval,test=next(a.split(ids,groups=groups))
    b=GroupShuffleSplit(n_splits=1,test_size=.1764705882,random_state=seed+1)
    tr,va=next(b.split(trainval,groups=groups[trainval]))
    train,val=trainval[tr],trainval[va]
    gs=[set(groups[x]) for x in (train,val,test)]
    if gs[0]&gs[1] or gs[0]&gs[2] or gs[1]&gs[2]: raise RuntimeError("Episode leakage across splits")
    if set(df.best_action.unique())!=set(df.iloc[train].best_action.unique()):
        raise RuntimeError("A class is absent from training split; change seed or increase data")
    return train,val,test

def features(df,scaler,fit):
    z=df[CONTINUOUS].to_numpy(dtype=np.float64)
    z=scaler.fit_transform(z) if fit else scaler.transform(z)
    return np.concatenate([z.astype(np.float32),np.eye(5,dtype=np.float32)[df.resource_tier],np.eye(10,dtype=np.float32)[df.goal_id]],axis=1)

class PolicyMLP(nn.Module):
    def __init__(self,nin,nout):
        super().__init__(); layers=[]; prev=nin
        for width in HIDDEN:
            layers += [nn.Linear(prev,width),nn.LayerNorm(width),nn.ReLU(),nn.Dropout(.2)]; prev=width
        layers.append(nn.Linear(prev,nout)); self.net=nn.Sequential(*layers)
    def forward(self,x): return self.net(x)

def loader(x,y,batch,shuffle):
    ds=TensorDataset(torch.from_numpy(x.astype(np.float32)),torch.from_numpy(y.astype(np.int64)))
    return DataLoader(ds,batch_size=batch,shuffle=shuffle)

@torch.no_grad()
def predict(model,data,device):
    model.eval(); ys=[]; ps=[]
    for x,y in data:
        ps.append(model(x.to(device)).argmax(1).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys),np.concatenate(ps)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv-dir",type=Path,default=Path("merged"))
    p.add_argument("--output-dir",type=Path,default=Path("training_output"))
    p.add_argument("--epochs",type=int,default=50); p.add_argument("--batch-size",type=int,default=512)
    p.add_argument("--learning-rate",type=float,default=1e-3); p.add_argument("--chunksize",type=int,default=100000)
    p.add_argument("--seed",type=int,default=SEED); a=p.parse_args()
    if a.epochs<1 or a.batch_size<2 or a.chunksize<1: p.error("epochs/chunksize > 0 and batch-size >= 2 required")
    seed_all(a.seed); a.output_dir.mkdir(parents=True,exist_ok=True)
    df=load_data(a.csv_dir,a.chunksize); it,iv,ie=split_data(df,a.seed)
    tr,va,te=(df.iloc[i].copy() for i in (it,iv,ie))
    scaler=StandardScaler(); xt=features(tr,scaler,True); xv=features(va,scaler,False); xe=features(te,scaler,False)
    classes=sorted(df.best_action.unique().tolist()); enc={v:i for i,v in enumerate(classes)}
    yt=tr.best_action.map(enc).to_numpy(); yv=va.best_action.map(enc).to_numpy(); ye=te.best_action.map(enc).to_numpy()
    print(f"Split rows: train={len(tr):,} val={len(va):,} test={len(te):,}")
    for name,part in [("train",tr),("validation",va),("test",te)]:
        print(f"{name} actions: {part.best_action.value_counts().sort_index().to_dict()}")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"Device: {device}")
    dl=loader(xt,yt,a.batch_size,True); vl=loader(xv,yv,a.batch_size,False); el=loader(xe,ye,a.batch_size,False)
    model=PolicyMLP(xt.shape[1],len(classes)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs); loss_fn=nn.CrossEntropyLoss()
    best=-1.; best_state=None; history=[]
    for epoch in range(1,a.epochs+1):
        model.train(); total=0.; seen=0
        for x,y in dl:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y); loss.backward(); opt.step()
            total+=loss.item()*len(y); seen+=len(y)
        ytrue,ypred=predict(model,vl,device)
        vf1=f1_score(ytrue,ypred,average="macro",labels=np.arange(len(classes)),zero_division=0)
        vacc=accuracy_score(ytrue,ypred); sched.step()
        history.append({"epoch":epoch,"train_loss":total/max(seen,1),"val_accuracy":float(vacc),"val_macro_f1":float(vf1)})
        if vf1>best:
            best=float(vf1); best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch==1 or epoch%5==0: print(f"Epoch {epoch}/{a.epochs} loss={total/max(seen,1):.5f} val_acc={vacc:.4f} val_macro_f1={vf1:.4f}")
    if best_state is None: raise RuntimeError("No checkpoint selected")
    model.load_state_dict(best_state)
    # Test data is evaluated once, after validation-based checkpoint selection.
    ytrue,ypred=predict(model,el,device)
    names=[ACTIONS[x] for x in classes]
    report=classification_report(ytrue,ypred,labels=np.arange(len(classes)),target_names=names,output_dict=True,zero_division=0)
    cm=confusion_matrix(ytrue,ypred,labels=np.arange(len(classes)))
    metrics={"test_accuracy":float(accuracy_score(ytrue,ypred)),"test_balanced_accuracy":float(balanced_accuracy_score(ytrue,ypred)),
      "test_macro_f1":float(f1_score(ytrue,ypred,average="macro",labels=np.arange(len(classes)),zero_division=0)),
      "classification_report":report,"confusion_matrix":cm.tolist(),
      "split_rows":{"train":len(tr),"validation":len(va),"test":len(te)},
      "action_counts":{str(k):int(v) for k,v in df.best_action.value_counts().sort_index().items()},
      "actions":{str(k):ACTIONS[k] for k in classes},"seed":a.seed}
    torch.save({"model_state":best_state,"input_dim":int(xt.shape[1]),"hidden":HIDDEN,"dropout":.2,
      "classes":classes,"action_names":ACTIONS,"continuous_features":CONTINUOUS,
      "scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),
      "categorical_encoding":{"resource_tier":list(range(5)),"goal_id":list(range(10))},
      "metrics":metrics,"seed":a.seed},a.output_dir/"mcts_policy_mlp.pt")
    pd.DataFrame(history).to_csv(a.output_dir/"training_history.csv",index=False)
    pd.DataFrame(cm,index=names,columns=names).to_csv(a.output_dir/"confusion_matrix.csv")
    (a.output_dir/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"TEST accuracy={metrics['test_accuracy']:.4f} balanced_accuracy={metrics['test_balanced_accuracy']:.4f} macro_f1={metrics['test_macro_f1']:.4f}")
    print(f"Saved outputs to {a.output_dir}")

if __name__=="__main__": main()
