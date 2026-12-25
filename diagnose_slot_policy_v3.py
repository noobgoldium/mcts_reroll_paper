#!/usr/bin/env python3
"""Read-only MCTS search diagnostics: visits, Q margins, and conditional slot-position effects."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
import pyarrow.parquet as pq
PARQUET_SCHEMA_VERSION=b"3"
A=["GENERAL_REROLL","LIGHT_SLOT_0","LIGHT_SLOT_1","LIGHT_SLOT_2","LIGHT_SLOT_3","STOP"]
Q=["q_general","q_light_0","q_light_1","q_light_2","q_light_3","q_stop"]
V=["visits_general","visits_light_0","visits_light_1","visits_light_2","visits_light_3","visits_stop"]
S=[f"slot{i}_{k}" for i in range(4) for k in ("opt_idx","value","tier","matched")]
B=["best_action","legal_mask","state_samples","terminal_reason","matched_count","goal_id","resource_tier","decision_step","fixed_slot_mask"]
O=["progress","budget_g","budget_l","state_progress_mean","state_matched_mean","state_bg_mean","state_bl_mean"]
def sample(path,limit,seed):
 pf=pq.ParquetFile(path); metadata=pf.schema_arrow.metadata or {};
 if metadata.get(b"mcts_csv_schema_version") != PARQUET_SCHEMA_VERSION or metadata.get(b"parquet_schema_version") != PARQUET_SCHEMA_VERSION: raise RuntimeError(f"{path} is not merged_v3/parquet_v3")
 names=set(pf.schema_arrow.names); miss=[x for x in B+Q+V+S if x not in names]
 if miss: raise ValueError(f"{path.name}: missing {miss}")
 cols=B+Q+V+S+[x for x in O if x in names]; rng=np.random.default_rng(seed); r=None; seen=0
 for batch in pf.iter_batches(batch_size=100000,columns=cols):
  d=batch.to_pandas(); ok=(pd.to_numeric(d.state_samples,errors="coerce")>0)&(pd.to_numeric(d.terminal_reason,errors="coerce")==0)&pd.to_numeric(d.best_action,errors="coerce").between(0,5); d=d.loc[ok].reset_index(drop=True); n=len(d)
  if not n: continue
  if r is None:
   take=min(limit,n); r=d.iloc[:take].copy().reset_index(drop=True); seen=n
   for i in range(take,n):
    j=int(rng.integers(0,i+1))
    if j<limit: r.iloc[j]=d.iloc[i].to_numpy()
  else:
   ix=np.arange(n,dtype=np.int64); dst=rng.integers(0,seen+ix+1); keep=dst<limit; ix,dst=ix[keep],dst[keep]
   if len(dst):
    order=np.argsort(ix); ix,dst=ix[order],dst[order]; rev=np.unique(dst[::-1],return_index=True)[1]; chosen=np.sort(len(dst)-1-rev); r.iloc[dst[chosen]]=d.iloc[ix[chosen]].to_numpy()
   seen+=n
 return (r if r is not None else pd.DataFrame(columns=cols)),seen
def main():
 p=argparse.ArgumentParser(); p.add_argument("--parquet-dir",default="parquet_v3"); p.add_argument("--sample-per-file",type=int,default=20000); p.add_argument("--seed",type=int,default=20261224); p.add_argument("--out",default="diagnostics/slot_policy_search_v3.json"); a=p.parse_args()
 root=Path(a.parquet_dir); files=sorted(x for pre in ("baseline","fixed_1","fixed_2") for x in root.glob(f"{pre}_t*.parquet"))
 if not files: raise SystemExit(f"No parquet shards under {root}")
 frames=[]; counts={}; seen={}
 for i,f in enumerate(files):
  d,n=sample(f,a.sample_per_file,a.seed+i); d["source_shard"]=f.stem; d["source_group"]=f.stem.rsplit("_t",1)[0]; frames.append(d); counts[f.name]=len(d); seen[f.name]=n; print(f"[sample] {f.name}: {len(d):,}/{n:,}",flush=True)
 d=pd.concat(frames,ignore_index=True); y=d.best_action.to_numpy(np.int64); lm=d.legal_mask.fillna(0).to_numpy(np.int64); legal=((lm[:,None]>>np.arange(6))&1).astype(bool)
 q=d[Q].to_numpy(dtype=np.float64,copy=True); q[~np.isfinite(q)]=np.nan; v=d[V].to_numpy(dtype=np.float64,copy=True); v[~np.isfinite(v)]=0
 visited=legal&(v>0)&np.isfinite(q); qv=np.where(visited,q,-np.inf); qs=np.sort(qv,axis=1); has2=visited.sum(1)>=2; margin=np.full(len(d),np.nan); margin[has2]=qs[has2,-1]-qs[has2,-2]
 qmax=np.max(qv,axis=1); labelq=q[np.arange(len(d)),y]; labelvisited=visited[np.arange(len(d)),y]; labelmax=labelvisited&np.isclose(labelq,qmax,atol=1e-6,rtol=0)
 matched=np.column_stack([pd.to_numeric(d[f"slot{i}_matched"],errors="coerce").fillna(0).to_numpy() for i in range(4)]).astype(int); mn=matched.sum(1); fixed=d.fixed_slot_mask.fillna(0).to_numpy(np.int64); step=d.decision_step.fillna(-1).to_numpy(np.int64)
 stepbin=np.where(step<0,"unknown",np.where(step<=2,"0-2",np.where(step<=5,"3-5",np.where(step<=10,"6-10",np.where(step<=20,"11-20",np.where(step<=30,"21-30","31+"))))))
 action={}
 for aidx,name in enumerate(A):
  m=legal[:,aidx]; vm=visited[:,aidx]; action[name]={"legal_rows":int(m.sum()),"visited_rows":int(vm.sum()),"visit_rate_when_legal":float(vm.sum()/max(m.sum(),1)),"mean_visits":float(v[vm,aidx].mean()) if vm.any() else None,"selected_rows":int((y==aidx).sum()),"selection_rate_when_legal":float(((y==aidx)&m).sum()/max(m.sum(),1))}
 slot=[]; long=[]
 for s in range(4):
  elig=legal[:,s+1]&(matched[:,s]==0)&((fixed&(1<<s))==0); vis=elig&(v[:,s+1]>0)&np.isfinite(q[:,s+1]); chosen=(y==s+1)
  slot.append({"slot":s,"eligible_rows":int(elig.sum()),"visited_rows":int(vis.sum()),"visit_rate_when_eligible":float(vis.sum()/max(elig.sum(),1)),"mean_visits":float(v[vis,s+1].mean()) if vis.any() else None,"mean_visit_share":float((v[elig,s+1]/np.maximum(v[elig].sum(1),1)).mean()) if elig.any() else None,"selected_rows":int((chosen&elig).sum()),"selection_rate_when_eligible":float((chosen&elig).sum()/max(elig.sum(),1)),"mean_q":float(q[vis,s+1].mean()) if vis.any() else None})
  ix=np.flatnonzero(elig)
  if len(ix):
   long.append(pd.DataFrame({"slot":s,"selected":chosen[ix].astype(int),"visited":vis[ix],"visits":v[ix,s+1],"q":q[ix,s+1],"source_group":d.source_group.iloc[ix].to_numpy(),"step_bin":stepbin[ix],"matched_n":mn[ix],"goal_id":d.goal_id.iloc[ix].to_numpy(),"resource_tier":d.resource_tier.iloc[ix].to_numpy(),"fixed_slot_mask":fixed[ix],"opt_idx":d[f"slot{s}_opt_idx"].iloc[ix].to_numpy(),"tier":d[f"slot{s}_tier"].iloc[ix].to_numpy(),"value":d[f"slot{s}_value"].iloc[ix].to_numpy()}))
 L=pd.concat(long,ignore_index=True); L["value_bin"]=pd.cut(L.value,[-np.inf,3.7,5.6,7,10,np.inf],labels=["<=3.7","3.7-5.6","5.6-7","7-10",">10"])
 strata={}
 for key in ("source_group","step_bin","matched_n","goal_id","resource_tier","fixed_slot_mask","opt_idx","tier","value_bin"):
  strata[key]={}
  for val,g in L.groupby(key,dropna=False,observed=True):
   if len(g)<200: continue
   ent={}
   for s,sg in g.groupby("slot"):
    if len(sg)<30: continue
    ent[str(s)]={"n":int(len(sg)),"selected_rate":float(sg.selected.mean()),"visit_rate":float(sg.visited.mean()),"mean_visits":float(sg.loc[sg.visited,"visits"].mean()) if sg.visited.any() else None,"mean_q":float(sg.loc[sg.visited,"q"].mean()) if sg.visited.any() else None}
   if ent: strata[key][str(val)]=ent
 # compact Q-margin summaries by source and step
 dm=d[["source_group"]].copy(); dm["step_bin"]=stepbin; dm["margin"]=margin
 mg={}
 for (src,st),g in dm.groupby(["source_group","step_bin"]):
  z=g.margin.dropna()
  if len(z): mg[f"{src}|{st}"]={"n":len(z),"q_margin_p10_p50_p90":[float(z.quantile(x)) for x in (.1,.5,.9)]}
 result={"sample":{"rows":len(d),"sample_per_file":counts,"eligible_rows_seen_per_file":seen,"sampling":"uniform reservoir per shard; bounded memory"},"integrity":{"label_not_legal":int((~legal[np.arange(len(d)),y]).sum()),"label_action_unvisited":int((~labelvisited).sum()),"label_q_not_max":int((~labelmax).sum()),"rows_with_2plus_visited_legal_actions":int(has2.sum()),"q_margin_quantiles":{str(k):float(np.nanquantile(margin,k)) for k in (0,.1,.25,.5,.75,.9,.99,1) if np.isfinite(margin).any()}},"action_search_stats":action,"slot_position_stats":slot,"q_margin_by_source_and_step":mg,"slot_selection_by_context":strata,"interpretation":{"visits_vs_selection":"Slot visit asymmetry persisting within eligibility/state strata points toward search/expansion-order effects; similar visits but differing Q/selection points toward state/reward differences.","q_margin":"Small top-two Q gaps indicate ambiguous teacher labels; compare stage and decision step.","limitations":"Observational teacher-log analysis only; no counterfactual MCTS and no neural-policy inference. Sparse strata omitted; no causal claim from marginal rates."}}
 out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),encoding="utf-8"); print(json.dumps(result,ensure_ascii=False,indent=2,default=str)); print(f"Saved: {out}")
if __name__=="__main__": main()
