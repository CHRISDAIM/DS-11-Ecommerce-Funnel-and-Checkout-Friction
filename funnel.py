"""Sequential, same-item funnel; session risk at first recorded product view."""
import numpy as np
import pandas as pd
import zipfile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,brier_score_loss
from common import source,save
URL="https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset/events.csv"
def sessionize(d):
    d=d.drop_duplicates().sort_values(["visitorid","timestamp"],kind="stable").copy()
    gap=d.groupby("visitorid",sort=False).timestamp.diff()
    fresh=gap.isna()|gap.gt(30*60*1000)
    d["session"]=fresh.cumsum().astype("int64")
    return d
def stages(d):
    keys=["session","itemid"]
    v=d.loc[d.event.eq("view")].groupby(keys,sort=False).timestamp.min().rename("view_t").reset_index()
    c=d.loc[d.event.eq("addtocart"),keys+["timestamp"]].merge(v,on=keys)
    c=c[c.timestamp>=c.view_t].groupby(keys,sort=False).timestamp.min().rename("cart_t").reset_index()
    p=d.loc[d.event.eq("transaction"),keys+["timestamp"]].merge(c,on=keys)
    p=p[p.timestamp>=p.cart_t].groupby(keys,sort=False).timestamp.min().rename("ordered_t").reset_index()
    direct=d.loc[d.event.eq("transaction"),keys+["timestamp"]].merge(v,on=keys)
    direct=direct[direct.timestamp>=direct.view_t].groupby(keys,sort=False).timestamp.min().rename("buy_after_view").reset_index()
    detail=v.merge(c,on=keys,how="left").merge(p,on=keys,how="left").merge(direct,on=keys,how="left")
    first=v.sort_values("view_t",kind="stable").drop_duplicates("session")
    summary=detail.groupby("session",sort=False)[["cart_t","ordered_t","buy_after_view"]].min().reset_index()
    return first.merge(summary,on="session",validate="one_to_one")
def main():
    with source("events.zip",URL) as (path,p):
        with zipfile.ZipFile(path) as z:
            d=pd.read_csv(z.open("events.csv"),usecols=["timestamp","visitorid","event","itemid"])
    if set(d.event)!={"view","addtocart","transaction"} or d.isna().any().any(): raise ValueError("unexpected source schema")
    events=sessionize(d)
    session=stages(events)
    t=pd.to_datetime(session.view_t,unit="ms",utc=True)
    session["hour"]=t.dt.hour
    session["dow"]=t.dt.dayofweek
    session["period"]=pd.cut(session.hour,[-1,5,11,17,23],labels=["00–05","06–11","12–17","18–23"])
    session["cart"]=session.cart_t.notna().astype(int)
    session["sequential_purchase"]=session.ordered_t.notna().astype(int)
    session["purchase_after_view"]=session.buy_after_view.notna().astype(int)
    # Last full 28 days, with 30m buffer at split and final data boundary.
    split=events.timestamp.max()-28*86400*1000
    end=events.timestamp.max()-30*60*1000
    last=events.groupby("session",sort=False).timestamp.max().rename("last_event_t")
    session=session.join(last,on="session")
    train=session[session.last_event_t<split-30*60*1000]
    test=session[(session.view_t>=split)&(session.last_event_t<end)]
    y=test.purchase_after_view.to_numpy()
    rate=train.purchase_after_view.mean()
    group=train.groupby("itemid").purchase_after_view.agg(["sum","count"])
    weights=(group["sum"]+100*rate)/(group["count"]+100)
    def features(x):
        return np.column_stack([np.sin(x.hour*np.pi/12),np.cos(x.hour*np.pi/12),
                                np.sin(x.dow*2*np.pi/7),np.cos(x.dow*2*np.pi/7), x.itemid.map(weights).fillna(rate)*100])
    # Fit using a disjoint recent calibration training period with the item rate derived earlier.
    calcut=split-28*86400*1000
    hist=train[train.last_event_t<calcut-30*60*1000]
    cal=train[train.view_t>=calcut]
    rate=hist.purchase_after_view.mean()
    g=hist.groupby("itemid").purchase_after_view.agg(["sum","count"])
    weights=(g["sum"]+100*rate)/(g["count"]+100)
    model=LogisticRegression(max_iter=200).fit(features(cal),cal.purchase_after_view)
    score=model.predict_proba(features(test))[:,1]
    overall=test[["cart","sequential_purchase","purchase_after_view"]].sum().to_dict()
    hourly=test.groupby("period",observed=True).agg(sessions=("cart","size"),cart=("cart","sum"),purchase=("sequential_purchase","sum")).reset_index().to_dict("records")
    save({"source":p|{"raw_events":len(d),"deduplicated_events":len(events)},"holdout_start_utc":pd.to_datetime(split,unit="ms",utc=True).isoformat(),"holdout_view_sessions":len(test),"holdout_stage_counts":overall,"holdout_stage_rates":{"view_to_cart":overall["cart"]/len(test),"cart_to_sequential_purchase":overall["sequential_purchase"]/overall["cart"]},"utc_daypart":hourly,
          "methods":{"first_view_score":{"ap":average_precision_score(y,score),"brier":brier_score_loss(y,score)},"historical_rate":{"ap":float(y.mean()),"brier":brier_score_loss(y,np.full(len(y),rate))},"item_history":{"ap":average_precision_score(y,test.itemid.map(weights).fillna(rate)),"brier":brier_score_loss(y,test.itemid.map(weights).fillna(rate))}},"monitoring":["event schema, duplicates and treatment of equal timestamps","weekly UTC daypart coverage and authenticated user share if available","watch experiment and instrumentation changes before attributing checkout friction"]})
if __name__=="__main__": main()
