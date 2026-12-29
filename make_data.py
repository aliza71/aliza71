from pathlib import Path
import pandas as pd, numpy as np, json
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
p=Path(__file__).parent/'results'
rng=np.random.default_rng(24)
df=pd.read_csv(p/'credit_risk_data.csv')
X=df.drop(columns=['simulated_default'])
pca=PCA(n_components=3,random_state=42)
z=pca.fit_transform(StandardScaler().fit_transform(X))
limit=np.max(np.abs(z),axis=0)
idx=rng.choice(len(df),size=340,replace=False)
pts=[[*[round(float(v),5) for v in (z[i]/limit)],int(df.simulated_default.iloc[i])] for i in idx]
out={'points':pts,'variance':round(float(sum(pca.explained_variance_ratio_)*100),1),'axisScale':[round(float(x),2) for x in limit], 'models':{}}
for k,f in [('risk','credit_risk_predictions.csv'),('churn','customer_churn_predictions.csv')]:
 d=pd.read_csv(p/f); y=d.actual.to_numpy(); prob=d.predicted_probability.to_numpy()
 fpr,tpr,_=roc_curve(y,prob)
 pr,rec,_=precision_recall_curve(y,prob)
 # Sample chart coordinates while retaining endpoints. Thresholds for dashboard are exact.
 def sample(a,b):
  ix=np.unique(np.linspace(0,len(a)-1,min(120,len(a)),dtype=int))
  return [[round(float(a[i]),4),round(float(b[i]),4)] for i in ix]
 thresholds=[]
 for t in np.linspace(.05,.95,91):
  pred=prob>=t; tp=int((pred&(y==1)).sum()); tn=int((~pred&(y==0)).sum()); fp=int((pred&(y==0)).sum()); fn=int((~pred&(y==1)).sum())
  thresholds.append([round(float(t),2),tp,fp,fn,tn])
 out['models'][k]={'roc':sample(fpr,tpr),'pr':sample(rec,pr),'auc':round(roc_auc_score(y,prob),4),'ap':round(average_precision_score(y,prob),4),'positive_rate':round(float(y.mean()),4),'n':len(y),'thresholds':thresholds}
pairs=pd.read_csv(p/'resume_audit_pairs.csv')
out['resume']={'plain':round(float(pairs.plain_score.mean()),4),'polished':round(float(pairs.polished_score.mean()),4),'delta':round(float(pairs.delta.mean()),4),'deltas':[round(float(v),5) for v in pairs.delta],'pairs':len(pairs)}
print(json.dumps(out,separators=(',',':')))
