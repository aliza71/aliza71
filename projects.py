"""Three reproducible, synthetic-data analytics projects. Run: python projects.py all"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, average_precision_score, mean_absolute_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def classification(X, y):
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.25,random_state=SEED,stratify=y)
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    model.fit(Xtr,ytr)
    probabilities=model.predict_proba(Xte)[:,1]
    dummy=DummyClassifier(strategy="prior").fit(Xtr,ytr)
    baseline=dummy.predict_proba(Xte)[:,1]
    metrics={"test_rows":len(yte),"positive_rate":round(float(yte.mean()),4),
             "roc_auc":round(roc_auc_score(yte,probabilities),4),
             "pr_auc":round(average_precision_score(yte,probabilities),4),
             "baseline_roc_auc":round(roc_auc_score(yte,baseline),4)}
    return metrics,pd.DataFrame({"actual":yte,"predicted_probability":probabilities}),model

def risk():
    """Illustrative credit-risk classification; never use for actual credit decisions."""
    rng=np.random.default_rng(SEED); n=3500
    df=pd.DataFrame({"utilization":rng.beta(2,3,n),"late_payments":rng.poisson(.65,n),
                     "debt_to_income":rng.uniform(.05,.75,n),"account_age_months":rng.integers(3,180,n)})
    logit=-3+3.4*df.utilization+.65*df.late_payments+2.5*df.debt_to_income-.008*df.account_age_months
    y=pd.Series(rng.binomial(1,sigmoid(logit)),name="simulated_default")
    metrics,pred,model=classification(df,y)
    pd.concat([df,y],axis=1).to_csv(OUT/"credit_risk_data.csv",index=False)
    pred.to_csv(OUT/"credit_risk_predictions.csv",index=False)
    metrics["interpretation"]="Holdout discrimination of a toy logistic model; not validated on any real borrowers."
    return metrics

def churn():
    """Model synthetic subscription churn and compare against a prior-only baseline."""
    rng=np.random.default_rng(SEED+1); n=4000
    df=pd.DataFrame({"monthly_usage_hours":rng.gamma(3,4,n),"support_tickets":rng.poisson(1,n),
                     "tenure_months":rng.integers(1,61,n),"monthly_price":rng.uniform(15,100,n)})
    logit=-1.3-.10*df.monthly_usage_hours+.45*df.support_tickets-.035*df.tenure_months+.025*df.monthly_price
    y=pd.Series(rng.binomial(1,sigmoid(logit)),name="simulated_churn")
    metrics,pred,model=classification(df,y)
    pd.concat([df,y],axis=1).to_csv(OUT/"customer_churn_data.csv",index=False)
    pred.to_csv(OUT/"customer_churn_predictions.csv",index=False)
    metrics["interpretation"]="Ranking performance on generated records; coefficients reflect simulation assumptions."
    return metrics

def resume():
    """Paired wording sensitivity audit. No real resumes or hiring decisions."""
    skills=["Python","SQL","statistics","data visualization","machine learning","Tableau"]
    rng=np.random.default_rng(SEED+2)
    jobs=[]; plain=[]; polished=[]
    for i in range(120):
        chosen=rng.choice(skills,size=3,replace=False)
        job="Analyst needed for "+", ".join(chosen)+". Build reports and analyze data."
        p="Experience with "+", ".join(chosen)+". Created reports and analyzed data."
        q="Leveraged "+", ".join(chosen)+". Delivered actionable analytical insights and reporting solutions."
        jobs.append(job); plain.append(p); polished.append(q)
    # Fit vocabulary on reference job requirements, not paired resume descriptions.
    vectorizer=TfidfVectorizer(ngram_range=(1,2),lowercase=True).fit(jobs)
    a=vectorizer.transform(jobs)
    def scores(texts):
        b=vectorizer.transform(texts)
        return np.asarray(a.multiply(b).sum(axis=1)).ravel()
    p,q=scores(plain),scores(polished)
    delta=q-p
    boot=np.array([rng.choice(delta,size=len(delta),replace=True).mean() for _ in range(2000)])
    pd.DataFrame({"job":jobs,"plain":plain,"polished":polished,"plain_score":p,"polished_score":q,"delta":delta}).to_csv(OUT/"resume_audit_pairs.csv",index=False)
    return {"pairs":len(delta),"mean_plain":round(float(p.mean()),4),"mean_polished":round(float(q.mean()),4),
            "mean_delta":round(float(delta.mean()),4),"ci_low":round(float(np.percentile(boot,2.5)),4),
            "ci_high":round(float(np.percentile(boot,97.5)),4),
            "interpretation":"Paired bootstrap interval conditional on generated examples; wording sensitivity, not demographic fairness or proof of LLM preference."}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",choices=["all","credit-risk","customer-churn","resume-audit"],default="all",nargs="?")
    args=parser.parse_args(); OUT.mkdir(exist_ok=True)
    projects={"credit-risk":risk,"customer-churn":churn,"resume-audit":resume}
    selected=projects if args.project=="all" else {args.project:projects[args.project]}
    report={k:f() for k,f in selected.items()}
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
