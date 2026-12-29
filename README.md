# Hi, I’m Aliza.

I build machine learning models and study the mistakes they make. [Can changing a few words affect a résumé’s score?](https://github.com/aliza71/aliza71/blob/main/projects.py#L62)

[![Churn model results. 60 calls identify 35 cancellations and 234 calls identify 106.](https://raw.githubusercontent.com/aliza71/aliza71/main/churn.svg)](https://aliza71.github.io/aliza71/#explorer)

**How many cancellations can a team spot with 60 calls?**

In a simulation with 1,000 subscriptions, my churn model flags 60 accounts at a 0.50 cutoff. Of those, 35 cancel. Lower the cutoff to 0.30 and the model catches 106 cancellations, but the call list grows to 234. That leaves a practical question for a retention team. Are 71 more potential cancellations worth 174 more calls?

**[Try the interactive model explorer →](https://aliza71.github.io/aliza71/#explorer)** · [Explore the 3D density map](https://aliza71.github.io/aliza71/) · [Browse the Python code](https://github.com/aliza71/aliza71/blob/main/projects.py)

## Selected work

| Project | What I tested | What I found |
| --- | --- | --- |
| [Customer retention](https://github.com/aliza71/aliza71/blob/main/projects.py#L49) | How usage, price, tenure and support requests help prioritize outreach | Logistic regression scored 0.759 ROC-AUC on 1,000 held-out subscriptions. |
| [Credit risk](https://github.com/aliza71/aliza71/blob/main/projects.py#L36) | How many simulated defaults a review queue would miss | At a 0.50 cutoff, 205 reviews capture 129 of 290 defaults. The model misses 161. |
| [Résumé screening](https://github.com/aliza71/aliza71/blob/main/projects.py#L62) | Whether rewording the same skills changes TF-IDF similarity | Across 120 pairs, the rewrite lowered average similarity by 0.0283. The templates also differ in word overlap. |

## Reproduce the analysis

These AI-assisted projects use synthetic data. Results describe the simulations. The churn experiment measures prediction only, so it cannot tell us whether a call would prevent cancellation.

From the [repository](https://github.com/aliza71/aliza71), run the following commands.

```bash
python -m pip install -r requirements.txt
python projects.py all
python make_data.py > visual_data.json
```

The first script saves datasets, predictions and metrics in `results/`. The [visualization script](https://github.com/aliza71/aliza71/blob/main/make_data.py) computes the PCA projection, evaluation curves and confusion matrices for 91 cutoffs per classifier. The website embeds a snapshot so it also works offline.
