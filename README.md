# Hi, I'm Aliza 👋

**Applied Statistics · Data Science · Responsible AI**

I’m building a learning portfolio at the intersection of statistical reasoning, machine learning and data storytelling.

🌐 **[Explore the interactive 3D Data Lab](https://aliza71.github.io/aliza71/)** *(available once GitHub Pages is enabled)*

## Featured projects

| Project | Approach | Reproducible result |
| :--- | :--- | :--- |
| Credit risk modeling | Logistic regression, holdout evaluation | ROC-AUC 0.7454 |
| Customer churn prediction | Predictive analytics, baseline comparison | ROC-AUC 0.7589 |
| Résumé scoring sensitivity | TF-IDF, paired bootstrap | Mean score change −0.0283 |

All three labs use seeded **synthetic datasets**, not actual customer, financial, applicant or company data. The results are illustrative and are not validated for real-world decision-making.

### Reproduce the experiments

```bash
python -m pip install -r requirements.txt
python projects.py all
```

Run each experiment individually with `python projects.py credit-risk`, `python projects.py customer-churn`, or `python projects.py resume-audit`.

- [Source code](projects.py) — data generation, training, testing and evaluation
- [3D website source](index.html) — interactive data visualization, project filter and case studies
- `results/` — generated datasets, predictions and evaluation metrics after running the script

## Method and limitations

- Classifiers use stratified 75/25 train-test splits and preprocessing pipelines fitted only on training data.
- ROC-AUC measures ranking discrimination; average precision provides a second metric. A prior-only classifier supplies the baseline.
- The résumé experiment holds listed skills constant while varying wording. Its paired bootstrap interval describes generated examples, not real applicants or demographic fairness.
- Code, documentation and visual design were developed with AI assistance as an educational starting point. Results reflect the specified synthetic assumptions; no claims of independent professional work or deployment.

## Tools

`Python` · `NumPy` · `pandas` · `scikit-learn` · `HTML/CSS/JavaScript`
