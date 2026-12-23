export default {
  'mle-1-1': {
    minutes: 40,
    objectives: [
      'Describe the eight stages of the ML lifecycle and name the artefact each stage hands to the next',
      'Translate a business goal into an ML task and an offline metric, and estimate its value with simple arithmetic',
      'Explain what MLOps maturity levels 0, 1 and 2 look like in practice',
      'State which inputs fully determine a trained model, and why each must be versioned',
      'Map the roles on an ML team to the stages they own',
    ],
    prerequisites: [],
    visual: 'lifecycle', visualAt: 1,
    sections: [
      { h: 'The model is the small box', md: `In 2015 a group of Google engineers published "Hidden Technical Debt in Machine Learning Systems". Its best-known figure shows the machine learning code as a small black box in the middle of a much larger diagram. Around it sit data collection, data verification, feature extraction, configuration, resource management, serving infrastructure, analysis tools and monitoring. The point was not that models are unimportant. It was that the model is the part you can finish in a notebook, and everything around it is what keeps it working for years.

You will feel this the first time you ship something. Training a gradient-boosted classifier with an AUC of 0.84 takes an afternoon. Getting that same model to score 20,000 patients a night, with the right features, without breaking when a source table changes, and with someone alerted when it starts to degrade, takes weeks.

An **ML engineer** owns that surrounding system. The job is to make models:

- **reproducible**: you can rebuild the exact model from its recorded inputs,
- **deployable**: it can be served in batch or behind an API without a human copying files,
- **observable**: you can see its inputs, outputs, latency and accuracy in production,
- **maintainable**: someone other than the author can retrain, fix and retire it.

**MLOps** is the set of practices that makes this repeatable across many models. It borrows from DevOps (version control, automated tests, continuous delivery, monitoring) and adds what is special about ML: the behaviour of the system depends on data, not only on code, so data and models need the same care as code.` },

      { h: 'The lifecycle is a loop', md: `It helps to name the stages and, more usefully, the artefact each one hands to the next. If you cannot name the handoff, the stage is probably happening in someone's head.

1. **Problem framing.** Business goal to ML task to metric. Output: a one-page spec with the decision the model supports, the target, the metric and the minimum useful performance.
2. **Data.** Ingestion, labelling, validation, versioning. Output: a versioned training dataset plus a schema (column names, types, allowed ranges).
3. **Experimentation.** Features and model families compared under a fixed evaluation protocol. Output: tracked runs with parameters and metrics.
4. **Training pipeline.** The winning recipe turned into code that runs end to end from raw data without a human. Output: a model artefact plus metadata.
5. **Evaluation and approval.** Offline metrics on a held-out set, subgroup checks, comparison with the current production model. Output: a model version marked as approved in a **model registry**.
6. **Deployment.** Batch job or online service, often rolled out gradually. Output: a running service and its version label.
7. **Monitoring.** Service health, input data quality, drift, prediction distribution, and true performance once labels arrive. Output: dashboards and alerts.
8. **Retraining.** Triggered by a schedule, by a drift alert or by a drop in performance. It feeds back into stage 4, and sometimes all the way to stage 1 when the problem itself has changed.

The arrow from monitoring back to training is what makes this a loop. A model that is deployed and never watched is not finished; it is abandoned. Click through the stages in the interactive visual to see the artefacts flow.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
<defs><marker id="a11" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="20" y="30" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="80" y="57" text-anchor="middle" fill="currentColor" stroke="none">1 Framing</text>
<rect x="180" y="30" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="240" y="57" text-anchor="middle" fill="currentColor" stroke="none">2 Data</text>
<rect x="340" y="30" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="400" y="57" text-anchor="middle" fill="currentColor" stroke="none">3 Experiments</text>
<rect x="500" y="30" width="120" height="44" rx="8" fill="var(--fig-accent)"/><text x="560" y="57" text-anchor="middle" fill="#fff" stroke="none">4 Train pipeline</text>
<rect x="500" y="200" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="560" y="227" text-anchor="middle" fill="currentColor" stroke="none">5 Evaluate</text>
<rect x="340" y="200" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="400" y="227" text-anchor="middle" fill="currentColor" stroke="none">6 Deploy</text>
<rect x="180" y="200" width="120" height="44" rx="8" fill="var(--fig-accent-2)"/><text x="240" y="227" text-anchor="middle" fill="currentColor" stroke="none">7 Monitor</text>
<rect x="20" y="200" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="80" y="227" text-anchor="middle" fill="currentColor" stroke="none">8 Retrain trigger</text>
<line x1="140" y1="52" x2="178" y2="52" marker-end="url(#a11)"/><line x1="300" y1="52" x2="338" y2="52" marker-end="url(#a11)"/><line x1="460" y1="52" x2="498" y2="52" marker-end="url(#a11)"/>
<line x1="560" y1="74" x2="560" y2="198" marker-end="url(#a11)"/><text x="562" y="132" fill="currentColor" stroke="none">model +</text><text x="562" y="148" fill="currentColor" stroke="none">metadata</text>
<line x1="500" y1="222" x2="462" y2="222" marker-end="url(#a11)"/><line x1="340" y1="222" x2="302" y2="222" marker-end="url(#a11)"/><line x1="180" y1="222" x2="142" y2="222" marker-end="url(#a11)"/>
<path d="M80,200 C80,140 420,140 545,76" marker-end="url(#a11)" stroke-dasharray="5 4"/><text x="250" y="150" fill="currentColor" stroke="none">schedule, drift or performance drop</text>
<text x="320" y="285" text-anchor="middle" fill="currentColor" stroke="none">Each arrow is a handoff of a concrete artefact; the dashed arrow closes the loop.</text>
</svg>`, caption: 'The ML lifecycle. Monitoring feeds retraining, which re-enters the automated training pipeline rather than a notebook.' },
        check: { q: 'Which stage should produce a model version marked as approved in a registry?', options: ['Experimentation and tuning', 'Evaluation and approval', 'Monitoring in production', 'Problem framing and scoping'], answer: 1, why: 'Approval is a deliberate gate after offline evaluation and comparison with production; the registry records which version passed it.' } },

      { h: 'Worked example: framing a readmission model', md: `Framing is where most of the value is won or lost, so do it with numbers before writing code.

A hospital discharges **1,000** patients a month. **15%** of them are readmitted within 30 days, so **150** readmissions. A transitional-care nurse team can phone and follow up **100** patients a month. Clinical staff estimate that a follow-up call lowers a high-risk patient's chance of readmission by **25%** (treat this as an assumption to be tested, not a fact).

The decision is: which 100 patients get a call? That makes the ML task a ranking problem, and the metric that matches the decision is **precision at 100**: of the 100 patients you flag, how many would really have been readmitted.

Work out the value by hand.

- **No model (random choice):** 100 × 0.15 = **15** true future readmissions reached. Calls prevent 15 × 0.25 = **3.75** readmissions a month.
- **Model with precision@100 = 0.40:** **40** true future readmissions reached. Calls prevent 40 × 0.25 = **10** a month.
- **Gain from the model:** 10 − 3.75 = **6.25** readmissions a month, or 6.25 × 12 = **75** a year.

If finance puts the cost of a readmission at USD 15,000, that is 75 × 15,000 = **USD 1.125 million** a year. Note also the recall: 40 / 150 = **26.7%** of readmissions are reached. The capacity of the nurse team, not the model, caps the benefit.

This page of arithmetic changes what you build. AUC over all patients matters less than ranking quality at the top 10%. A model that is 2 points better in AUC but no better at the top 100 is worth nothing here. And the minimum useful performance is clear: anything at or below 15% precision is no better than chance.`,
        check: { q: 'In the example, the model improves from precision@100 = 0.40 to 0.50. How many extra readmissions a month are prevented?', options: ['2.5', '10', '1.0', '6.25'], answer: 0, why: '50 reached × 0.25 = 12.5 prevented, versus 10 before: an extra 2.5 a month.' } },

      { h: 'What a model version really is', md: `Here is the definition that the rest of this course rests on. A trained model is the output of a function:

**M = T(c, d, θ, e, s)**

- **M** is the model artefact (the weights, trees or coefficients you save to disk).
- **T** is the training procedure.
- **c** is the code version, usually a git commit hash.
- **d** is the data version: the exact rows used, identified by a snapshot ID or a content hash.
- **θ** (theta) is the configuration: hyperparameters, feature list, train/test split settings.
- **e** is the environment: Python version, library versions, sometimes hardware (GPU kernels can differ).
- **s** is the random seed or seeds.

Change any one input and you may get a different model. That is why the core MLOps rule is **version all five**. If you record only the code, you cannot rebuild last quarter's model, because last quarter's data has been overwritten. If you record code and data but not library versions, a scikit-learn upgrade can change default hyperparameters and your "same" model differs.

**Lineage** is the recorded link from a deployed model back to those five inputs. When an auditor, a clinician or a customer asks "why did the model say this in March?", lineage is how you answer.

Google's MLOps guidance describes three maturity levels, which make a useful map:

- **Level 0, manual.** Notebooks, a model file copied by hand, retraining when someone remembers, no monitoring. Most teams start here, and for a first model that is fine.
- **Level 1, automated training pipeline.** Training runs as code on new data (on a schedule or a trigger), experiments and models are tracked, the model registry gates promotion, and the same feature code serves training and production.
- **Level 2, CI/CD for the pipeline itself.** Changes to the pipeline code are tested and deployed automatically, and monitoring can trigger retraining without a human starting it.

A related term you will hear constantly is **training/serving skew**: the model sees differently computed features in production than it saw in training. Level 1 attacks it by sharing feature code between both paths.`,
        check: { q: 'A colleague retrains with the same git commit and config but gets a different model. What is the most likely missing piece of the record?', options: ['The brand and model of the GPU that trained it', 'The data version or the library versions', 'The name of the notebook the code came from', 'The file size of the saved model artefact'], answer: 1, why: 'With code and config fixed, the remaining inputs are data, environment and seed. Data and library versions are the usual culprits.' } },

      { h: 'Code: a training script that leaves a paper trail', md: `The jump from level 0 to level 1 starts with one script that trains from raw data and writes metadata next to the model. Nothing fancy, but every model it produces can be traced.

~~~python
# train.py : one command, traceable output
import hashlib, json, subprocess, sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

CONFIG = {"C": 0.5, "seed": 42, "test_size": 0.2,
          "features": ["age", "prior_admits", "los_days"]}

def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main(data_path, out_dir):
    df = pd.read_csv(data_path)
    X, y = df[CONFIG["features"]], df["readmitted_30d"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=CONFIG["test_size"],
        random_state=CONFIG["seed"], stratify=y)
    model = LogisticRegression(C=CONFIG["C"], max_iter=1000).fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    meta = {
        "config": CONFIG,
        "data_sha256": file_sha256(data_path),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        "metrics": {"test_auc": round(float(auc), 4)},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta

if __name__ == "__main__":
    print(main(sys.argv[1], sys.argv[2]))
~~~

The metadata file covers code (commit), data (hash), config and the result. The environment is covered by a pinned requirements file, which you will meet in the reproducibility lesson.

The second piece is a **promotion gate**: a rule, written in code, that decides whether a candidate replaces production.

~~~python
def should_promote(candidate, production, min_gain=0.005):
    # Both metadata dicts must be evaluated on the SAME held-out set.
    gain = candidate["metrics"]["test_auc"] - production["metrics"]["test_auc"]
    return gain >= min_gain
~~~

The comment is the important line. Comparing a candidate scored on this month's test set with a production model scored on last year's test set tells you nothing. A real gate also checks subgroups (for example AUC for patients over 75) so that an average gain cannot hide a loss for one group.`,
      },

      { h: 'Roles and who owns what', md: `ML systems cross team boundaries, and most production incidents happen at a boundary. Knowing who owns each stage tells you who to call.

- **Product owner or business lead:** owns stage 1. Decides what decision the model supports and what counts as success.
- **Domain expert** (a clinician, a fraud analyst, a merchandiser): defines labels, sanity-checks features, reviews errors. In medicine their sign-off is often mandatory.
- **Data engineer:** owns ingestion pipelines, source tables and their schemas (stage 2).
- **Data scientist:** owns experimentation and model choice (stage 3), and usually the first version of evaluation.
- **ML engineer:** owns the training pipeline, packaging, serving, monitoring and retraining (stages 4 to 8). Often also the feature code shared between training and serving.
- **Platform or DevOps engineer:** owns the shared infrastructure: compute, CI/CD, container registry, secrets, logging.

On a small team one person wears several hats. That is fine as long as the handoffs still exist as artefacts. The data scientist who is also the ML engineer still benefits from a registry entry that says which model is in production.

Five principles run through all of this, and you will see each again in later lessons: **version everything**, **automate repeated steps**, **make runs reproducible**, **monitor continuously**, and **close the feedback loop** from production back to training.`,
        check: { q: 'A source system renames a column and the nightly model silently scores everyone as low risk. Which boundary failed?', options: ['Data engineering to the pipeline: no schema check', 'Product to data science: the spec was unclear', 'Training to serving: the model was not retrained', 'Registry to deployment: the wrong model was loaded'], answer: 0, why: 'A schema check at ingestion, owned jointly by data and ML engineering, would have failed loudly instead of passing nulls to the model.' } },

      { h: 'Pitfalls, and where this shows up in industry', md: `**Pitfalls you will meet early.**

- Optimising a metric that does not match the decision (AUC when the team can only act on the top 100).
- Treating deployment as the finish line. Models degrade as the world changes; monitoring is part of the build.
- Versioning code but not data, so old models cannot be rebuilt.
- Building level 2 automation for a model nobody has validated yet. Get one model working end to end at level 0, then automate what you repeat.
- Comparing models on different test sets.

**Where it is used.** In **medicine**, hospital risk models (readmission, deterioration, no-show prediction) need lineage because clinicians and governance boards ask why a patient was flagged, and because a change in a lab system or EHR upgrade can shift inputs overnight. Changes to a deployed clinical model usually go through documented change control rather than a quiet file swap. In **business**, churn scoring, demand forecasting, fraud detection and credit scoring all run as recurring pipelines. Banks in particular operate under model risk management rules that expect documented development, independent validation and ongoing monitoring, which is the MLOps lifecycle written as policy.

The shared lesson is that an organisation runs many models for years. The second model is cheaper than the first only if the first was built as a repeatable system.` },
    ],
    caseStudy: { title: 'A grocery chain moves its demand forecasts from level 0 to level 1', domain: 'business', md: `A regional grocery chain forecasts daily demand for 4,000 products in 120 stores: 480,000 store-product series. Forecasts drive automatic replenishment orders, so a bad forecast means either empty shelves or waste on perishables.

**Level 0.** One analyst retrained the forecasting model once a month in a notebook. A full retrain took about three working days, mostly re-running cells, fixing paths and exporting a file that the ordering system picked up from a shared drive. There was no monitoring beyond store managers complaining.

**The incident.** One month the holiday calendar file used as a feature was not updated. The model treated a public holiday as a normal Monday. Mean absolute percentage error (MAPE) across fresh produce rose from **18%** to **27%** and stayed there for about **two weeks**, until store complaints reached the analytics team. Nobody could say which model version was live, because files on the shared drive were overwritten.

**The level 1 plan** the ML engineer proposed had five parts, in this order:

1. Move feature and training code from the notebook into a package with one entry point, run weekly by a scheduler.
2. Validate inputs before training: schema, row counts per store (expect roughly 4,000 products), and that the holiday calendar covers the next 60 days.
3. Write metadata with every model (commit, data snapshot, config, metrics) and register it.
4. Gate promotion: the candidate must not be worse than production by more than 0.5 MAPE points on the last four weeks, overall and for fresh produce separately.
5. Monitor daily MAPE once sales arrive (labels here come back after one day) and alert if fresh-produce MAPE exceeds 22% for two consecutive days.

**Results after a quarter.** The weekly retrain runs unattended in about four hours of compute. Analyst time per retrain fell from three days to roughly an hour of review. A later calendar gap was caught by validation before training, not by customers. A short supplier outage that genuinely shifted demand triggered the MAPE alert on day two rather than week two.

The model itself barely changed. Almost all of the gain came from the system around it, which is the lesson of the small black box.` },
    mistakes: [
      'Choosing AUC or accuracy by habit. Start from the decision and its capacity limit, then pick the metric (precision@k, recall at a fixed alert rate, cost-weighted error).',
      'Saving only the model file. Save commit, data hash, config, metrics and environment next to it, or the model cannot be rebuilt or audited.',
      'Calling a model done at deployment. Plan the monitoring and the retraining trigger before launch, including how and when true labels arrive.',
      'Automating everything before one model has proven useful. Ship a simple end-to-end version first, then automate the steps you actually repeat.',
      'Letting each stage hand over by email or chat. Every handoff should be a versioned artefact: spec, dataset, run, registered model, dashboard.',
    ],
    interview: [
      { q: 'What does MLOps add on top of DevOps?', a: 'DevOps versions and tests code and automates delivery. In ML, behaviour also depends on data and on trained artefacts, so MLOps adds data validation and versioning, experiment tracking, a model registry, monitoring for drift and model performance (not only uptime), and automated retraining. The test suite covers data and models as well as code.' },
      { q: 'You join a team where models live in notebooks. What do you do first?', a: 'Pick the most valuable model and make it reproducible end to end: a training script run from raw data, pinned dependencies, metadata with commit, data version and metrics, and a basic input schema check. Then add monitoring of inputs and outcomes. Only after that would I add scheduling, a registry and CI. Reproducibility and visibility come before full automation.' },
      { q: 'How do you choose the offline metric for a new model?', a: 'Start from the decision. Ask what action the prediction triggers, how many actions the business can take, and what each kind of error costs. If a team can act on 100 cases, precision@100 or a cost-weighted metric at that cutoff fits better than global AUC. I also agree a minimum useful value with stakeholders, such as beating the current rule or random selection.' },
      { q: 'What is a model registry for?', a: 'It is the source of truth for model versions: each entry links an artefact to its lineage (code, data, config, metrics) and records its stage, such as candidate, approved or production. Deployment pulls from the registry, so you always know which version is live and can roll back to a previous one.' },
      { q: 'What is training/serving skew and how do you prevent it?', a: 'It is a mismatch between how features are computed in training and in production, so the model sees inputs it was not trained on. Prevent it by sharing one feature implementation between both paths, logging production features and comparing their distributions to training, and testing the serving path on rows with known training-time features.' },
    ],
    keyPoints: [
      'The model is a small part of an ML system; data, pipelines, serving and monitoring are most of the work.',
      'The lifecycle is a loop: framing, data, experiments, training pipeline, evaluation, deployment, monitoring, retraining.',
      'Frame with numbers first: the decision, its capacity, the metric that matches it, and the value of improvement.',
      'A model is a function of code, data, config, environment and seed; version all five to get lineage.',
      'Maturity levels: 0 manual, 1 automated training pipeline with registry, 2 CI/CD for the pipeline itself.',
      'Every handoff between stages and roles should be a versioned artefact, not an email.',
    ],
    quiz: [
      { q: 'A fraud team can review 500 transactions a day out of 200,000. Which offline metric matches the decision best?', options: ['Overall accuracy across all 200,000 transactions', 'Precision (or recall) among the top 500 scores', 'ROC AUC over the whole day of transactions', 'Training loss on last month of transactions'], answer: 1, why: 'The team can only act on the top 500, so ranking quality at that cutoff is what drives value. Accuracy is dominated by the many legitimate transactions.' },
      { q: 'Which list fully determines a trained model, in principle?', options: ['Code, config and the trained model file', 'Code, data, config, environment and seed', 'Data, seed and the hyperparameter config', 'Model file, metrics and the git commit hash'], answer: 1, why: 'M = T(c, d, θ, e, s). Omitting any input can make a rebuild differ.' },
      { q: 'What most clearly distinguishes MLOps level 1 from level 0?', options: ['Models are trained on GPUs in the cloud instead of on laptops', 'Training is an automated pipeline on new data, models tracked', 'A dedicated data scientist owns each model in production', 'Deep learning models replace the simpler linear baselines'], answer: 1, why: 'Level 1 is defined by automated, repeatable training and tracking; level 0 is manual.' },
      { q: 'A candidate model has AUC 0.86 on this month\'s test set; production had 0.84 on last year\'s test set. What should the promotion gate conclude?', options: ['Promote it, because 0.86 is 0.02 higher than the current 0.84', 'No conclusion: score both on the same held-out data', 'Reject it, because newer models always carry more risk in production', 'Promote it only if it is also faster and smaller than the current one'], answer: 1, why: 'Metrics on different test sets are not comparable; the data itself may be easier or harder.' },
      { q: 'In the readmission example, why is the benefit capped regardless of model quality?', options: ['Because AUC cannot be higher than 1, however good the model', 'Only 100 calls a month are possible, so 100 patients at most', 'Because the readmission rate is fixed at 15% for the hospital', 'Because the hospital only has 1,000 patients in its records'], answer: 1, why: 'Even a perfect model reaches 100 of 150 future readmissions; capacity bounds the value.' },
      { q: 'Monitoring shows healthy latency and no errors, yet business outcomes worsen. What does this suggest?', options: ['The model cannot be the cause, because the service reports no errors at all', 'The model may be quietly wrong: check drift and delayed performance', 'The servers need more memory, because outcomes depend on response time', 'The registry is broken and is serving an old version of the model file'], answer: 1, why: 'ML systems often fail silently; service health says nothing about prediction quality.' },
      { q: 'Who should normally define what counts as a positive label for a sepsis alert model?', options: ['The platform engineer who deploys it', 'Clinical experts with the data scientist', 'Whoever writes the SQL that pulls labels', 'The model, from patterns in the records'], answer: 1, why: 'Label definitions encode clinical meaning; domain experts must own or approve them.' },
    ],
    practice: { type: 'written', prompt: `You inherit a customer churn model. A data scientist trains it by hand in a notebook every quarter and emails a model.pkl file to an engineer, who copies it onto the scoring server. Nobody knows which data each version was trained on, and there is no monitoring.

Write a plan (about 300 to 400 words) to move this model to MLOps level 1. List the **five most important changes in order**, and for each say what artefact it produces, what failure it prevents, and roughly how you would check it is working. Finish with one thing you would deliberately **not** do yet, and why.`,
      rubric: [
        'Starts by making training reproducible from code (script or package, pinned environment) before adding scheduling or tooling',
        'Records lineage for every model: git commit, data version or hash, config and metrics stored with the artefact',
        'Adds input validation (schema, ranges, row counts) and a promotion gate that compares candidate and production on the same data',
        'Adds monitoring that covers inputs or predictions and true churn outcomes when they arrive, with an alert and an owner',
        'Replaces the emailed file with a registry or versioned storage that deployment pulls from, enabling rollback',
        'Names something deferred (for example full CI/CD or a feature store) with a sensible reason such as proving value first',
      ] },
    reading: [
      { title: 'Hidden Technical Debt in Machine Learning Systems', by: 'D. Sculley et al. (NeurIPS 2015)', note: 'The source of the small-black-box figure and a catalogue of ways ML systems rot.' },
      { title: 'Designing Machine Learning Systems', by: 'Chip Huyen (O\'Reilly, 2022)', note: 'Clear, practical treatment of framing, data, deployment and monitoring.' },
      { title: 'Machine Learning Operations (MLOps): Overview, Definition, and Architecture', by: 'D. Kreuzberger, N. Kühl, S. Hirschl (IEEE Access, 2023)', note: 'Maps MLOps principles, components and roles from interviews and literature.' },
      { title: 'Rules of Machine Learning: Best Practices for ML Engineering', by: 'Martin Zinkevich (Google)', note: 'Short, opinionated rules on launching and maintaining a first production model.' },
    ],
  },

  'mle-1-2': {
    minutes: 50,
    objectives: [
      'Explain why notebook code breaks in production and restructure it into a small, testable package',
      'Show with numbers how training/serving skew corrupts predictions, and prevent it with shared feature code',
      'Validate API inputs at the boundary and return correct HTTP status codes',
      'Build a FastAPI prediction service with health checks, a pinned requirements file and a Dockerfile',
      'Choose between batch and real-time serving from the timing of the decision',
    ],
    prerequisites: ['mle-1-1'],
    visual: 'api', visualAt: 1,
    sections: [
      { h: 'Why notebooks do not survive production', md: `Notebooks are excellent for exploring: you see data, plots and errors immediately. They are poor at the three things production needs: running the same way every time, being tested, and being imported by other code.

The core problem is **hidden state**. A notebook is a live Python process plus a list of cells you may have run in any order. Suppose cell 3 defines a scaler, cell 7 refits it on a filtered dataframe, and you then re-run cell 5 to train. The trained model depends on an execution order that exists only in your memory. Restart the kernel and run top to bottom, and you may get a different model, or an error.

Other habits that break in production:

- **Hard-coded paths** such as a file on your laptop.
- **Global variables** that functions read silently.
- **Copy-pasted feature code**, one version for training and a slightly different one for scoring.
- **No input checks**, because in exploration you know what your data looks like.
- **Unpinned libraries**, so the server installs a newer pandas with different defaults.

Moving to production does not mean abandoning notebooks. It means the logic that matters (loading, features, training, prediction) moves into **functions in modules**, and the notebook becomes a thin client that imports them. If a function is worth trusting, it is worth a test.` },

      { h: 'Anatomy of a small ML service', md: `Here is a layout that scales from a weekend project to a team service. Each file has one job.

~~~text
heart-risk/
  pyproject.toml          # package metadata
  requirements.txt        # pinned versions for the service
  Dockerfile
  src/heart_risk/
    features.py           # raw payload -> model features (used by train AND serve)
    train.py              # data -> fitted model + metadata.json
    predict.py            # load artefact once, score validated features
    schemas.py            # request/response schemas (Pydantic)
    app.py                # FastAPI app: /health, /predict
  tests/
    test_features.py
    test_schemas.py
    test_api.py
  models/                 # artefacts pulled from the registry at build time
~~~

The most important line is the comment on **features.py**. The same function must turn raw inputs into model features in training and in serving. If you write it twice, the two copies will drift apart, usually silently.

A request then flows through the service like this: the client sends JSON, the schema validates it (rejecting bad input with a 4xx error), the shared feature function transforms it, the model loaded at start-up scores it, and the response returns the score with the model version. Every request and response is logged so that monitoring has something to look at.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
<defs><marker id="a12" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="10" y="100" width="90" height="50" rx="8" fill="var(--fig-soft)"/><text x="55" y="122" text-anchor="middle" fill="currentColor" stroke="none">Client</text><text x="55" y="140" text-anchor="middle" fill="currentColor" stroke="none">JSON</text>
<rect x="130" y="40" width="480" height="170" rx="10" stroke-dasharray="4 4"/><text x="370" y="60" text-anchor="middle" fill="currentColor" stroke="none">FastAPI service (one process, model loaded at start-up)</text>
<rect x="150" y="100" width="100" height="50" rx="8" fill="var(--fig-accent)"/><text x="200" y="122" text-anchor="middle" fill="#fff" stroke="none">Validate</text><text x="200" y="140" text-anchor="middle" fill="#fff" stroke="none">schema</text>
<rect x="280" y="100" width="100" height="50" rx="8" fill="var(--fig-soft)"/><text x="330" y="122" text-anchor="middle" fill="currentColor" stroke="none">features.py</text><text x="330" y="140" text-anchor="middle" fill="currentColor" stroke="none">shared</text>
<rect x="410" y="100" width="80" height="50" rx="8" fill="var(--fig-soft)"/><text x="450" y="130" text-anchor="middle" fill="currentColor" stroke="none">Model</text>
<rect x="515" y="100" width="85" height="50" rx="8" fill="var(--fig-soft)"/><text x="557" y="122" text-anchor="middle" fill="currentColor" stroke="none">200 risk</text><text x="557" y="140" text-anchor="middle" fill="currentColor" stroke="none">+ version</text>
<line x1="100" y1="125" x2="148" y2="125" marker-end="url(#a12)"/><line x1="250" y1="125" x2="278" y2="125" marker-end="url(#a12)"/><line x1="380" y1="125" x2="408" y2="125" marker-end="url(#a12)"/><line x1="490" y1="125" x2="513" y2="125" marker-end="url(#a12)"/>
<line x1="200" y1="150" x2="200" y2="238" marker-end="url(#a12)"/><rect x="140" y="240" width="140" height="40" rx="8" fill="var(--fig-accent-2)"/><text x="210" y="265" text-anchor="middle" fill="currentColor" stroke="none">422 + error list</text>
<line x1="450" y1="150" x2="450" y2="238" marker-end="url(#a12)"/><rect x="380" y="240" width="160" height="40" rx="8" fill="var(--fig-soft)"/><text x="460" y="265" text-anchor="middle" fill="currentColor" stroke="none">log inputs, score</text>
</svg>`, caption: 'Request path through a prediction service. Invalid input stops at the schema with a 422; valid input goes through the shared feature code and the model, and both inputs and outputs are logged for monitoring.' },
        check: { q: 'Why should the model be loaded when the service starts rather than inside the /predict handler?', options: ['Loading it on each request changes the predictions slightly every time', 'Loading takes seconds and memory, so per request it adds latency', 'FastAPI does not allow file access inside request handler functions', 'A model loaded at startup is more accurate than one loaded later'], answer: 1, why: 'Load once, reuse for every request. Per-request loading turns a millisecond prediction into a slow one.' } },

      { h: 'Worked example: skew in one feature', md: `Training/serving skew sounds abstract until you see the numbers. Take a deliberately tiny logistic model for heart risk with one feature, standardised age:

z = (age − 50) / 10, and logit = −2 + 0.8 · z

The training pipeline computed z using the training mean (50) and standard deviation (10). Now a 70-year-old arrives.

**Correct serving path.** z = (70 − 50) / 10 = **2.0**. logit = −2 + 0.8 × 2.0 = **−0.4**. Probability = 1 / (1 + e^0.4) = 1 / (1 + 1.492) = **0.401**.

**Skewed serving path.** An engineer rewrote the scoring code and forgot the standardisation, so the model receives 70 as if it were z. logit = −2 + 0.8 × 70 = **54**. Probability = 1 / (1 + e^−54), which is **1.000** to many decimal places.

Anyone older than about 10 now gets a risk above 99%. Nothing crashes. The API returns 200 OK with a plausible-looking number. This is why skew is dangerous: it produces confident garbage, not errors.

Subtler versions are more common than forgetting a step:

- training computed "days since last visit" relative to the snapshot date, serving relative to today;
- training filled missing cholesterol with the training median, serving filled it with 0;
- training read blood pressure in mmHg from one system, serving receives it from a device in a different unit.

The defence has three parts. Put the transformation in **one function** imported by both paths, and save its fitted parameters (means, medians, category lists) inside the model artefact, for example as a scikit-learn Pipeline. Write a **test** that feeds a few training rows through the serving path and checks the scores match those computed in training. And **log** serving features so their distribution can be compared with training.`,
        check: { q: 'In the example, what probability would a 50-year-old get through the correct path?', options: ['0.5', 'About 0.119', 'About 0.401', 'About 0.881'], answer: 1, why: 'z = 0, so logit = −2 and probability = 1 / (1 + e^2) = 1 / 8.389 ≈ 0.119.' } },

      { h: 'Validating inputs at the boundary', md: `An API is a **trust boundary**: anything can arrive. Missing fields, strings where numbers belong, ages of −5, a blood pressure of 2,500 typed with an extra zero, or a JSON true sent as an age. A model will happily multiply any number by its coefficients, so the checks must happen before the model sees the data.

A request **schema** is a contract. For each field it states:

- **presence**: required or optional (and the default if optional),
- **type**: integer, number, boolean, string, or one of a fixed set of categories,
- **range**: plausible bounds, usually wider than the training range but excluding the impossible,
- **extras**: whether unknown fields are rejected (they usually should be, because a typo such as "systolic" for "systolic_bp" otherwise leads to a silently missing field).

Two details trip people up in Python. First, **bool is a subclass of int**, so isinstance(True, int) is True. A naive type check accepts true as age 1. Second, **NaN** passes isinstance(x, float) but fails every comparison, so range checks written as "if x < 60: error" let it through; write them as "if not (60 <= x <= 250): error".

When validation fails, return an HTTP **4xx** status, which means "the client sent something wrong", with a body listing every problem. FastAPI returns **422 Unprocessable Content** for schema failures by default. Keep **5xx** for failures on your side (the model file is missing, a dependency timed out). The distinction matters for monitoring: a spike in 422s points at a client or upstream change; a spike in 500s points at your service.

Two values deserve a separate decision: values that are valid but **outside the training range** (a 104-year-old when the oldest training patient was 95). Rejecting them blocks real patients; accepting them silently extrapolates. A common compromise is to accept, score, and add a warning flag to the response and the log.`,
        check: { q: 'A client sends {"age": true, "systolic_bp": 130, "smoker": false}. What should a careful validator do?', options: ['Accept it, because true converts to 1', 'Reject age: a boolean is not an age', 'Convert age to the training mean, 50', 'Return a 500 server error to the client'], answer: 1, why: 'In Python bool is a subclass of int, so a naive check accepts it. Reject explicitly with a 4xx error.' } },

      { h: 'Code: the FastAPI service', md: `FastAPI uses **Pydantic** models as request schemas, so validation is declared rather than hand-written. Strict mode stops silent coercion (a string "50" or a boolean becoming an integer).

~~~python
# src/heart_risk/schemas.py
from pydantic import BaseModel, ConfigDict, Field

class PatientIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    age: int = Field(ge=0, le=120)
    systolic_bp: float = Field(ge=60, le=250, allow_inf_nan=False)
    smoker: bool

class RiskOut(BaseModel):
    risk: float
    model_version: str
~~~

~~~python
# src/heart_risk/app.py
import logging
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI

from .features import to_frame          # the SAME function train.py uses
from .schemas import PatientIn, RiskOut

logging.basicConfig(level=logging.INFO)   # the default level is WARNING, which would hide every info line
log = logging.getLogger("heart_risk")
state = {}

@asynccontextmanager
async def lifespan(app):
    state["model"] = joblib.load("models/model.joblib")   # load once
    state["version"] = open("models/VERSION").read().strip()
    yield
    state.clear()

app = FastAPI(title="heart-risk", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok", "model_version": state.get("version")}

@app.post("/predict", response_model=RiskOut)
def predict(p: PatientIn):
    X = to_frame(p.model_dump())
    risk = float(state["model"].predict_proba(X)[0, 1])
    log.info("predict inputs=%s risk=%.3f", p.model_dump(), risk)   # the default format ignores extra=
    return RiskOut(risk=round(risk, 4), model_version=state["version"])
~~~

Pin the environment the service was tested with. The versions below are an example; pin whatever you actually tested.

~~~text
# requirements.txt
fastapi==0.115.6
uvicorn==0.34.0
pydantic==2.10.4
scikit-learn==1.6.0
pandas==2.2.3
joblib==1.4.2
~~~

And package it as a container so the server runs exactly what you ran:

~~~dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY models/ ./models/
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "heart_risk.app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
~~~

Copying requirements.txt before the source code is deliberate: Docker caches each layer, so editing app.py does not reinstall every library. Running as a non-root user limits the damage if the service is ever compromised.` },

      { h: 'Testing the service', md: `Three layers of tests cover most of the risk, and each runs in seconds.

~~~python
# tests/test_api.py
from fastapi.testclient import TestClient
from heart_risk.app import app

def test_valid_request_returns_risk():
    with TestClient(app) as client:          # runs the lifespan, loads the model
        r = client.post("/predict", json={"age": 70, "systolic_bp": 150.0, "smoker": True})
        assert r.status_code == 200
        assert 0.0 <= r.json()["risk"] <= 1.0

def test_boolean_age_is_rejected():
    with TestClient(app) as client:
        r = client.post("/predict", json={"age": True, "systolic_bp": 150.0, "smoker": True})
        assert r.status_code == 422
~~~

- **Unit tests** for features.py: hand-computed inputs and outputs, including missing values and edge categories.
- **Schema tests**: every rule has a payload that violates it.
- **Smoke tests** of the API, as above, plus a **parity test** that scores a few saved training rows through /predict and compares with the scores recorded at training time, which catches skew.

Breck and colleagues at Google published "The ML Test Score", a rubric of such checks across data, model, infrastructure and monitoring. It is a good checklist for what to add next once these basics exist.

**Batch or real-time?** Serving through an API is one option. Decide by when the decision is needed:

- **Batch**: score a whole table on a schedule and write results to a database. Nightly churn scores for a campaign, weekly readmission lists. Simple, cheap, high throughput, easy to rerun.
- **Real-time**: answer each request in milliseconds. A fraud check during card authorisation, a triage score while the patient is in the emergency department. Needs latency budgets, scaling, timeouts and a fallback when the model is unavailable.

Many systems use both: batch for most decisions, real-time for the few that cannot wait. The same features.py and the same model artefact should serve both, or you have built two places for skew to hide.`,
        check: { q: 'A bank needs to block suspicious card payments before they are approved, typically within a couple of hundred milliseconds. Which serving mode fits?', options: ['Nightly batch scoring written to a table for the morning', 'A real-time API with a latency budget and a fallback', 'A monthly report of risky merchants for the fraud team', 'Manual review of every payment by a fraud analyst'], answer: 1, why: 'The decision happens during the transaction, so it must be scored online, with a fallback if the model times out.' } },

      { h: 'Pitfalls, and where this is used', md: `**Pitfalls.**

- Returning 200 with a default prediction when inputs are invalid. Downstream systems cannot tell a real score from a placeholder. Return a 4xx error instead.
- Validating only types, not ranges. A blood pressure of 2,500 is a valid float.
- Logging full payloads containing names, addresses or record numbers. Log what monitoring needs, pseudonymise identifiers, and follow your data protection rules.
- Shipping without a version in the response. When a complaint arrives you need to know which model produced the score.
- Retraining with a newer library than the service runs. Pickled scikit-learn models are not guaranteed to load correctly across versions; train and serve with the same pinned versions.

**Where it is used.** In **medicine**, risk scores are increasingly served inside clinical systems: a deterioration score refreshed every few hours from vitals, or a no-show prediction for tomorrow's clinic list. Input validation there is a patient-safety control, because a unit mismatch can silently push a patient up or down a list. In **business**, prediction APIs back credit decisions at application time, product recommendations on page load and fraud checks during payment, while batch jobs produce churn lists, lead scores and demand forecasts. The engineering in this lesson, one feature path, strict schemas, pinned environments and containers, is common to all of them.` },
    ],
    caseStudy: { title: 'A no-show predictor that scored every patient as reliable', domain: 'medicine', md: `An outpatient department with about 2,400 appointments a week built a model to predict no-shows. Patients above a risk threshold received an extra reminder call. In offline evaluation the model flagged the top 15% of appointments (about 360 a week) with precision around 0.35, against a base no-show rate of 12%.

The data scientist trained it in a notebook. One feature was "lead time": days between booking and appointment, the strongest predictor. In the notebook it was computed from two date columns as a number of days. When an engineer wrapped the model in an API, the booking date arrived as a timestamp string in a different format, and the conversion helper returned lead time in **hours**. A 10-day lead time became 240.

The service never errored. Because long lead times meant high risk in the model, nearly every appointment was pushed above the threshold, and the call team was handed roughly 2,000 names a week instead of 360. They could not call them all and fell back to calling in list order, which was effectively random. For six weeks nobody linked the overload to the model.

The fix had four parts:

1. **One feature module.** Lead time is computed by a single function in features.py, imported by training and the API, with a unit test: booking 2026-03-01, appointment 2026-03-11 must give 10.
2. **A parity test** in CI scoring 200 saved training rows through the API and requiring every score to match the training-time score within 1e-6.
3. **Schema with ranges.** Lead time must be between 0 and 365 days; anything else returns 422 and is counted on a dashboard.
4. **Volume monitoring.** An alert fires if the weekly flagged share leaves the range 10% to 20%. This single check would have caught the original bug on the first day: the flagged share had jumped to about 83%.

After the fix, the flagged list returned to about 360 a week. The team then evaluated the intervention properly: among flagged patients randomised to calls versus no calls over eight weeks, they measured the no-show difference directly instead of assuming it.` },
    mistakes: [
      'Keeping two copies of feature code (notebook and service). Put features in one module imported by both, and test parity on saved training rows.',
      'Using isinstance(x, int) for integers. It accepts booleans; check for bool first or use a strict schema.',
      'Writing range checks that NaN slips through. Use "not (low <= x <= high)" or forbid NaN in the schema.',
      'Returning 200 with a fallback score for invalid input. Return 4xx with every error listed, and count those responses on a dashboard.',
      'Loading the model inside the request handler. Load once at start-up and expose /health so the platform knows when the service is ready.',
      'Unpinned dependencies or training and serving on different library versions. Pin, and build the service image from the same lockfile used in training.',
    ],
    interview: [
      { q: 'How do you prevent training/serving skew?', a: 'Use one feature implementation shared by training and serving, ideally with fitted parameters stored inside the model artefact (for example a scikit-learn Pipeline). Add a parity test that scores saved training rows through the serving path and compares to training-time predictions. In production, log features and compare their distributions with training.' },
      { q: 'What HTTP status codes should a prediction API return and when?', a: '200 for a successful prediction. 4xx when the client sent something invalid; FastAPI uses 422 for schema violations, and 400 is common for other bad requests. 5xx when the service failed, for example the model could not load (500) or a dependency is unavailable (503). Separating them tells you whether to look at clients or at your own service.' },
      { q: 'Why is a /health endpoint useful?', a: 'Load balancers and orchestrators such as Kubernetes poll it to decide whether to send traffic to an instance or restart it. A readiness check should only succeed once the model is loaded, so traffic is not sent to an instance that would fail. Returning the model version there also helps operations confirm which version is live.' },
      { q: 'When would you choose batch over real-time serving?', a: 'When the decision is not needed at the moment of the event: daily churn lists, weekly risk registers, overnight forecasts. Batch is cheaper, easier to rerun and audit, and tolerant of slow models. I choose real-time when the decision happens inside a user interaction or transaction and cannot wait, and then I add a latency budget, timeouts and a fallback.' },
      { q: 'What would you log from a prediction service?', a: 'Request ID, timestamp, model version, the validated features (with identifiers removed or pseudonymised), the prediction, latency and any validation warnings. That supports drift monitoring, debugging and later joining with true outcomes to measure performance, without storing personal data the monitoring does not need.' },
    ],
    keyPoints: [
      'Move logic from notebooks into functions in modules; the notebook becomes a client of the package.',
      'Training/serving skew produces confident wrong answers, not errors; one shared feature function and a parity test prevent most of it.',
      'Validate at the boundary: presence, type, range and unknown fields. Watch for bool-as-int and NaN.',
      'Return 4xx for bad input, 5xx for your own failures, and include the model version in every response.',
      'Load the model once at start-up, expose /health, pin dependencies and ship as a container.',
      'Choose batch or real-time by when the decision is needed; share features and artefacts between both.',
    ],
    quiz: [
      { q: 'A notebook trains fine after "Run all" today but fails on a colleague\'s machine. Which cause is most likely?', options: ['Python is non-deterministic, so the same notebook gives different results on each machine', 'Hidden state or unpinned dependencies: hard-coded paths or other library versions', 'The model is too large for the colleague\'s machine, which crashes before training ends', 'The colleague\'s CPU is slower, and the notebook times out before the training finishes'], answer: 1, why: 'Notebook state and environment differences are the usual reasons code is not portable.' },
      { q: 'Training standardised income with mean 40,000 and SD 10,000. Serving forgets to standardise. A customer with income 60,000 should have z = 2, the correct z-score. What does the model see?', options: ['2', '60,000, the raw income', '0, the training mean', '−2, with the sign flipped'], answer: 1, why: 'Without the transform, the raw value is passed where a z-score is expected, a classic skew bug.' },
      { q: 'Which check catches {"systolic_bp": NaN}?', options: ['if x < 60 or x > 250: reject', 'if not (60 <= x <= 250)', 'if not isinstance(x, float)', 'if x is None: reject it'], answer: 1, why: 'All comparisons with NaN are False, so the first test passes NaN, while "not (60 <= x <= 250)" rejects it.' },
      { q: 'Why copy requirements.txt and install dependencies before copying the source code in a Dockerfile?', options: ['Docker requires the requirements file to be copied before anything else', 'So that layer is cached and code edits skip the reinstall', 'It makes the final image smaller by removing the build files afterwards', 'It fixes the Python version used inside the container for every build'], answer: 1, why: 'Layers are cached; changing only source code reuses the expensive install layer.' },
      { q: 'A spike in 422 responses with no change to your code most likely indicates…', options: ['The model has drifted and now rejects unusual inputs', 'A client started sending data in a different format', 'The server ran out of memory and is refusing requests', 'The model file is missing, so validation always fails'], answer: 1, why: '422s mean requests failed validation, which points at changed inputs from callers.' },
      { q: 'Which test most directly detects training/serving skew?', options: ['Checking that the API always returns valid JSON with a score field', 'Scoring saved training rows through the API and comparing results', 'Measuring p95 latency under load to see if the service slows down', 'Running a linter on the serving code to catch unused imports early'], answer: 1, why: 'A parity test compares the two paths on identical inputs.' },
      { q: 'Weekly risk lists for a care-management team are best served by…', options: ['A real-time API called once per patient', 'A scheduled batch job writing to a table', 'An on-device model on each nurse\'s tablet', 'Manual scoring by an analyst in a notebook'], answer: 1, why: 'The decision happens weekly on a whole population; batch is simpler and cheaper.' },
    ],
    practice: { type: 'code', prompt: `You are building the boundary of a heart-risk API. Write two functions.

**validate(payload)** returns a list of error strings (empty if valid). Each error string must **start with the field name** (for example "age: must be an integer"). Rules:

- payload must be a dict; otherwise return a single error starting with "payload".
- **age**: required, an integer (booleans are not integers), 0 to 120 inclusive.
- **systolic_bp**: required, an int or float (not bool), 60 to 250 inclusive; NaN and infinity are invalid.
- **smoker**: required, a bool.
- Any other key is an error starting with that key's name, for example "height: unknown field".
- A field with a wrong type gets one error (do not also report its range).

**handle(payload, model)** returns a tuple (status_code, body). If validate finds errors return (422, {"errors": errors}) and do **not** call the model. Otherwise call model(age, systolic_bp, smoker), which returns a probability, and return (200, {"risk": that value rounded to 4 decimals, "model_version": MODEL_VERSION}).`,
      starter: `MODEL_VERSION = "2026.12.1"

def validate(payload):
    errors = []
    # your checks here
    return errors

def handle(payload, model):
    return 200, {"risk": model(payload["age"], payload["systolic_bp"], payload["smoker"])}
`,
      tests: `ok = {"age": 50, "systolic_bp": 130, "smoker": False}
assert validate(ok) == [], validate(ok)
assert validate({"age": 0, "systolic_bp": 60.0, "smoker": True}) == []
assert validate({"age": 120, "systolic_bp": 250, "smoker": False}) == []
e = validate({"age": -5, "systolic_bp": 130, "smoker": False})
assert len(e) == 1 and e[0].startswith("age"), e
e = validate({"systolic_bp": 130})
assert len(e) == 2 and sorted(x.split(":")[0] for x in e) == ["age", "smoker"], e
e = validate({"age": True, "systolic_bp": 130, "smoker": False})
assert len(e) == 1 and e[0].startswith("age"), e
e = validate({"age": 40.0, "systolic_bp": 130, "smoker": False})
assert len(e) == 1 and e[0].startswith("age"), e
e = validate({"age": 40, "systolic_bp": "high", "smoker": True})
assert len(e) == 1 and e[0].startswith("systolic_bp"), e
e = validate({"age": 40, "systolic_bp": float("nan"), "smoker": True})
assert len(e) == 1 and e[0].startswith("systolic_bp"), e
e = validate({"age": 40, "systolic_bp": float("inf"), "smoker": True})
assert len(e) == 1 and e[0].startswith("systolic_bp"), e
e = validate({"age": 40, "systolic_bp": 2500, "smoker": True})
assert len(e) == 1 and e[0].startswith("systolic_bp"), e
e = validate({"age": 40, "systolic_bp": True, "smoker": True})
assert len(e) == 1 and e[0].startswith("systolic_bp"), e
e = validate({"age": 40, "systolic_bp": 120, "smoker": 1})
assert len(e) == 1 and e[0].startswith("smoker"), e
e = validate({"age": 40, "systolic_bp": 120, "smoker": True, "height": 180})
assert len(e) == 1 and e[0].startswith("height"), e
e = validate([1, 2, 3])
assert len(e) == 1 and e[0].startswith("payload"), e

calls = []
def fake_model(age, bp, smoker):
    calls.append((age, bp, smoker))
    return 0.123456
status, body = handle(ok, fake_model)
assert status == 200 and body == {"risk": 0.1235, "model_version": MODEL_VERSION}, (status, body)
status, body = handle({"age": 300, "systolic_bp": 130, "smoker": False}, fake_model)
assert status == 422 and len(body["errors"]) == 1, (status, body)
assert len(calls) == 1, "model must not be called for invalid input"
print('All tests passed!')
` },
    reading: [
      { title: 'FastAPI documentation (Tutorial and Advanced User Guide)', by: 'Sebastián Ramírez and contributors', note: 'Request bodies, validation errors, lifespan events and testing with TestClient.' },
      { title: 'The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction', by: 'E. Breck, S. Cai, E. Nielsen, M. Salib, D. Sculley (IEEE Big Data, 2017)', note: 'A checklist of tests for data, models, infrastructure and monitoring.' },
      { title: 'Designing Machine Learning Systems', by: 'Chip Huyen (O\'Reilly, 2022)', note: 'Chapter on deployment covers batch versus online prediction and skew.' },
    ],
  },

  'mle-1-3': {
    minutes: 55,
    objectives: [
      'Distinguish covariate drift, concept drift, label drift and upstream data errors using P(X), P(Y|X) and P(Y)',
      'Compute the Population Stability Index by hand and in numpy, with quantile bins and a zero guard',
      'Compute the two-sample Kolmogorov–Smirnov statistic from empirical CDFs and interpret its p-value sensibly at large sample sizes',
      'Design a monitoring plan that covers service health, data quality, drift, predictions, delayed performance and business outcomes',
    ],
    prerequisites: ['mle-1-1', 'mle-1-2'],
    visual: 'drift', visualAt: 2,
    sections: [
      { h: 'Models decay quietly', md: `A model is a compressed summary of the world as it was when the training data was collected. The world keeps moving. Customers change habits, competitors change prices, a hospital replaces its scanners, a lab switches assay, a new fraud pattern spreads. The model keeps answering as if nothing happened.

What makes this hard is that ML systems rarely fail loudly. A broken database query raises an exception. A model fed shifted data returns a number between 0 and 1 with a 200 status code, exactly as before. Latency dashboards stay green while the predictions become quietly wrong.

Worse, the direct signal, true accuracy, often arrives late. You learn whether a 30-day readmission prediction was right after 30 days. A loan default may take a year to show. A cancer diagnosis may be confirmed weeks after a scan. So monitoring has two jobs: measure true performance when labels arrive, and in the meantime watch **proxies** that move earlier, chiefly the distributions of inputs and predictions.

This lesson gives you the vocabulary for what can change, two standard tools for measuring change (PSI and the Kolmogorov–Smirnov test), and a plan for what to monitor and what to do when an alert fires.` },

      { h: 'What can change', md: `Write the data as inputs X and target Y. Their joint distribution factorises as P(X, Y) = P(Y | X) · P(X). Each factor can move.

- **Covariate drift (data drift): P(X) changes, P(Y | X) does not.** The kinds of inputs change but the rule linking inputs to outcome is the same. A marketing campaign brings in younger app users; a hospital opens a paediatric wing. The model may still be right for each kind of input, but now sees more of the inputs it was weaker on, or inputs outside its training range.
- **Concept drift: P(Y | X) changes.** The same inputs now mean something different. A transaction pattern that used to be normal becomes a common fraud technique; after a guideline change, the same symptoms now lead to a different treatment and so a different outcome. This is the most damaging kind, and input monitoring alone cannot see it, because X may look identical.
- **Label drift (prior shift): P(Y) changes.** The base rate moves, for example a flu season raises the share of positive tests. Calibrated probabilities become miscalibrated even if ranking stays good.
- **Upstream data errors.** A renamed column fills with nulls, units switch from mg/dL to µmol/L, a sensor freezes at its last value, a join duplicates rows. Strictly these are bugs, not changes in the world, but they arrive through the same channel and in practice they are among the most frequent causes of alerts.

The response differs by type. Covariate drift into unfamiliar regions may call for retraining with recent data. Concept drift requires new labels, since old labels encode the old rule. Label drift may need only recalibration. Upstream errors need the pipeline fixed, and retraining on broken data would make things worse.

Use the interactive visual: drag the shift slider and watch the production histogram slide away from the training baseline while PSI rises.`,
        check: { q: 'A lab switches glucose reporting from mg/dL to mmol/L without telling the data team. The patients are the same. What is this?', options: ['Concept drift, because glucose now means something else', 'An upstream data error that looks like input drift', 'Label drift, because fewer patients now look diabetic', 'Overfitting, because the model learned the old units'], answer: 1, why: 'Reality did not change, only the encoding. Fix the pipeline (convert units), do not retrain on the mixed data.' } },

      { h: 'Worked by hand: PSI and the KS statistic', md: `**PSI with four bins.** You split a feature into four bins using training-data quartiles, so the training (baseline) share in each bin is q = (0.25, 0.25, 0.25, 0.25). This week's production shares are p = (0.10, 0.20, 0.30, 0.40). Compute each bin's term (p − q) · ln(p / q):

| bin | p | q | p − q | ln(p/q) | term |
|---|---|---|---|---|---|
| 1 | 0.10 | 0.25 | −0.15 | ln 0.4 = −0.9163 | 0.1374 |
| 2 | 0.20 | 0.25 | −0.05 | ln 0.8 = −0.2231 | 0.0112 |
| 3 | 0.30 | 0.25 | 0.05 | ln 1.2 = 0.1823 | 0.0091 |
| 4 | 0.40 | 0.25 | 0.15 | ln 1.6 = 0.4700 | 0.0705 |

PSI = 0.1374 + 0.0112 + 0.0091 + 0.0705 = **0.228**. Notice every term is non-negative: p − q and ln(p / q) always share a sign. Bins that lost mass contribute as well as bins that gained it, and the emptied bin 1 contributes most.

**KS with eight points.** Baseline values a = (1, 2, 3, 4), current values b = (3, 4, 5, 6). The empirical CDF F(t) is the share of values at or below t.

| t | F_a(t) | F_b(t) | gap |
|---|---|---|---|
| 1 | 0.25 | 0.00 | 0.25 |
| 2 | 0.50 | 0.00 | 0.50 |
| 3 | 0.75 | 0.25 | 0.50 |
| 4 | 1.00 | 0.50 | 0.50 |
| 5 | 1.00 | 0.75 | 0.25 |
| 6 | 1.00 | 1.00 | 0.00 |

The KS statistic is the largest gap: **D = 0.5**. You only need to check the observed points, because both CDFs are flat between them. With only four points per sample this is far from significant (scipy reports a p-value of about 0.77), a reminder that the statistic and its significance are different things.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
<defs><marker id="a13" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<line x1="80" y1="250" x2="590" y2="250"/><line x1="80" y1="250" x2="80" y2="40"/>
<text x="150" y="268" text-anchor="middle" fill="currentColor" stroke="none">1</text><text x="220" y="268" text-anchor="middle" fill="currentColor" stroke="none">2</text><text x="290" y="268" text-anchor="middle" fill="currentColor" stroke="none">3</text><text x="360" y="268" text-anchor="middle" fill="currentColor" stroke="none">4</text><text x="430" y="268" text-anchor="middle" fill="currentColor" stroke="none">5</text><text x="500" y="268" text-anchor="middle" fill="currentColor" stroke="none">6</text>
<text x="335" y="290" text-anchor="middle" fill="currentColor" stroke="none">feature value t</text>
<text x="70" y="254" text-anchor="end" fill="currentColor" stroke="none">0</text><text x="70" y="154" text-anchor="end" fill="currentColor" stroke="none">0.5</text><text x="70" y="54" text-anchor="end" fill="currentColor" stroke="none">1</text>
<text x="30" y="150" text-anchor="middle" fill="currentColor" stroke="none" transform="rotate(-90 30 150)">empirical CDF F(t)</text>
<path d="M80,250 H150 V200 H220 V150 H290 V100 H360 V50 H570" stroke="var(--fig-accent)" stroke-width="3"/>
<path d="M80,250 H290 V200 H360 V150 H430 V100 H500 V50 H570" stroke="var(--fig-accent-2)" stroke-width="3" stroke-dasharray="7 4"/>
<line x1="250" y1="153" x2="250" y2="247" marker-start="url(#a13)" marker-end="url(#a13)"/><text x="258" y="205" fill="currentColor" stroke="none">D = 0.5</text>
<rect x="400" y="170" width="16" height="4" fill="var(--fig-accent)" stroke="none"/><text x="424" y="176" fill="currentColor" stroke="none">baseline a = 1, 2, 3, 4</text>
<rect x="400" y="195" width="16" height="4" fill="var(--fig-accent-2)" stroke="none"/><text x="424" y="201" fill="currentColor" stroke="none">current b = 3, 4, 5, 6</text>
</svg>`, caption: 'Empirical CDFs of the two small samples. The KS statistic is the largest vertical gap between the step functions, here 0.5 (reached on the whole interval from 2 to 4).' },
        check: { q: 'Baseline shares are (0.5, 0.5) and current shares are (0.9, 0.1). What is the PSI, to two decimals?', options: ['0.40', '0.88', '0.16', '1.61'], answer: 1, why: '(0.9 − 0.5) ln(1.8) + (0.1 − 0.5) ln(0.2) = 0.4 × 0.588 + (−0.4) × (−1.609) = 0.235 + 0.644 = 0.879.' } },

      { h: 'The definitions, symbol by symbol', md: `**Population Stability Index.**

PSI = Σᵢ (pᵢ − qᵢ) · ln(pᵢ / qᵢ), summed over bins i = 1 … k

- **k** is the number of bins (10 is a common default).
- **qᵢ** is the share of the **baseline** (usually training or a validation window) falling in bin i.
- **pᵢ** is the share of the **current** window (for example the last 7 days) in the same bin.
- **ln** is the natural log.

Three practical choices matter. First, build bin edges from **baseline quantiles**, so each baseline bin holds about 1/k of the data, and make the outer bins open-ended so production values beyond the training range still land in a bin. Second, guard against **empty bins**: ln(0) is undefined, so replace zero shares with a small number such as 1e-6. Third, keep the edges **fixed** across windows; recomputing them on production data hides the very shift you want to see.

PSI is the symmetric form of KL divergence: Σ pᵢ ln(pᵢ/qᵢ) + Σ qᵢ ln(qᵢ/pᵢ), which is KL(p‖q) + KL(q‖p). The usual reading, which comes from credit-scoring practice and is a rule of thumb rather than a statistical test, is **below 0.1** stable, **0.1 to 0.25** moderate shift worth investigating, **above 0.25** major shift. PSI also has a small positive bias from sampling noise alone, so with few rows per bin you will see non-zero values even with no drift.

**Two-sample Kolmogorov–Smirnov statistic.**

D = maxₜ | F_n(t) − G_m(t) |

- **F_n** is the empirical CDF of the n baseline values: the share of them at or below t.
- **G_m** is the empirical CDF of the m current values.
- **max over t** takes the largest vertical gap; checking every observed value suffices.

D lies between 0 (identical empirical distributions) and 1 (no overlap). Under the null hypothesis that both samples come from the same continuous distribution, the distribution of D is known, which gives a **p-value**.

Here is the catch for production monitoring. The p-value depends on sample size. In one simulation with 200,000 values in each sample, shifting the mean by just 0.02 standard deviations gave D ≈ 0.008 and p ≈ 2 × 10⁻⁶: "highly significant" for a shift no clinician or analyst would care about. With large windows, almost everything is significant. Alert on the **size** of the change (D itself, or PSI) with a threshold you have agreed, and use the p-value mainly when samples are small.

For **categorical** features, PSI works directly with categories as bins (include an "unseen" bin for new categories), and a chi-square test plays the role of KS.`,
        check: { q: 'You monitor a feature with 500,000 rows a day. KS gives p = 0.0001 and D = 0.006. What is the sensible reading?', options: ['Major drift: the p-value is tiny, so retrain the model immediately', 'Detectable but tiny; judge by effect size and agreed thresholds', 'The test is broken, because KS should never give such a small p', 'Concept drift has occurred, because the distribution has moved'], answer: 1, why: 'At large n, tiny differences become significant. D = 0.006 is a very small gap between the CDFs.' } },

      { h: 'Code: PSI and KS in numpy, and with scipy', md: `Both statistics are short enough to write yourself, which is also the best way to understand their edge cases.

~~~python
import numpy as np

EPS = 1e-6

def quantile_edges(baseline, bins=10):
    return np.quantile(np.asarray(baseline, float), np.linspace(0, 1, bins + 1))

def bin_shares(x, edges):
    # digitize on the INNER edges: below the first inner edge -> bin 0,
    # above the last -> bin k-1, so outer bins are open-ended
    idx = np.digitize(np.asarray(x, float), edges[1:-1])
    counts = np.bincount(idx, minlength=len(edges) - 1)
    return counts / counts.sum()

def psi(baseline, current, bins=10):
    edges = quantile_edges(baseline, bins)
    q = np.clip(bin_shares(baseline, edges), EPS, None)
    p = np.clip(bin_shares(current, edges), EPS, None)
    return float(np.sum((p - q) * np.log(p / q)))

def ks_statistic(a, b):
    a, b = np.sort(a), np.sort(b)
    t = np.concatenate([a, b])
    fa = np.searchsorted(a, t, side="right") / len(a)
    fb = np.searchsorted(b, t, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))

rng = np.random.default_rng(42)
base = rng.normal(50, 10, 5000)            # baseline: training window
for shift in [0, 2, 4, 10]:
    cur = rng.normal(50 + shift, 10, 5000)
    print(shift, round(psi(base, cur), 3), round(ks_statistic(base, cur), 3))
~~~

In one run with this seed, mean shifts of 0, 2, 4 and 10 (that is 0, 0.2, 0.4 and 1 standard deviation) gave PSI of about 0.008, 0.046, 0.215 and 1.03, and KS statistics of about 0.02, 0.08, 0.19 and 0.41. A 0.4 SD shift lands in the "investigate" band; a 1 SD shift is far beyond "major".

scipy gives the KS statistic and a p-value directly:

~~~python
from scipy import stats

res = stats.ks_2samp(base, cur)
print(res.statistic, res.pvalue)
~~~

A daily monitoring job then loops over the important features and writes a report:

~~~python
def drift_report(train_df, prod_df, features, psi_warn=0.1, psi_alert=0.25):
    rows = []
    for f in features:
        v = psi(train_df[f].dropna(), prod_df[f].dropna())
        rows.append({"feature": f, "psi": round(v, 3),
                     "ks_d": round(ks_statistic(train_df[f].dropna(), prod_df[f].dropna()), 3),
                     "null_rate": round(prod_df[f].isna().mean(), 3),
                     "status": "alert" if v >= psi_alert else "warn" if v >= psi_warn else "ok"})
    return rows
~~~

Note the null rate column. Dropping nulls before PSI is correct for the distribution, but a jump in missing values is itself one of the most common upstream failures, so track it separately.`,
      },

      { h: 'What to monitor, and what to do when it fires', md: `A complete monitoring plan has six layers, from fastest to slowest signal:

1. **Service health**: request rate, error rate (4xx and 5xx separately), latency percentiles such as p50 and p99. Seconds to minutes.
2. **Data quality**: schema, null rates, out-of-range counts, row counts per batch, share of unseen categories. Minutes to hours.
3. **Input drift**: PSI or KS for the most important features, against a fixed baseline. Daily or per batch.
4. **Prediction drift**: the distribution of scores, and the share of cases above the decision threshold. Immediately available and often the single most useful proxy, because it summarises all inputs through the model.
5. **Model performance**: AUC, precision at the operating threshold, calibration, once true labels arrive. Days to months later.
6. **Business outcome**: the KPI the model exists for, such as readmissions, fraud losses or churn.

Some design decisions make the difference between useful and ignored monitoring:

- **Window size.** Too small and noise triggers alerts; too large and a sudden break is diluted. Daily windows of a few thousand rows work for many tabular models.
- **Segments.** Drift in one hospital site, one country or one acquisition channel can vanish in the aggregate. Monitor key segments separately.
- **Feature importance.** Hundreds of PSI alerts on minor features train people to ignore alerts. Alert on the features the model relies on; log the rest.
- **Runbooks.** Every alert links to steps: check upstream pipelines and recent deployments first, then identify the drift type, then decide between fixing the data, recalibrating, retraining with recent labelled data, or rolling back.

Retraining is not always the answer. If an upstream bug caused the shift, retraining teaches the model the bug.`,
        check: { q: 'True outcomes arrive 90 days after each prediction. Which signals can warn you in the first week after a change?', options: ['Only the final AUC, once outcomes arrive', 'Input drift, data quality and prediction drift', 'Training loss of the model on its original data', 'Nothing at all until the outcomes on day 90'], answer: 1, why: 'Distribution-based signals are available immediately and act as early warnings until labels arrive.' } },

      { h: 'Pitfalls, and where drift bites in industry', md: `**Pitfalls.**

- Recomputing bin edges on each production window. The edges must come from the baseline and stay fixed.
- Treating PSI thresholds as laws. They are conventions; calibrate them on your own history, for example by computing PSI between past weeks where nothing went wrong.
- Trusting KS p-values at large n. Alert on effect size.
- Monitoring only the aggregate. A segment can break completely while the total looks stable.
- Assuming no input drift means no problem. Concept drift can leave P(X) unchanged; only labels or outcome monitoring reveal it.
- Retraining automatically on every alert without checking for upstream errors.

**Where it bites.** In **medicine**, models meet new scanners, new lab assays, new coding practices, newly merged hospitals and changing patient mix. Imaging models are known to be sensitive to the acquisition device, and a well-performing model at one site can underperform at another. Clinical model monitoring therefore usually runs per site and per device. In **business**, fraud is adversarial, so concept drift is the norm: fraudsters adapt to whatever the model catches. Demand and pricing models see shifts from promotions, holidays and macroeconomic changes. Credit-scoring teams have long tracked population stability for exactly these reasons, which is where PSI comes from.` },
    ],
    caseStudy: { title: 'A merged hospital, one lab unit, and a stable-looking dashboard', domain: 'medicine', md: `A hospital network runs a model that flags patients at risk of acute kidney injury within 48 hours. Serum creatinine is its most important feature, and every site reports it in µmol/L. The monitoring job computes PSI for creatinine daily with 10 quantile bins from the training data.

The network acquires a hospital that contributes about **12%** of daily admissions. Its lab reports creatinine in **mg/dL**. One mg/dL equals **88.4 µmol/L**, so a normal value of 1.0 mg/dL arrives as "1.0", which the model reads as an implausibly low 1.0 µmol/L. Every one of these values falls below the lowest training bin edge.

**What the aggregate dashboard showed.** Baseline shares are 0.10 in every bin. In production the other sites still contribute 88% of rows spread evenly, so each bin gets 0.88 × 0.10 = 0.088, except bin 1, which also receives all of the new site: 0.088 + 0.12 = 0.208. PSI = (0.208 − 0.10) ln(2.08) + 9 × (0.088 − 0.10) ln(0.88) = 0.0791 + 0.0138 = **0.093**. Just under 0.1: "stable".

**What per-site monitoring would have shown.** For the new site alone, bin 1 holds 100% of values and the others hold none (replaced by 1e-6). PSI = 0.9 ln(10) + 9 × (1e-6 − 0.1) ln(1e-5), about **12.4**. The KS statistic for the site is **1.0**: the distributions do not overlap. Even the aggregate KS statistic was 0.12, which with thousands of rows a day is far from noise.

**Impact.** Low creatinine reads as healthy kidneys, so the model's flag rate at the new site fell to near zero while the rest of the network stayed normal. Clinicians at the new site noticed after about three weeks that the alert never fired.

**Fixes.**

1. Unit conversion at ingestion, keyed on the lab system, with a schema rule: creatinine must lie between 10 and 2,000 µmol/L, otherwise the row is quarantined and counted.
2. Drift monitoring per site and per lab system, not only network-wide.
3. A prediction-drift check: alert if any site's daily flag rate leaves the range seen over the previous 90 days.
4. No retraining. The world had not changed, the encoding had. Retraining on mixed units would have taught the model that a creatinine of 1.0 is common and normal.` },
    mistakes: [
      'Building PSI bins from production data or re-fitting them each window. Fix the edges from the baseline, with open-ended outer bins.',
      'Forgetting the zero guard. An empty bin makes ln(p/q) infinite; clip shares to a small epsilon such as 1e-6.',
      'Reading a tiny KS p-value at large n as an emergency. Look at D or PSI and agreed thresholds; significance is not importance.',
      'Monitoring only the network-wide aggregate. Segment by site, device, channel or region where pipelines differ.',
      'Retraining automatically on drift without checking for upstream errors first. Fix broken pipelines; retrain for real changes in the world.',
      'Relying on input drift alone. Add prediction drift now and true performance when labels arrive, since concept drift can hide behind unchanged inputs.',
    ],
    interview: [
      { q: 'Explain the difference between data drift and concept drift, with an example of each.', a: 'Data or covariate drift is a change in P(X), the input distribution, with the input-to-output relationship unchanged: for example a campaign brings in younger customers. Concept drift is a change in P(Y|X): the same inputs now lead to different outcomes, such as a transaction pattern that becomes a fraud technique. Concept drift needs new labels to detect reliably and to fix, because input monitoring can look normal.' },
      { q: 'How do you compute PSI and what are its pitfalls?', a: 'Bin the feature using baseline quantiles, compute the share of baseline and current data per bin, and sum (p − q) ln(p/q). Pitfalls: empty bins need an epsilon; edges must stay fixed; values outside the training range need open-ended outer bins; it has a small positive bias at small sample sizes; and the 0.1 and 0.25 thresholds are conventions to be calibrated on your own data.' },
      { q: 'Your KS test flags drift on 40 of 60 features every day. What is going on and what do you change?', a: 'Probably large windows: at hundreds of thousands of rows, trivial differences become significant, so p-values are useless as alerts. I would alert on effect size (D or PSI) with calibrated thresholds, restrict alerts to the most important features, and check whether some of the drift is a real seasonal pattern that needs a better baseline, such as the same week last year.' },
      { q: 'Labels arrive six months late. How do you monitor the model?', a: 'Use early proxies: data quality, input drift on important features, and prediction drift, including the share of cases above the threshold. Where possible get faster partial labels, such as early-default indicators or a sample reviewed by experts. When the real labels arrive, compute performance by cohort and compare with the proxies, so you learn which proxies actually predicted degradation.' },
      { q: 'An alert fires on a key feature. Walk through your response.', a: 'First check for upstream causes: recent pipeline or schema changes, unit changes, deployments, null rate spikes, a single segment responsible. If it is a bug, fix the pipeline and backfill. If it is a real change in the world, assess impact through prediction drift and any available labels, then decide between recalibrating, retraining on recent labelled data, or adjusting thresholds, and validate before redeploying. Record the incident and tune the alert if it was noise.' },
    ],
    keyPoints: [
      'Models fail silently: shifted inputs still produce plausible numbers with a 200 status.',
      'Covariate drift changes P(X), concept drift changes P(Y|X), label drift changes P(Y); upstream bugs look like drift but need pipeline fixes.',
      'PSI = Σ (p − q) ln(p/q) over fixed baseline-quantile bins with a zero guard; below 0.1 stable, above 0.25 major, by convention.',
      'KS D is the largest gap between empirical CDFs; at large n its p-value flags trivial changes, so alert on effect size.',
      'Monitor six layers: service health, data quality, input drift, prediction drift, performance when labels arrive, business outcome.',
      'Segment monitoring by site, device or channel; aggregates can hide a complete breakdown.',
    ],
    quiz: [
      { q: 'Fraudsters adopt a new technique. Transactions look statistically similar to before, but the share that are fraudulent among them rises. What has drifted?', options: ['P(X) only: the inputs', 'P(Y | X): concept drift', 'Nothing has drifted yet', 'The schema of the table'], answer: 1, why: 'The same inputs now have a different relationship to the label; input monitoring may not notice.' },
      { q: 'Why must PSI bin edges come from the baseline and stay fixed?', options: ['Fixed edges make PSI fast enough to run on every batch of data', 'New edges from production data rebalance the bins and hide the shift', 'numpy needs the same bin edges for every histogram it computes', 'Fixed edges keep PSI from turning negative whenever the data shifts a lot'], answer: 1, why: 'Quantile bins on the current data would make every bin about 1/k again, so PSI would be near zero no matter what changed.' },
      { q: 'A production value is larger than every training value. Where should it go in PSI binning?', options: ['It should be dropped as an outlier', 'Into the top bin, which is open-ended', 'Into a new bin added for the new value', 'Nowhere: it makes the PSI calculation fail'], answer: 1, why: 'Open-ended outer bins ensure out-of-range values are counted, often exactly where drift shows up.' },
      { q: 'Two samples with no overlap at all have a KS statistic of…', options: ['0', '0.5', '1', 'It depends on the sample sizes only'], answer: 2, why: 'At a point between the samples one CDF is 1 and the other is 0.' },
      { q: 'Which signal is usually available first after a model starts seeing a new population?', options: ['Final AUC on the new population', 'Prediction distribution and flag rate', 'Business KPIs at the end of the quarter', 'Metrics from a retrained model version'], answer: 1, why: 'Prediction drift is visible as soon as predictions are made.' },
      { q: 'In the case study, why did the network-wide PSI look stable?', options: ['PSI cannot detect a change of units, only changes in shape', 'The site was 12% of rows, which diluted the shift to 0.093', 'The bins were set up wrongly, so every change looked smaller', 'Creatinine is unimportant, so the model gives it little weight'], answer: 1, why: 'Aggregates dilute segment failures; the site-level PSI was about 12.4.' },
      { q: 'A drift alert is traced to a column that started arriving in different units. What is the right fix?', options: ['Retrain the model on the new data so it learns the new units', 'Fix the conversion, add a range check, and backfill the data', 'Raise the PSI threshold so the alert stops firing for this column', 'Ignore it, because the patients are the same and so is the risk'], answer: 1, why: 'The world did not change; the encoding did. Retraining would learn the bug.' },
      { q: 'PSI between two consecutive quiet weeks is consistently around 0.03. What does that tell you?', options: ['There is constant drift, so the model needs retraining every week', 'It is the noise floor here; set alert thresholds well above it', 'PSI is broken, because two quiet weeks should give exactly zero', 'The model is overfit, which shows up as a small steady PSI value'], answer: 1, why: 'PSI has positive bias from sampling noise; historical quiet periods calibrate what "normal" looks like.' },
    ],
    practice: { type: 'code', prompt: `Build the core of a drift monitor in numpy (no scipy needed).

1. **quantile_edges(baseline, bins=10)**: return the bins + 1 quantiles of the baseline at 0, 1/bins, …, 1 (use np.quantile and np.linspace).
2. **bin_shares(x, edges)**: return a numpy array of length len(edges) − 1 with the share of x in each bin. Use only the **inner** edges for np.digitize so that values below the first edge go to bin 0 and values above the last edge go to the last bin.
3. **psi(baseline, current, bins=10)**: edges from the baseline, shares for both, clip shares to at least **1e-6**, return Σ (p − q) ln(p / q) as a float.
4. **ks_statistic(a, b)**: the two-sample KS statistic, the largest absolute gap between the two empirical CDFs evaluated at every observed value. Hint: sort both and use np.searchsorted(..., side="right").
5. **drift_status(baseline, current, bins=10)**: "stable" if PSI < 0.1, "moderate" if PSI < 0.25, otherwise "major".`,
      starter: `import numpy as np

EPS = 1e-6

def quantile_edges(baseline, bins=10):
    pass

def bin_shares(x, edges):
    pass

def psi(baseline, current, bins=10):
    pass

def ks_statistic(a, b):
    pass

def drift_status(baseline, current, bins=10):
    pass
`,
      tests: `import numpy as np
assert abs(ks_statistic([1, 2, 3, 4], [3, 4, 5, 6]) - 0.5) < 1e-12
assert ks_statistic([1, 2, 3], [1, 2, 3]) == 0.0
assert abs(ks_statistic([0, 0, 1], [1, 1, 1]) - 2/3) < 1e-12
assert ks_statistic([1, 2], [10, 20, 30]) == 1.0
r = np.random.default_rng(1)
for _ in range(5):
    a = r.integers(0, 6, 15).astype(float); b = r.integers(1, 8, 11).astype(float)
    pts = np.concatenate([a, b])
    brute = max(abs((a <= t).mean() - (b <= t).mean()) for t in pts)
    assert abs(ks_statistic(a, b) - brute) < 1e-12, (ks_statistic(a, b), brute)

e = quantile_edges(np.arange(1, 101), bins=4)
assert len(e) == 5 and abs(e[0] - 1) < 1e-9 and abs(e[-1] - 100) < 1e-9, e
s = bin_shares(np.arange(1, 101), e)
assert len(s) == 4 and np.allclose(s, [0.25, 0.25, 0.25, 0.25]), s
s = bin_shares([-1000, 1000], e)
assert np.allclose(s, [0.5, 0, 0, 0.5]), s

rng = np.random.default_rng(42)
base = rng.normal(50, 10, 5000)
same = rng.normal(50, 10, 5000)
small = rng.normal(52, 10, 5000)
big = rng.normal(60, 10, 5000)
assert abs(psi(base, base)) < 1e-9
v0, v1, v2 = psi(base, same), psi(base, small), psi(base, big)
assert isinstance(v0, float)
assert v0 < 0.02, v0
assert v0 < v1 < v2, (v0, v1, v2)
assert v2 > 0.25, v2
assert psi(base, np.full(100, 500.0)) > 5
assert drift_status(base, same) == "stable"
assert drift_status(base, big) == "major"
assert drift_status(base, rng.normal(54, 10, 5000)) == "moderate"
print('All tests passed!')
` },
    reading: [
      { title: 'Dataset Shift in Machine Learning', by: 'J. Quiñonero-Candela, M. Sugiyama, A. Schwaighofer, N. Lawrence (eds.), MIT Press, 2009', note: 'The standard reference on covariate shift, prior shift and related settings.' },
      { title: 'Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift', by: 'S. Rabanser, S. Günnemann, Z. Lipton (NeurIPS 2019)', note: 'Compares shift detectors, including univariate KS tests on model outputs and representations.' },
      { title: 'A Survey on Concept Drift Adaptation', by: 'J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, A. Bouchachia (ACM Computing Surveys, 2014)', note: 'Taxonomy of drift types and strategies for detecting and adapting to them.' },
    ],
  },

  'mle-1-4': {
    minutes: 50,
    objectives: [
      'Use git for ML projects: what to commit, what to ignore, and how to tag a model release',
      'Pin an environment with a lockfile and a container image so a run can be repeated months later',
      'Version datasets and model files by content hash, including with DVC',
      'Control randomness with explicit seeded generators and know where determinism still breaks',
      'Compute a canonical configuration hash and a run ID that identifies code, data and config together',
    ],
    prerequisites: ['mle-1-1', 'mle-1-2'],
    sections: [
      { h: 'Why reproducibility is an engineering problem', md: `Six months after launch, someone asks you to explain a prediction, retrain with one more feature, or prove to an auditor that the deployed model is the one that was validated. Each request starts with the same step: rebuild the model exactly as it was. If you cannot, every later answer is a guess.

Recall the definition from the first lesson: a model is M = T(c, d, θ, e, s), a function of **code**, **data**, **configuration**, **environment** and **seed**. Reproducibility means each of those five is recorded in a form you can restore:

- code by a **git commit**,
- data by a **content hash** or immutable snapshot,
- configuration by a **config file** in git and a **hash** of its canonical form,
- environment by a **lockfile** and ideally a **container image**,
- randomness by **explicit seeds** passed to every random generator.

Researchers distinguish several strengths of the idea. **Repeatability** means the same person reruns the same pipeline and gets the same result. **Reproducibility** means someone else does, from your recorded artefacts. **Replicability** means an independent implementation on new data reaches the same conclusion. Production engineering mostly needs the first two, and needs them to be cheap: one command, not a week of archaeology.

Bit-for-bit identical results are the goal on CPU for classical models and are usually achievable. On GPUs some operations are non-deterministic by default, so for deep learning you may settle for "the same within a small tolerance" and document that tolerance.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
<defs><marker id="a14" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="20" y="20" width="200" height="40" rx="8" fill="var(--fig-soft)"/><text x="120" y="45" text-anchor="middle" fill="currentColor" stroke="none">code: git commit 9f1c2e7</text>
<rect x="20" y="75" width="200" height="40" rx="8" fill="var(--fig-soft)"/><text x="120" y="100" text-anchor="middle" fill="currentColor" stroke="none">data: sha256 of snapshot</text>
<rect x="20" y="130" width="200" height="40" rx="8" fill="var(--fig-soft)"/><text x="120" y="155" text-anchor="middle" fill="currentColor" stroke="none">config: canonical hash</text>
<rect x="20" y="185" width="200" height="40" rx="8" fill="var(--fig-soft)"/><text x="120" y="210" text-anchor="middle" fill="currentColor" stroke="none">environment: lockfile, image</text>
<rect x="20" y="240" width="200" height="40" rx="8" fill="var(--fig-soft)"/><text x="120" y="265" text-anchor="middle" fill="currentColor" stroke="none">seed: 42</text>
<rect x="300" y="115" width="130" height="60" rx="10" fill="var(--fig-accent)"/><text x="365" y="141" text-anchor="middle" fill="#fff" stroke="none">training run</text><text x="365" y="160" text-anchor="middle" fill="#fff" stroke="none">T( c, d, θ, e, s )</text>
<line x1="220" y1="40" x2="298" y2="125" marker-end="url(#a14)"/><line x1="220" y1="95" x2="298" y2="135" marker-end="url(#a14)"/><line x1="220" y1="150" x2="298" y2="145" marker-end="url(#a14)"/><line x1="220" y1="205" x2="298" y2="155" marker-end="url(#a14)"/><line x1="220" y1="260" x2="298" y2="165" marker-end="url(#a14)"/>
<line x1="430" y1="145" x2="478" y2="145" marker-end="url(#a14)"/>
<rect x="480" y="95" width="145" height="100" rx="10" fill="var(--fig-accent-2)"/><text x="552" y="122" text-anchor="middle" fill="currentColor" stroke="none">model artefact</text><text x="552" y="145" text-anchor="middle" fill="currentColor" stroke="none">+ metadata.json</text><text x="552" y="168" text-anchor="middle" fill="currentColor" stroke="none">run_id = hash(c, d, θ)</text>
</svg>`, caption: 'The five inputs of a training run. Each is recorded in a restorable form, and a run ID derived from code, data and config labels the resulting artefact.' } },

      { h: 'Git for ML projects', md: `Git records snapshots of your code with a full history. For ML the key decisions are what goes **in** git and what stays **out**.

**In git:** source code, tests, configuration files, the lockfile, the Dockerfile, small reference files (schemas, label maps), and small pointer files that identify large data (more on that below).

**Out of git:** raw and processed data, model binaries, notebooks' large outputs, virtual environments, and above all **secrets** (API keys, database passwords). Git never forgets: a secret committed once stays in history even after you delete the file, and must be treated as leaked and rotated.

A typical .gitignore for an ML repo:

~~~text
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
# data/raw/ is tracked by DVC, which writes its own .gitignore there
# (a comment must sit on its own line: text after a pattern becomes part of it)
data/processed/
models/*.joblib
mlruns/
.env
~~~

The daily workflow: branch, commit small logical changes with clear messages, open a pull request for review, merge. When a model goes to production, **tag** the commit that produced it so it can always be found.

~~~bash
git switch -c feature/add-lead-time
git add src/heart_risk/features.py tests/test_features.py
git commit -m "Add lead_time_days feature with unit tests"
git push -u origin feature/add-lead-time
# after review and merge:
git switch main && git pull
git tag -a model-v1.4.0 -m "Readmission model v1.4.0, AUC 0.791 on 2026-11 holdout"
git push origin model-v1.4.0
git rev-parse HEAD            # the commit hash to record in metadata
git status --porcelain        # empty output means no uncommitted changes
~~~

The last command matters. A commit hash only identifies your code if the working tree is clean. A training script should refuse to produce a release model, or at least mark the run as "dirty", if there are uncommitted changes, because then the recorded commit is not the code that actually ran.

Notebooks are awkward in git because they store outputs and execution counts as JSON, which makes diffs noisy. Clear outputs before committing, or keep important logic in .py modules (as in the previous lesson) and treat notebooks as disposable reports.`,
        check: { q: 'You accidentally committed a database password and then deleted the file in the next commit. What should you do?', options: ['Nothing, because the file no longer exists in the latest commit', 'Treat it as leaked: rotate it, then clean the history if needed', 'Rename the repository so the old commit links stop working', 'Add the file to .gitignore so it cannot be committed again'], answer: 1, why: 'Git history keeps every committed version. Deleting the file later does not remove the secret from earlier commits.' } },

      { h: 'Environments: from requirements to lockfiles to images', md: `The same code can behave differently under different library versions. Defaults change, bugs are fixed, numerical routines are rewritten. A pickled scikit-learn model is not guaranteed to load correctly in a different scikit-learn version, and the library warns about this.

There are three levels of pinning, each stronger than the last.

**1. Direct dependencies with exact versions.** A requirements.txt listing what you import, with == pins. Better than nothing, but the libraries **your** libraries depend on (transitive dependencies) can still float.

**2. A lockfile.** You write the loose list of direct dependencies by hand, and a tool resolves the full tree and writes every package, transitive ones included, with an exact version and optionally a hash of the downloaded file.

~~~text
# requirements.in : what you actually depend on
fastapi
scikit-learn>=1.5
pandas
~~~

~~~bash
python -m venv .venv && source .venv/bin/activate
pip install pip-tools
pip-compile --generate-hashes requirements.in -o requirements.txt
pip install --require-hashes -r requirements.txt
# or with uv:
uv pip compile requirements.in -o requirements.txt
~~~

The generated requirements.txt is committed. With hashes, pip refuses to install a file whose contents differ from what was locked, which protects you from both accidental changes and tampered packages. Poetry, uv projects and conda-lock offer the same idea with their own file formats.

**3. A container image.** The lockfile pins Python packages, but not Python itself, system libraries or the operating system. A Docker image built from a pinned base image and the lockfile captures all of it. Base image tags such as python:3.12-slim are updated over time; for strict reproducibility, reference the base image by its digest (the form python:3.12-slim@sha256 followed by the digest), and record the digest of the image you built in the run metadata.

Which level you need depends on stakes. A personal experiment needs a lockfile. A model making credit or clinical decisions should be trained and served from recorded images.`,
        check: { q: 'Your requirements.txt pins pandas==2.2.3 but a rerun months later behaves differently. Which explanation fits best?', options: ['pandas published new code under the same version number 2.2.3', 'An unpinned dependency such as numpy resolved to a newer version', 'git lost part of requirements.txt when the repository was cloned', 'Python versions are always identical, so the data must have changed'], answer: 1, why: 'Pinning only direct dependencies lets transitive ones float. A full lockfile pins the entire tree.' } },

      { h: 'Versioning data and models', md: `Git is designed for text files of moderate size. A 20 GB training table or a 2 GB model checkpoint does not belong in it. You still need to version them, and the standard trick is a **content hash**.

A cryptographic hash such as SHA-256 maps any file to a 64-character hexadecimal fingerprint. Change one byte and the fingerprint changes completely. So "the data" can be identified by its hash, stored in a few bytes in git, while the bytes themselves live in object storage.

**DVC** (Data Version Control) automates this pattern on top of git:

~~~bash
pip install dvc
dvc init                                   # inside an existing git repo
dvc add data/raw/admissions.parquet        # hashes the file, writes admissions.parquet.dvc
git add data/raw/admissions.parquet.dvc data/raw/.gitignore
git commit -m "Track admissions snapshot 2026-11-30"
dvc remote add -d storage s3://example-bucket/dvc-store
dvc push                                   # upload the data to the remote
# later, on another machine or an old commit:
git checkout model-v1.4.0
dvc pull                                   # fetch exactly the data that commit points to
~~~

The small .dvc file contains the hash and size of the data. Checking out an old commit and running dvc pull restores the data that went with that code. The same works for model files.

Alternatives follow the same principle: lakehouse table formats such as Delta Lake and Apache Iceberg let you query a table "as of" a version or timestamp, and many teams simply write immutable, dated snapshots (never overwritten) and record the snapshot path plus its hash.

For **models**, the registry from the first lesson plays this role: every registered version stores the artefact, its hash and its lineage. Never overwrite a file called model_final.pkl. Each artefact gets a new, unique name or version, and the old ones stay available for rollback and audit.`,
      },

      { h: 'Randomness: seeds, generators and their limits', md: `Training uses randomness in many places: the train/test split, cross-validation folds, bootstrap samples in random forests, weight initialisation, data shuffling and dropout. If any of these draws different numbers, the model differs.

**Worked example.** Ten rows, indices 0 to 9, and you want a 30% test set. With a numpy generator seeded at 42:

~~~python
import numpy as np
rng = np.random.default_rng(42)
print(rng.permutation(10))          # [5 6 0 7 3 2 4 9 1 8]
~~~

Take the first 3 positions of the permutation as test: rows **5, 6 and 0**. Train is the other seven: 1, 2, 3, 4, 7, 8, 9. Create a new generator with seed 42 and you get exactly the same permutation, every time, on every machine with the same numpy version. Seed 7 gives a different permutation, [8 0 7 1 3 6 2 4 5 9], so the test set becomes rows 8, 0 and 7.

**Prefer explicit generators to global state.** np.random.seed(42) sets one hidden global generator that every library call shares. If some other function draws a random number before your split, your split changes, even with the seed set. A generator object created with np.random.default_rng(seed) and passed explicitly is isolated from everything else. In scikit-learn, pass random_state=seed to every estimator and splitter that accepts it.

A seeding helper for a typical project:

~~~python
import os, random
import numpy as np

def set_seeds(seed):
    random.seed(seed)                 # Python's random module
    np.random.seed(seed)              # legacy global numpy state used by some libraries
    os.environ["PYTHONHASHSEED"] = str(seed)  # only affects subprocesses started after this
    return np.random.default_rng(seed)        # use this generator explicitly in your code

# PyTorch, if used:
# torch.manual_seed(seed)
# torch.use_deterministic_algorithms(True)
# torch.backends.cudnn.benchmark = False
~~~

**Where determinism still breaks.**

- **Parallel reductions**: floating-point addition is not associative, (a + b) + c can differ from a + (b + c) in the last bits, so summing in a different order across threads or GPU blocks changes results slightly.
- **GPU kernels**: some are non-deterministic by default for speed. PyTorch's deterministic mode makes them deterministic or raises an error for those that cannot be.
- **Python's hash randomisation**: the built-in hash() of a string differs between processes unless PYTHONHASHSEED is fixed, so iterating over a set of strings can change order between runs.
- **Data order**: a SQL query without ORDER BY may return rows in a different order next time.

One more point that is easy to miss: a single seed gives you one sample of model quality, not the model's quality. Report results across several seeds when comparing models; if two models differ by less than the seed-to-seed spread, the difference is not real.`,
        check: { q: 'Your split uses np.random.seed(0) followed by np.random.permutation(n). A colleague adds a call to a function that draws one random number before the split. What happens?', options: ['Nothing changes, because the seed was set before both calls', 'The split changes: both draws share the global generator', 'numpy raises an error about the seed being used twice', 'Only the size of the test set changes, not its rows'], answer: 1, why: 'The global generator advanced by one draw. An explicit rng = np.random.default_rng(0) used only for the split is immune.' } },

      { h: 'Config hashing and run IDs', md: `You will run many experiments. Each needs a short, stable identifier, and two runs with identical inputs should get the same one. Hashing the configuration gives you that, provided you hash a **canonical** representation.

A Python dict has no canonical text form. {"C": 1.0, "seed": 42} and {"seed": 42, "C": 1.0} are equal dicts but different strings. Python's own hash() is no help either: for strings it is randomised per process. The fix is to serialise to JSON with **sorted keys** and **fixed separators**, then apply SHA-256.

**Worked example.** The configuration

~~~text
{"model": "logreg", "C": 1.0, "seed": 42, "features": ["age", "bp"]}
~~~

serialised with sort_keys=True and separators (",", ":") becomes

~~~text
{"C":1.0,"features":["age","bp"],"model":"logreg","seed":42}
~~~

Its SHA-256 digest begins **e62ccf6766cd**. Write the dict in any key order and you get the same 12 characters. Change C to 0.5 and the hash becomes **aaff804807d8**.

~~~python
import hashlib, json

def config_hash(cfg):
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

def run_id(cfg, data_sha256, git_commit):
    return config_hash({"config": cfg, "data": data_sha256, "code": git_commit})
~~~

Twelve hex characters give 16 to the power 12, about 2.8 × 10¹⁴ possible values, which is plenty to avoid accidental collisions among a team's runs; keep the full digest in metadata if you want certainty.

Notice what canonicalisation does **not** fix. Lists keep their order, which is right, because feature order can matter to a model. 1 and 1.0 serialise differently ("1" versus "1.0"), so load configs from one source (a YAML or JSON file) rather than typing values in different ways. And floats like 0.1 + 0.2 serialise as 0.30000000000000004, which will not match a hand-typed 0.3.

The **run ID** combines the config hash with the data hash and the git commit. It answers "has exactly this been run before?", which lets a pipeline skip duplicate work and lets anyone find the artefact for a given combination. Experiment trackers such as MLflow, covered in the next level, store all of this for you; the idea underneath is this function.`,
        check: { q: 'Two teammates hash the same configuration with hashlib.sha256(str(cfg).encode()) and get different results. The most likely reason?', options: ['SHA-256 adds random salt, so every hash of the same text differs', 'Their dicts had a different key order, so str() gave other text', 'One of them used Python 3.12, which changed how sha256 works', 'The configs were too long for sha256, so the hashes were cut off'], answer: 1, why: 'str() follows insertion order. Canonical JSON with sorted keys removes that difference.' } },

      { h: 'Pitfalls, and where reproducibility is required', md: `**Pitfalls.**

- Recording the commit hash with uncommitted changes in the working tree. Check git status and refuse or flag dirty runs.
- Overwriting data in place ("the latest extract"). Snapshot and hash instead.
- Pinning direct dependencies only. Lock the full tree.
- Setting the global numpy seed and assuming everything is covered. Pass explicit generators or random_state everywhere.
- Hashing str(dict) or using Python's hash(). Use canonical JSON and SHA-256.
- Comparing two models on one seed each. Look at the spread across seeds.

**Where it is required.** In **finance**, model risk management guidance for banks (in the US, the interagency guidance issued in April 2026 as Federal Reserve letter SR 26-2, which replaced the long-standing SR 11-7) expects models to be documented and independently validated, which in practice means a validator must be able to rebuild and test the model. In **medicine**, a clinical prediction model used in care is subject to governance review, and published clinical models are expected to be described well enough to be evaluated by others; internally, a hospital must be able to show which model version produced a given patient's score. In **business** more broadly, reproducibility is what makes debugging possible: when a forecast is suddenly wrong, the first question is what changed, and only recorded code, data, config, environment and seed can answer it.` },
    ],
    caseStudy: { title: 'Reproducing a credit decision from 14 months ago', domain: 'business', md: `A consumer lender scores about 250,000 loan applications a year with a gradient-boosted model. A customer disputes a rejection from 14 months earlier, and the regulator's complaint process requires the lender to show how the decision was made.

**First attempt.** The team knew the model version from the decision log: v3.2. The model file still existed on a shared drive, but the training code had changed, and nobody could say which data extract had been used. They loaded the model file in today's environment. scikit-learn printed a warning that the model had been pickled with an older version. They rescored the archived application: score 0.481 against a cut-off of 0.50, an approval, whereas the decision log said 0.512, a rejection. They could not tell whether the original decision, or today's rescoring, was wrong.

**What the investigation found.** To estimate the scale, they rescored all 21,400 applications from that month. **3.1%** had scores differing from the logged score by more than 0.01, and **0.6%** (about 130 applications) flipped across the cut-off. The cause was a combination: a newer numpy and scikit-learn in today's environment, and one feature (debt-to-income) whose computation had been corrected in the code since v3.2.

**What they changed.**

1. Every training run records git commit, a clean-tree check, the data snapshot hash, the config hash and the container image digest in metadata.json, and the registry refuses models without these fields.
2. Training data snapshots are immutable and tracked with DVC; extracts are never overwritten.
3. Serving images are built from the same lockfile as training and kept for the lifetime of any model plus the record-retention period.
4. A quarterly **reproduction test** checks out one production model's tag, pulls its data and image, retrains, and asserts that predictions on a fixed set of 5,000 applications match the registered model within 1e-9.

**Result.** A year later a similar dispute took under an hour: check out the tag, pull the image and data, rescore. The score matched the decision log to every printed digit. The reproduction test has also caught two problems before audits did: a deleted data snapshot and a base image that had been rebuilt under the same tag.` },
    mistakes: [
      'Committing data, model binaries or secrets to git. Use .gitignore, DVC or object storage for large files, and a secrets manager for credentials.',
      'Recording a commit hash for a dirty working tree. Check git status --porcelain and mark or reject dirty runs.',
      'Pinning only direct dependencies. Generate a lockfile that pins the full tree, ideally with hashes, and build images from it.',
      'Relying on np.random.seed alone. Create explicit generators with np.random.default_rng(seed) and pass random_state to every scikit-learn object.',
      'Hashing configs with str() or hash(). Use json.dumps(sort_keys=True, separators=(",", ":")) and SHA-256.',
      'Overwriting "latest" data files and model_final.pkl. Make snapshots and artefacts immutable and uniquely named.',
    ],
    interview: [
      { q: 'What do you need to reproduce a trained model exactly?', a: 'The code version (a git commit with a clean tree), the exact data (an immutable snapshot or content hash), the configuration, the environment (a full lockfile and ideally a container image digest), and all random seeds. I record all of them in metadata stored with the model and in the registry, and I test reproduction periodically rather than assuming it works.' },
      { q: 'How do you version large datasets?', a: 'Not in git directly. I store the data in object storage or a versioned table format and keep a small pointer in git: a DVC file with the content hash, or a snapshot path plus SHA-256. Checking out an old commit and pulling then restores the matching data. Snapshots are immutable; new data means a new version.' },
      { q: 'Your deep learning model gives slightly different results each run on GPU even with fixed seeds. Why, and what can you do?', a: 'Some GPU kernels are non-deterministic for speed, and floating-point sums in a different order give slightly different results. In PyTorch I can enable deterministic algorithms and turn off cuDNN benchmarking, at some speed cost. If exact determinism is not required, I document a tolerance and compare models across several seeds rather than chasing bitwise identity.' },
      { q: 'What is the difference between requirements.txt and a lockfile?', a: 'A hand-written requirements file usually lists direct dependencies, sometimes loosely pinned. A lockfile is generated by a resolver and pins every package in the dependency tree, including transitive ones, to exact versions, often with file hashes. The lockfile makes two installs months apart identical; the loose file does not.' },
      { q: 'How would you give each experiment a stable ID?', a: 'Hash a canonical form of the inputs: serialise the config as JSON with sorted keys and fixed separators, combine it with the data hash and git commit, and take SHA-256. The same inputs always give the same ID, so duplicates can be skipped and any artefact traced. I avoid Python hash() because it is randomised per process for strings.' },
    ],
    keyPoints: [
      'Record all five inputs of a run: code commit, data hash, config, environment and seed.',
      'Git holds code, configs, lockfiles and small pointers; data, models and secrets stay out.',
      'Lockfiles pin the full dependency tree; container images by digest pin the rest of the environment.',
      'Version data and models by content hash, with immutable snapshots (DVC or versioned tables).',
      'Use explicit seeded generators rather than global state, and expect small GPU and parallel non-determinism.',
      'Canonical JSON plus SHA-256 gives stable config hashes and run IDs; str() and hash() do not.',
    ],
    quiz: [
      { q: 'Which belongs in git for an ML project?', options: ['The 20 GB training table, compressed', 'The lockfile and a DVC pointer file', 'The .env file with database secrets', 'The .venv folder with all packages'], answer: 1, why: 'Small text artefacts that describe how to restore the environment and data go in git; the large or secret things do not.' },
      { q: 'What does running git status --porcelain before training protect against?', options: ['Merge conflicts when two people train at the same time', 'Logging a commit hash that does not match the code that ran', 'Slow training caused by large untracked files in the working tree', 'Data drift between the training and the serving data'], answer: 1, why: 'Uncommitted changes mean the commit hash is not the full story; a clean tree makes it exact.' },
      { q: 'Why can a base image tag such as python:3.12-slim break reproducibility?', options: ['Tags are assigned randomly by Docker Hub on each pull', 'A tag is rebuilt over time; a digest names one exact image', 'Docker does not allow version numbers in image tags', 'Slim images do not include Python itself, only the C runtime'], answer: 1, why: 'Tags are movable pointers; digests are content addresses.' },
      { q: 'With rng = np.random.default_rng(42), rng.permutation(10) is [5 6 0 7 3 2 4 9 1 8]. Taking the first 2 positions as the test set gives which rows?', options: ['0 and 1', '5 and 6', '8 and 9', '5 and 8'], answer: 1, why: 'The first two entries of the permutation are 5 and 6.' },
      { q: 'Which change alters the canonical config hash?', options: ['Writing the same keys in a different order in the config file', 'Changing the feature list from ["age", "bp"] to ["bp", "age"]', 'Adding spaces and line breaks inside the Python dict literal', 'Running the same config again on a different machine or OS'], answer: 1, why: 'Keys are sorted, but list order is preserved, and feature order can matter.' },
      { q: 'Model A beats model B by 0.003 AUC with seed 42. Across five seeds each, AUC varies by about ±0.006. What should you conclude?', options: ['A is better, because it won when both used the same seed', 'The gap is within seed noise; it is not established', 'B is better, because A was simply lucky with seed 42', 'Seeds do not matter for AUC, so A is simply better'], answer: 1, why: 'A gap smaller than the spread across seeds is not evidence of a real difference.' },
      { q: 'DVC stores what in git for a tracked dataset?', options: ['The full dataset, compressed with gzip', 'A small file with the data hash and metadata', 'Nothing at all: DVC works completely outside git', 'A copy of the S3 credentials for the data'], answer: 1, why: 'The pointer file links a commit to exact data, which lives in remote storage.' },
    ],
    practice: { type: 'code', prompt: `Write the reproducibility helpers a training pipeline needs.

1. **config_hash(cfg)**: serialise cfg with json.dumps(sort_keys=True, separators=(",", ":")), encode as UTF-8, SHA-256 it, and return the **first 12** hex characters. Key order (including in nested dicts) must not matter; list order must.
2. **split_indices(n, test_frac, seed)**: create a generator with np.random.default_rng(seed), draw a permutation of range(n), take the first round(n × test_frac) positions as test and the rest as train. Return (train, test), each **sorted** as numpy arrays. It must not depend on numpy's global random state.
3. **run_id(cfg, data_sha256, git_commit)**: the config_hash of the dict {"config": cfg, "data": data_sha256, "code": git_commit}.

The worked example in the lesson gives you two checks: the example config hashes to e62ccf6766cd, and split_indices(10, 0.3, 42) puts rows 0, 5 and 6 in the test set.`,
      starter: `import hashlib
import json
import numpy as np

def config_hash(cfg):
    return str(hash(str(cfg)))[:12]

def split_indices(n, test_frac, seed):
    np.random.seed(seed)
    perm = np.random.permutation(n)
    k = int(n * test_frac)
    return perm[k:], perm[:k]

def run_id(cfg, data_sha256, git_commit):
    pass
`,
      tests: `import numpy as np
cfg = {"model": "logreg", "C": 1.0, "seed": 42, "features": ["age", "bp"]}
h = config_hash(cfg)
assert isinstance(h, str) and len(h) == 12 and all(c in "0123456789abcdef" for c in h), h
assert h == "e62ccf6766cd", h
assert config_hash({"features": ["age", "bp"], "seed": 42, "C": 1.0, "model": "logreg"}) == h
assert config_hash(dict(cfg, C=0.5)) != h
assert config_hash(dict(cfg, features=["bp", "age"])) != h
a = {"model": {"name": "gbm", "params": {"depth": 3, "lr": 0.1}}}
b = {"model": {"params": {"lr": 0.1, "depth": 3}, "name": "gbm"}}
assert config_hash(a) == config_hash(b)

tr, te = split_indices(10, 0.3, 42)
assert list(te) == [0, 5, 6], te
assert list(tr) == [1, 2, 3, 4, 7, 8, 9], tr
tr2, te2 = split_indices(1000, 0.2, 7)
assert len(te2) == 200 and len(tr2) == 800
assert len(set(tr2) & set(te2)) == 0 and set(tr2) | set(te2) == set(range(1000))
np.random.seed(0); np.random.random(5)
tr3, te3 = split_indices(1000, 0.2, 7)
assert np.array_equal(te2, te3) and np.array_equal(tr2, tr3)
_, te4 = split_indices(1000, 0.2, 8)
assert not np.array_equal(te2, te4)

r1 = run_id(cfg, "ab12", "9f1c2e7")
assert r1 == run_id(dict(reversed(list(cfg.items()))), "ab12", "9f1c2e7")
assert r1 != run_id(cfg, "ab12", "0000000")
assert r1 != run_id(cfg, "cd34", "9f1c2e7")
assert r1 != config_hash(cfg)
print('All tests passed!')
` },
    reading: [
      { title: 'Pro Git (2nd edition)', by: 'Scott Chacon and Ben Straub (Apress, 2014)', note: 'The standard guide to git, free to read online; chapters 2 and 3 cover daily use and branching.' },
      { title: 'Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)', by: 'J. Pineau et al. (JMLR, 2021)', note: 'Origin of the widely used ML reproducibility checklist.' },
      { title: 'DVC documentation: Get Started', by: 'Iterative (DVC maintainers)', note: 'Data and model versioning with dvc add, push, pull and pipelines.' },
      { title: 'PyTorch documentation: Reproducibility notes', by: 'PyTorch contributors', note: 'Which operations are non-deterministic on GPU and how to control them.' },
    ],
  },
};
