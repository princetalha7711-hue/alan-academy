export default {
  "mle-2-1": {
    minutes: 45,
    objectives: [
      `Describe the MLflow tracking model: experiments, runs, parameters, metrics, tags and artifacts`,
      "Instrument a scikit-learn training script with MLflow and query runs with search_runs",
      "Write a defensible best-run selection rule, including constraints, tie-breaks and noise",
      "Register a model version and promote it with an alias instead of copying files",
      "Build a small in-memory tracker that enforces run status and selects the best run",
    ],
    prerequisites: [
      "mle-1-1",
      "mle-1-4",
    ],
    sections: [
      {
        h: "The question you cannot answer without tracking",
        md: `Three weeks into a project, your manager asks a simple question: "The model with AUC 0.84 you showed on Tuesday, what exactly was it?" You open the notebook. The cell that printed 0.84 has been re-run since. The feature list has changed twice. You think it was the run with regularisation strength C = 1.0, but you also remember trying class weights that afternoon. You are no longer sure.

This is the most common failure in applied machine learning, and it has nothing to do with algorithms. A single project produces dozens to hundreds of training runs. Each run is defined by its code, its data, its parameters and its environment, and it produces numbers and files. If you do not write those down at the moment the run happens, you lose them. Memory and file names such as **model_final_v3_really.pkl** do not scale past a week.

**Experiment tracking** is the discipline of recording, for every run, what went in and what came out, in a place you can search later. In Level 1 you saw that a model version is fully determined by code, data, configuration and environment, and you hashed a config to get a stable run ID. Tracking is the system that stores those facts for every run, together with the metrics that let you compare runs.

A tracker earns its keep in three situations:

- **Comparison.** Which of the 40 runs from yesterday's sweep is best, and by how much?
- **Reproduction.** Rebuild the model that is in production from its recorded inputs.
- **Audit.** Show a reviewer, a regulator or your future self how a deployed model was chosen.

MLflow is the most widely used open-source tool for this. It is not the only one (Weights & Biases, Neptune and the trackers built into cloud platforms do similar jobs), but its concepts transfer to all of them, so this lesson uses it as the reference.`,
      },
      {
        h: "The tracking data model",
        md: `MLflow organises everything into a small hierarchy. Learn these six words and the API becomes obvious.

- **Experiment**: a named folder of related runs, usually one per modelling problem, such as "loan-default". It has an ID and a name.
- **Run**: one execution of your training code. It has a unique run ID, a start and end time, and a **status**: RUNNING, FINISHED, FAILED or KILLED.
- **Parameters**: inputs you chose, logged once per run as key-value pairs: C = 1.0, max_depth = 6, train_rows = 48000. MLflow stores them as strings and does not let you overwrite a parameter with a different value in the same run, which is what you want: inputs should not change halfway.
- **Metrics**: numbers the run produced. A metric can be logged many times with a **step**, so one metric key holds a history, such as validation loss after each epoch. When you look at a run in the UI, the value shown is the latest one logged.
- **Tags**: free-form labels for searching and context: the git commit, the dataset version, the author, "candidate".
- **Artifacts**: files: the serialised model, a confusion-matrix plot, the feature list, a data profile.

Two places store all of this. The **backend store** (a local folder, SQLite, or a database such as PostgreSQL) holds the small structured facts: runs, params, metrics, tags. The **artifact store** (a local folder, or object storage such as S3, Azure Blob or GCS) holds files. A **tracking server** sits in front of both so a team can log to one place over HTTP.

On top of tracking sits the **model registry**: a catalogue of named models, each with numbered **versions**. Every version points back to the run that produced it, so you can always walk from "loan-default version 7, currently in production" to its parameters, metrics, code commit and data.`,
        figure: {
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
<defs><marker id="m21a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="20" y="20" width="200" height="40" rx="8" fill="var(--fig-accent)"/><text x="120" y="45" text-anchor="middle" fill="#fff" stroke="none">Experiment: loan-default</text>
<rect x="20" y="100" width="90" height="36" rx="6" fill="var(--fig-soft)"/><text x="65" y="123" text-anchor="middle" fill="currentColor" stroke="none">Run a1f3</text>
<rect x="130" y="100" width="90" height="36" rx="6" fill="var(--fig-soft)"/><text x="175" y="123" text-anchor="middle" fill="currentColor" stroke="none">Run 9c2e</text>
<line x1="90" y1="60" x2="70" y2="98" marker-end="url(#m21a)"/><line x1="150" y1="60" x2="170" y2="98" marker-end="url(#m21a)"/>
<rect x="20" y="170" width="200" height="110" rx="6"/>
<text x="32" y="192" fill="currentColor" stroke="none">params: C=1.0, class_weight=none</text>
<text x="32" y="214" fill="currentColor" stroke="none">metrics: val_auc (steps 0..9)</text>
<text x="32" y="236" fill="currentColor" stroke="none">tags: git_sha, data_version</text>
<text x="32" y="258" fill="currentColor" stroke="none">artifacts: model/, plots/</text>
<line x1="175" y1="136" x2="175" y2="168" marker-end="url(#m21a)"/>
<rect x="290" y="170" width="150" height="50" rx="6" fill="var(--fig-soft)"/><text x="365" y="191" text-anchor="middle" fill="currentColor" stroke="none">Backend store</text><text x="365" y="209" text-anchor="middle" fill="currentColor" stroke="none">params, metrics, tags</text>
<rect x="290" y="235" width="150" height="50" rx="6" fill="var(--fig-soft)"/><text x="365" y="256" text-anchor="middle" fill="currentColor" stroke="none">Artifact store</text><text x="365" y="274" text-anchor="middle" fill="currentColor" stroke="none">files, models</text>
<line x1="220" y1="210" x2="288" y2="195" marker-end="url(#m21a)"/><line x1="220" y1="250" x2="288" y2="258" marker-end="url(#m21a)"/>
<rect x="470" y="40" width="150" height="120" rx="8" fill="var(--fig-accent-2)"/>
<text x="545" y="64" text-anchor="middle" fill="currentColor" stroke="none">Model registry</text>
<text x="545" y="90" text-anchor="middle" fill="currentColor" stroke="none">loan-default</text>
<text x="545" y="112" text-anchor="middle" fill="currentColor" stroke="none">v6</text>
<text x="545" y="134" text-anchor="middle" fill="currentColor" stroke="none">v7  @champion</text>
<line x1="220" y1="118" x2="468" y2="128" marker-end="url(#m21a)"/><text x="330" y="112" fill="currentColor" stroke="none">registers</text>
</svg>`,
          caption: `An experiment holds runs; each run records params, metrics, tags and artifacts in two stores. A registered model version points back to the run that produced it, and an alias such as @champion marks the one in use.`,
        },
        check: {
          q: `You log val_loss at steps 0 to 9 in one run. The run page in the MLflow UI shows a single number for val_loss. Which one?`,
          options: [
            "The minimum over all steps",
            "The value logged last",
            "The mean over all steps",
            "The value at step 0",
          ],
          answer: 1,
          why: `A metric key keeps its whole history, but the summary shown for a run is the latest value. If you want the best epoch, log it as its own metric, for example best_val_loss.`,
        },
      },
      {
        h: "Worked example: choosing a winner from six runs",
        md: `Suppose a sweep for a loan-default model produced these runs. Validation AUC is measured on the same held-out set of 4,000 applications; p95 latency is measured on a fixed benchmark.

| run | model | val_auc (last) | val_auc (max over epochs) | p95 latency ms | status |
|---|---|---|---|---|---|
| r1 | logistic, C=0.1 | 0.801 | 0.801 | 2 | FINISHED |
| r2 | logistic, C=1.0 | 0.806 | 0.806 | 2 | FINISHED |
| r3 | gradient boosting, 200 trees | 0.832 | 0.835 | 9 | FINISHED |
| r4 | gradient boosting, 800 trees | 0.834 | 0.838 | 31 | FINISHED |
| r5 | gradient boosting, 400 trees | 0.833 | 0.833 | 15 | FINISHED |
| r6 | neural net | 0.851 | 0.851 | 12 | FAILED |

"Pick the highest AUC" gives four different answers depending on details you have not decided yet.

1. **Including failed runs**, r6 wins with 0.851. But r6 crashed before writing its model; its metric came from a partial epoch. Rule one: **only FINISHED runs are candidates.**
2. **Using the maximum over epochs**, r4 wins with 0.838. But the saved model is the one at the end of training, whose AUC is 0.834. Unless you checkpointed the best epoch, the max describes a model you do not have. Rule two: **compare the value of the model you actually saved**, which is usually the last logged value.
3. **Adding the product constraint** that p95 latency must stay under 20 ms rules out r4. Among r1, r2, r3 and r5, the best last value is r5 at 0.833.
4. **Asking whether 0.833 beats 0.832** is the honest last step. It does not, in any meaningful sense.

To see why, estimate the noise. AUC has a more involved standard error, so use a simpler metric that behaves the same way: suppose the business tracks recall at a fixed threshold, measured on the 400 defaulters in the validation set. A recall of 0.80 has a standard error of about √(0.80 × 0.20 / 400) = √0.0004 = **0.02**. Two runs whose recall differs by 0.01 are well inside each other's noise. The AUC gap between r3 and r5, 0.001, is in the same situation.

So the defensible choice is **r3**: within noise of the best eligible score, and with lower latency (9 ms against 15 ms) and fewer trees to maintain. A good selection rule says this explicitly: "among FINISHED runs meeting the constraints, take the best score; if several are within a margin δ of it, prefer the simplest or cheapest." Writing the rule down before you look at the results protects you from choosing whichever rule favours the run you already like.`,
        check: {
          q: `In the table, why is r4 not chosen even though it has the highest last val_auc among finished runs?`,
          options: [
            "Its AUC is the best over all epochs, which is not a fair number",
            "Its p95 latency of 31 ms breaks the 20 ms constraint",
            "It has too many parameters for MLflow to log in one run",
            "Gradient boosting models cannot be registered in MLflow",
          ],
          answer: 1,
          why: `r4 has the highest last value, 0.834, but it is not eligible: the selection rule requires p95 latency under 20 ms.`,
        },
      },
      {
        h: "Selection as a rule, symbol by symbol",
        md: `It helps to write the selection rule as a small formula, because it makes the choices visible.

Let R be the set of runs in an experiment. For a run r, let s(r) be its status, m(r) the score of the saved model on the validation set (for example its last logged val_auc), and c₁(r), …, cₖ(r) the values that must respect constraints, such as latency or model size, with limits L₁, …, Lₖ.

The eligible set is

E = { r ∈ R : s(r) = FINISHED and cⱼ(r) ≤ Lⱼ for every j = 1 … k }

In words: finished runs that meet every constraint. The best score is

m* = max over r ∈ E of m(r)

and the shortlist is

S = { r ∈ E : m(r) ≥ m* − δ }

where δ (delta) is the margin you treat as noise, chosen from the standard error of your metric on your validation set. Inside S you break the tie with a declared preference: lowest latency, fewest features, simplest model family, or simply the earliest run, which keeps the rule deterministic. If E is empty, the answer is "no run qualifies", and the right output is nothing, not the least bad run.

Two more points make this rule trustworthy.

**Every symbol must be logged.** If latency is part of the rule, it must be a metric on every run, measured the same way. A rule that refers to facts you did not record cannot be re-applied later.

**Selection uses the validation set; the final claim uses the test set.** When you choose the best of many runs on validation data, the winner's validation score is biased upwards: you picked it partly because its noise happened to be favourable. This is sometimes called the winner's curse. Report the chosen model's performance on a test set that played no part in the selection, and log that number as its own metric, such as test_auc, on the chosen run only.`,
        check: {
          q: `Your eligible set E is empty because every finished run breaks the latency limit. What should an automated selection step do?`,
          options: [
            "Return the run with the best score anyway and log a warning",
            "Return the fastest run, since it breaks the limit the least",
            "Return nothing and report that no run qualifies",
            "Relax the latency limit by 50% and run the selection again",
          ],
          answer: 2,
          why: `A constraint that is silently relaxed is not a constraint. Returning nothing forces a human decision, which is the point of having a limit.`,
        },
      },
      {
        h: "Code: instrumenting training with MLflow",
        md: `Here is a realistic training script. It assumes a tracking server is running; for local work you can start one with **mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000**, or skip set_tracking_uri entirely and MLflow writes to a local folder.

~~~python
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("loan-default")          # created if it does not exist

# GIT_SHA, measure_p95 and the data splits come from your own project code
params = {"max_iter": 200, "learning_rate": 0.05, "max_depth": 6}

with mlflow.start_run(run_name="hgb-200") as run:
    mlflow.log_params(params)
    mlflow.set_tags({"git_sha": GIT_SHA, "data_version": "loans-2026-11-30"})

    model = HistGradientBoostingClassifier(**params, random_state=0)
    model.fit(X_train, y_train)

    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    mlflow.log_metric("val_auc", val_auc)
    mlflow.log_metric("p95_latency_ms", measure_p95(model, X_bench))

    signature = infer_signature(X_val, model.predict_proba(X_val))
    mlflow.sklearn.log_model(model, "model", signature=signature,
                             pyfunc_predict_fn="predict_proba",   # serve probabilities, not 0/1 labels
                             registered_model_name="loan-default")
~~~

A few details matter. The **with** block ends the run as FINISHED when the code completes and as FAILED if an exception escapes, so status is trustworthy. The **signature** records the input columns and types and the output shape; serving tools use it to reject malformed requests. Passing **registered_model_name** creates a new version of the registered model in the same call. (MLflow 3 prefers the keyword name= for the artifact name; the positional form shown still works.) For a per-epoch metric, call **mlflow.log_metric("val_loss", loss, step=epoch)** inside the loop. For quick work, **mlflow.sklearn.autolog()** logs parameters, training metrics and the model for scikit-learn estimators automatically, though you should still log your own validation metric and tags.

Querying runs returns a pandas DataFrame, which is where your selection rule lives:

~~~python
runs = mlflow.search_runs(
    experiment_names=["loan-default"],
    filter_string="attributes.status = 'FINISHED' and metrics.p95_latency_ms < 20",
    order_by=["metrics.val_auc DESC"],
)
best_auc = runs["metrics.val_auc"].iloc[0]
shortlist = runs[runs["metrics.val_auc"] >= best_auc - 0.005]
chosen = shortlist.sort_values("metrics.p95_latency_ms").iloc[0]
print(chosen["run_id"], chosen["params.max_iter"])   # params come back as strings
~~~

Promotion then happens in the registry, not by copying files. An **alias** is a movable pointer to a version:

~~~python
from mlflow import MlflowClient

client = MlflowClient()
client.set_registered_model_alias("loan-default", "champion", version=7)

champion = mlflow.pyfunc.load_model("models:/loan-default@champion")
~~~

The serving code always loads models:/loan-default@champion. Rolling back means moving the alias to version 6, which takes seconds. Open-source MLflow keeps only where each alias points now, not a history of moves, so record every promotion yourself: a tag on the version (promoted_at, promoted_by), a line in the deployment log, or the CI job that made the call. Older MLflow tutorials use fixed stages such as "Staging" and "Production"; those are deprecated in favour of aliases.`,
      },
      {
        h: "What a tracker does underneath",
        md: `A tracker is a simple thing, and building a toy one makes its rules concrete. You need a dictionary of runs, each with its parameters, a history per metric and a status, plus a few invariants:

- run IDs are unique and never reused,
- parameters are copied when the run starts, so later changes to your Python dict do not rewrite history,
- metrics can only be logged while the run is RUNNING,
- the status ends as FINISHED or FAILED, and only FINISHED runs are candidates for selection.

~~~python
t = Tracker()
rid = t.start_run({"C": 1.0})
for epoch, auc in enumerate([0.75, 0.84, 0.83]):
    t.log_metric(rid, "val_auc", auc, epoch)
t.end_run(rid)
t.runs[rid]
# {'params': {'C': 1.0}, 'metrics': {'val_auc': [0.75, 0.84, 0.83]}, 'status': 'FINISHED'}
~~~

The best-run function walks the runs in creation order, skips anything not FINISHED or missing the metric, reads the last value and keeps a strictly better one, so ties go to the earlier run. That last detail makes the result deterministic: run it twice on the same records and you get the same answer, which matters when a pipeline, not a person, does the choosing.

Notice what the toy leaves out and a real tracker adds: persistence to a database, concurrent writers, artifact storage, a UI, and a search language. Those are engineering, not concepts. The concepts are the invariants above, and you will implement them in the practice exercise.`,
        check: {
          q: "Why should start_run store a copy of the params dict rather than the dict itself?",
          options: [
            "Copies are faster to search when you compare many runs later on",
            `If the caller later changes the dict, the logged inputs would change`,
            "MLflow requires deep copies of every object that it is asked to store",
            "To save memory, because the copy drops keys that are never used",
          ],
          answer: 1,
          why: `A run record must describe what actually happened. Storing a reference lets later code rewrite history without anyone noticing.`,
        },
      },
      {
        h: "Pitfalls, and where tracking is used",
        md: `**Logging too little.** The usual gap is not metrics but context: the data version, the git commit and the random seed. Without them a run is a number with no provenance. Log them as tags on every run, ideally from a shared helper so nobody forgets.

**Logging the wrong number.** Training metrics, the maximum over epochs, or a metric computed on a different validation split than the other runs. Comparisons are only valid on the same evaluation set, measured the same way. Put the evaluation code in one function that every run calls.

**Selecting on test data.** If you look at test scores while choosing, the test set has become a second validation set and your final estimate is optimistic. Compute test metrics once, for the chosen run.

**Tracking without a registry.** Teams sometimes track runs carefully and then deploy by copying a pickle to a server. The link between production and the run that made it is lost on the first copy. Register the model and deploy by version or alias.

**Pickles and versions.** A scikit-learn model pickled with one library version may not load, or may behave differently, under another. Log the environment (MLflow records the package requirements alongside a logged model) and serve with the same versions.

In industry the tracker is often the only complete record of how a model was made. In **credit risk**, banks must document model development and validation for model-risk review; a searchable history of the candidates considered and why one was chosen makes that review shorter and more convincing. In **medicine**, a team developing a diagnostic model for regulatory submission needs to show which data and code produced the locked model; tags for dataset version and commit, and a registry version that never changes, are exactly that evidence. In **retail and marketing**, where many models (one per region or product line) are retrained weekly, the tracker plus registry is what lets a small team know which of 200 models is live and how each was chosen.`,
      },
    ],
    caseStudy: {
      title: "A forecasting team finds out which model is in production",
      domain: "business",
      md: `A grocery chain's forecasting team runs weekly demand models for 1,200 product categories. Before adopting tracking, each analyst trained in their own notebook and handed a pickle file to the platform team. When the chief financial officer asked why the forecast for frozen goods had been 18% too high for six weeks, nobody could say which model was live, what data it was trained on, or whether a newer one existed.

The team set up a shared MLflow server with a PostgreSQL backend and object storage for artifacts, and agreed four rules: every training run logs its data snapshot date, git commit and seed as tags; every run logs the same three metrics (weighted absolute percentage error on the last eight weeks, bias, and training time) from one shared evaluation function; models are deployed only from the registry; and the live model for each category carries the alias "champion".

In the first month the team logged about 3,400 runs. A search for frozen-goods runs ordered by error showed the problem in minutes. The champion had been trained on a data snapshot taken before a supplier change, and its bias metric, which nobody had looked at, was +16%. Three newer runs trained on fresh data had errors of 11.2%, 11.0% and 10.9%, against 14.8% for the champion. Validation used eight weeks of about 30 stores each, so the team judged differences under 0.5 percentage points to be noise and chose the 11.2% run, a smaller model that trained in a quarter of the time of the other two.

Moving the alias took one API call. Over the next six weeks frozen-goods error averaged 11.6%, close to the validation estimate, and bias fell to +2%. Just as useful was the change in how questions were answered. When finance asked about a forecast, the answer now began with the model version and ended with the run that produced it, and the platform team stopped receiving files by email.`,
    },
    mistakes: [
      `Comparing runs evaluated on different validation splits. Fix the split (or its seed and the data version) and compute metrics in one shared function.`,
      `Choosing by the maximum metric over epochs when only the final model was saved. Compare the score of the model you actually stored, or checkpoint the best epoch and log that as its own metric.`,
      `Treating tiny metric differences as real. Estimate the standard error of your metric on your validation size and use a margin in the selection rule.`,
      `Forgetting provenance tags. Without data version, git commit and seed a run cannot be reproduced; log them on every run from a shared helper.`,
      `Deploying by copying model files. Register the model and point serving at a version or alias so production always links back to a run.`,
      `Letting failed or killed runs enter the comparison. Filter on FINISHED status before ranking.`,
    ],
    interview: [
      {
        q: "What is the difference between a parameter, a metric and a tag in MLflow?",
        a: `Parameters are inputs fixed for the run, logged once (hyperparameters, data sizes). Metrics are numeric outputs that can be logged repeatedly with a step, so each key keeps a history; the UI shows the latest. Tags are free-form labels used for context and search, such as the git commit, data version or author. Artifacts, a fourth category, are files such as the model and plots.`,
      },
      {
        q: `You ran 200 hyperparameter configurations and the best validation AUC is 0.861. What do you report to stakeholders?`,
        a: `Not 0.861 as the expected performance. Choosing the maximum of 200 noisy estimates biases it upwards. I would apply a declared selection rule, pick a model, and report its score on a held-out test set that was not used for selection, with an uncertainty estimate such as a bootstrap interval. I would also mention runner-up models within noise of the best.`,
      },
      {
        q: "How do you promote a model to production with a registry, and how do you roll back?",
        a: `Each trained model is registered as a numbered version linked to its run. Serving loads a stable reference, such as models:/name@champion. Promotion moves the champion alias to the new version after it passes validation; rollback moves the alias back. No files are copied by hand. The registry shows what is live now; for the history of what was live when, record each alias move yourself (a version tag or the deployment pipeline's log), because open-source MLflow does not keep it.`,
      },
      {
        q: `Your team says experiment tracking slows them down. What is the minimum you would insist on?`,
        a: `One shared evaluation function, so metrics are comparable; tags for data version, git commit and seed on every run; and registry-based deployment. With autologging and a small helper this costs a few lines per script, and it is what makes any later question about a model answerable.`,
      },
      {
        q: `Why might two runs with identical parameters give different metrics, and how does tracking help?`,
        a: `Different random seeds, a different data snapshot, different library versions or nondeterministic hardware operations. If each run logs seed, data version, commit and environment, you can compare the two records and find which input differed. If they truly match, the spread tells you the noise level of your metric, which you should use as the selection margin.`,
      },
    ],
    keyPoints: [
      `An experiment holds runs; each run records params (inputs), metrics (outputs with history), tags (context) and artifacts (files), with a status.`,
      `The backend store holds structured run data; the artifact store holds files; a tracking server puts both behind one endpoint for a team.`,
      `A selection rule should name the eligible runs (FINISHED, meeting constraints), the score of the saved model, a noise margin and a deterministic tie-break.`,
      `Picking the best of many runs inflates its validation score; report the chosen model on a test set that played no part in selection.`,
      `The model registry gives numbered versions linked to runs; aliases such as champion make promotion and rollback a pointer move.`,
      "Log provenance (data version, commit, seed) on every run, or the run cannot be reproduced.",
    ],
    quiz: [
      {
        q: "Which of these belongs in MLflow parameters rather than metrics?",
        options: [
          "Validation AUC measured after epoch 5 ends",
          "The learning rate chosen before training",
          "p95 latency measured after training ends",
          "Training loss logged after every batch",
        ],
        answer: 1,
        why: `Parameters are inputs chosen before the run. The other three are measured outputs, which are metrics.`,
      },
      {
        q: `A run crashed after logging val_auc = 0.87 at epoch 2. Its status is FAILED. Should it be considered by an automatic best-run selector?`,
        options: [
          "Yes, because it has the best validation score of all",
          "Yes, if its score is within the agreed margin",
          "No: it did not produce a complete, saved model",
          "Only if it is the most recent run in the experiment",
        ],
        answer: 2,
        why: `A failed run may have no saved model, and its metric describes a partially trained state. Only FINISHED runs are candidates.`,
      },
      {
        q: "Validation recall is 0.75 measured on 300 positives. Roughly what is its standard error?",
        options: [
          "0.0006",
          "0.025",
          "0.25",
          "0.0025",
        ],
        answer: 1,
        why: `√(0.75 × 0.25 / 300) = √0.000625 = 0.025. Differences of a percentage point between runs are well within this noise.`,
      },
      {
        q: `Why is moving a registry alias a better deployment mechanism than copying the best model file to the server?`,
        options: [
          "It makes inference faster, because the model is loaded from the registry cache",
          `It links production to the exact run, and rollback is just moving a pointer`,
          "It compresses the model file, so the server downloads less data on each deploy",
          "It removes the need for a model signature, so inputs no longer have to match",
        ],
        answer: 1,
        why: `The value of the registry is traceability and reversible promotion. Copied files lose their provenance immediately.`,
      },
      {
        q: "mlflow.search_runs returns params.max_iter as the string \"200\". Why?",
        options: [
          "A bug in pandas",
          "MLflow stores parameters as strings",
          "Because max_iter was logged as a tag",
          "Because the run failed",
        ],
        answer: 1,
        why: `Parameters are stored as strings. Convert them explicitly when you compare numerically, and compare metrics, which are stored as numbers, for ranking.`,
      },
      {
        q: `You choose the best of 50 runs on validation AUC, then report the same validation AUC as expected production performance. What is the main problem?`,
        options: [
          "AUC is not a valid metric for comparing fifty different runs",
          "The reported number is biased upwards by the selection",
          "Validation sets are always too small to report from at all",
          "MLflow cannot log AUC as a metric for a finished run",
        ],
        answer: 1,
        why: `The winner was chosen partly because its noise was favourable. An untouched test set gives an unbiased estimate for the chosen model.`,
      },
      {
        q: "Which tag set is the most useful minimum for reproducing a run later?",
        options: [
          "Author, date and the run name",
          "Data version, git commit, seed",
          "Run name, colour and a description",
          "Number of CPU cores and the RAM",
        ],
        answer: 1,
        why: `Together with logged parameters and the recorded environment, these identify the code, data and randomness that produced the model.`,
      },
    ],
    practice: {
      type: "code",
      prompt: `Build a tiny in-memory experiment tracker and a best-run selector.

**Tracker**
- **start_run(params)** returns IDs "run-1", "run-2", … in order, and stores a **copy** of params in **self.runs[run_id]** as **{'params': …, 'metrics': {}, 'status': 'RUNNING'}**.
- **log_metric(run_id, key, value, step=None)** appends value to the list **metrics[key]**. Raise **KeyError** for an unknown run and **ValueError** if the run is not RUNNING.
- **end_run(run_id, status='FINISHED')** sets the status; only 'FINISHED' and 'FAILED' are allowed (otherwise **ValueError**).

**best_run(tracker, metric, higher_is_better=True)** returns the ID of the best FINISHED run that has the metric, using its **last** logged value. Ties go to the run created first. Return None if no run qualifies.`,
      starter: `class Tracker:
    def __init__(self):
        self.runs = {}

    def start_run(self, params):
        # return 'run-1', 'run-2', ... and store a copy of params
        raise NotImplementedError

    def log_metric(self, run_id, key, value, step=None):
        raise NotImplementedError

    def end_run(self, run_id, status='FINISHED'):
        raise NotImplementedError


def best_run(tracker, metric, higher_is_better=True):
    # FINISHED runs only, last value, ties -> earliest run, None if nothing qualifies
    raise NotImplementedError
`,
      tests: `t = Tracker()
a = t.start_run({'C': 0.1, 'penalty': 'l2'})
b = t.start_run({'C': 1.0, 'penalty': 'l2'})
c = t.start_run({'C': 10.0, 'penalty': 'l2'})
assert (a, b, c) == ('run-1', 'run-2', 'run-3'), 'run ids must be run-1, run-2, ...'
p = {'C': 5.0}
d = t.start_run(p)
p['C'] = 99.0
assert t.runs[d]['params']['C'] == 5.0, 'store a copy of params, not the caller dict'
assert t.runs[a]['status'] == 'RUNNING'
for step, v in enumerate([0.70, 0.78, 0.80]):
    t.log_metric(a, 'val_auc', v, step)
for v in [0.75, 0.84, 0.83]:
    t.log_metric(b, 'val_auc', v)
t.log_metric(c, 'val_auc', 0.91)
t.log_metric(d, 'val_auc', 0.83)
assert t.runs[b]['metrics']['val_auc'] == [0.75, 0.84, 0.83], 'keep the full history of a metric'
t.end_run(a); t.end_run(b); t.end_run(c, 'FAILED'); t.end_run(d)
assert t.runs[c]['status'] == 'FAILED'
assert best_run(t, 'val_auc') == 'run-2', 'use the last value, skip FAILED runs, break ties by earliest run'
assert best_run(t, 'val_auc', higher_is_better=False) == 'run-1'
assert best_run(t, 'no_such_metric') is None
try:
    t.log_metric(a, 'val_auc', 0.99)
    ok = False
except ValueError:
    ok = True
assert ok, 'logging to a finished run must raise ValueError'
try:
    t.log_metric('run-999', 'val_auc', 0.5)
    ok = False
except KeyError:
    ok = True
assert ok, 'unknown run id must raise KeyError'
try:
    t.end_run(a, 'DONE')
    ok = False
except ValueError:
    ok = True
assert ok, 'end_run must reject unknown statuses'
print('All tests passed!')
`,
    },
    reading: [
      {
        title: "MLflow documentation: Tracking and Model Registry",
        by: "MLflow project",
        note: "The reference for runs, search_runs filter syntax, signatures and registry aliases.",
      },
      {
        title: "Designing Machine Learning Systems",
        by: "Chip Huyen (O'Reilly, 2022)",
        note: "Chapter on model development covers experiment tracking and versioning in practical terms.",
      },
      {
        title: "Hidden Technical Debt in Machine Learning Systems",
        by: "D. Sculley et al., NeurIPS 2015",
        note: "Why configuration and experiment management are where ML systems accumulate debt.",
      },
    ],
  },
  "mle-2-2": {
    minutes: 45,
    objectives: [
      "Explain why data errors are the most common silent cause of bad predictions",
      "Describe a pipeline as a DAG of idempotent tasks and place validation gates in it",
      `Write expectations (schema, row-level and distribution checks) and compute their results by hand`,
      "Choose between failing a batch, quarantining rows and warning, for a given kind of error",
      `Implement a schema validator and row quarantine on pandas frames, and read equivalent Great Expectations and pandera code`,
    ],
    prerequisites: [
      "mle-1-2",
      "mle-1-3",
    ],
    sections: [
      {
        h: "Bad data does not crash; it predicts",
        md: `When code is wrong, it usually fails loudly: an exception, a red test, a stack trace. When data is wrong, a model nearly always keeps working. Give a logistic regression an income column that is suddenly in thousands instead of units and it will still return a probability between 0 and 1 for every row. Nothing turns red. The predictions are simply wrong, and they stay wrong until someone notices that approvals have dropped or that a ward is receiving too many alerts.

That asymmetry is why ML engineers spend so much effort on data checks. Typical breakages are mundane:

- an upstream team renames a column or changes its type,
- a source starts sending a value in different units, such as glucose in mmol/L instead of mg/dL,
- a join duplicates rows, so one customer appears three times,
- a field that was never empty starts arriving empty after a form change,
- a new category appears, such as a new product line, that the encoder has never seen,
- a feed is late, and yesterday's partition is silently reused.

None of these is exotic, and none raises an error in pandas or scikit-learn. The defence is to state what correct data looks like, check every batch against that statement, and decide in advance what happens when a check fails. This lesson covers where those checks live (in a pipeline), what they look like (expectations), and what to do with failures.

In Level 1 you validated a single request at an API boundary and measured drift with PSI. Here the unit is a **batch**: a day of transactions, a nightly extract of admissions, a training set. Batch validation catches problems before they reach training or a scoring job, which is much cheaper than finding them in production metrics weeks later.`,
      },
      {
        h: "Pipelines as DAGs of idempotent tasks",
        md: `A data pipeline is a set of tasks with dependencies: extract raw data, validate it, build features, validate those, train or score, publish. Because each task depends only on tasks before it, the structure is a **directed acyclic graph** (DAG). An **orchestrator** such as Apache Airflow, Dagster, Prefect or a cloud equivalent runs the DAG on a schedule, retries failed tasks, and records what ran when.

Three properties make a pipeline safe to operate.

**Idempotency.** Running a task twice for the same input period gives the same result and does not duplicate output. In practice: each run writes to a partition keyed by its date (for example features/date=2026-12-20/) and overwrites that partition, rather than appending to a growing table. Then a retry after a crash is harmless.

**Parameterised by time.** Each run processes a named period, its **logical date**, not "whatever is in the table now". That makes **backfills** possible: when you fix a bug, you re-run the DAG for the past 30 dates and get exactly what you would have got if the bug had never existed.

**Gates between stages.** A validation task sits between producing data and consuming it. If it fails, downstream tasks do not run, so a broken extract cannot train a broken model or overwrite good scores.

Here is a small Airflow DAG using the TaskFlow API. (In Airflow 3 the same decorators are imported from airflow.sdk.)

~~~python
import pendulum
from airflow.decorators import dag, task

@dag(schedule="@daily", start_date=pendulum.datetime(2026, 1, 1, tz="UTC"), catchup=False)
def loan_scoring():

    @task(retries=2)
    def extract(ds=None):
        # ds is the logical date as YYYY-MM-DD; write one partition per date
        return export_applications(ds)            # returns the partition path

    @task
    def validate(path):
        failures = run_expectations(path)
        if failures:
            raise ValueError(f"validation failed: {failures}")   # stops the DAG here
        return path

    @task
    def score(path):
        write_scores(path, model_alias="champion")

    score(validate(extract()))

loan_scoring()
~~~

Raising inside validate marks the task failed. Airflow then skips score, and the failure appears in the UI and in whatever alerting you have attached, which is exactly the behaviour you want from a gate.`,
        figure: {
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
<defs><marker id="m22a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="15" y="110" width="95" height="44" rx="8" fill="var(--fig-soft)"/><text x="62" y="137" text-anchor="middle" fill="currentColor" stroke="none">Extract</text>
<rect x="140" y="110" width="105" height="44" rx="8" fill="var(--fig-accent)"/><text x="192" y="131" text-anchor="middle" fill="#fff" stroke="none">Validate raw</text><text x="192" y="147" text-anchor="middle" fill="#fff" stroke="none">schema, rows</text>
<rect x="275" y="110" width="100" height="44" rx="8" fill="var(--fig-soft)"/><text x="325" y="137" text-anchor="middle" fill="currentColor" stroke="none">Features</text>
<rect x="405" y="110" width="105" height="44" rx="8" fill="var(--fig-accent)"/><text x="457" y="131" text-anchor="middle" fill="#fff" stroke="none">Validate</text><text x="457" y="147" text-anchor="middle" fill="#fff" stroke="none">distributions</text>
<rect x="540" y="60" width="85" height="44" rx="8" fill="var(--fig-soft)"/><text x="582" y="87" text-anchor="middle" fill="currentColor" stroke="none">Train</text>
<rect x="540" y="160" width="85" height="44" rx="8" fill="var(--fig-soft)"/><text x="582" y="187" text-anchor="middle" fill="currentColor" stroke="none">Score</text>
<line x1="110" y1="132" x2="138" y2="132" marker-end="url(#m22a)"/><line x1="245" y1="132" x2="273" y2="132" marker-end="url(#m22a)"/><line x1="375" y1="132" x2="403" y2="132" marker-end="url(#m22a)"/>
<line x1="510" y1="124" x2="538" y2="90" marker-end="url(#m22a)"/><line x1="510" y1="140" x2="538" y2="176" marker-end="url(#m22a)"/>
<line x1="192" y1="154" x2="192" y2="228" marker-end="url(#m22a)"/>
<rect x="125" y="230" width="135" height="44" rx="8" fill="var(--fig-accent-2)"/><text x="192" y="250" text-anchor="middle" fill="currentColor" stroke="none">Quarantine bad</text><text x="192" y="266" text-anchor="middle" fill="currentColor" stroke="none">rows, alert</text>
<line x1="457" y1="110" x2="457" y2="40"/><line x1="457" y1="40" x2="300" y2="40" marker-end="url(#m22a)"/>
<text x="305" y="32" fill="currentColor" stroke="none">fail: stop downstream, page owner</text>
</svg>`,
          caption: `A daily pipeline with two validation gates. Row-level failures are quarantined and the batch continues; schema or distribution failures stop everything downstream of the gate.`,
        },
        check: {
          q: `A feature task appends its output to one big table each time it runs. A retry after a network error runs it twice for 20 December. What goes wrong, and what is the usual fix?`,
          options: [
            "Nothing goes wrong, because appends are safe to repeat on any database",
            "Duplicated rows; write to a date partition and overwrite it each run",
            "The orchestrator crashes on the second run, so retries must be turned off",
            "The model retrains twice that day, so add a lock around the training task",
          ],
          answer: 1,
          why: `Appending is not idempotent. Overwriting a date partition makes a second run produce exactly the same output as the first.`,
        },
      },
      {
        h: "Worked example: expectations on ten rows",
        md: `An **expectation** is a precise, testable statement about data: "age is between 18 and 100", "loan_id is unique", "grade is one of A, B, C, D". Take this batch of ten loan applications.

| row | loan_id | age | income | grade |
|---|---|---|---|---|
| 0 | 101 | 34 | 52,000 | A |
| 1 | 102 | 17 | 31,000 | B |
| 2 | 103 | 52 | 0 | C |
| 3 | 103 | (null) | 75,000 | E |
| 4 | 105 | 41 | −10 | B |
| 5 | 106 | 29 | 88,000 | (null) |
| 6 | 107 | 230 | 40,000 | D |
| 7 | 108 | 45 | (null) | A |
| 8 | 109 | 60 | 61,000 | A |
| 9 | 110 | 38 | 47,000 | C |

Check each expectation. A common convention, used by Great Expectations, is that range and set checks look only at **non-null** values; missing values are the job of a separate not-null expectation.

- **age not null.** 1 of 10 rows is null (row 3): 10% unexpected.
- **age between 18 and 100.** 9 non-null values; 17 (row 1) and 230 (row 6) fail. Unexpected fraction 2 / 9 = 0.222, so 7 / 9 = 0.778 pass.
- **income at least 0.** 9 non-null values; only −10 (row 4) fails. 0 is allowed. Pass fraction 8 / 9 = 0.889.
- **loan_id unique.** 103 appears twice, so 2 rows are involved in the duplicate.
- **grade in {A, B, C, D}.** 9 non-null values; E (row 3) fails. Pass fraction 8 / 9 = 0.889.

Now a tolerance. Many tools let you say an expectation should hold **mostly**, for example for at least 95% of rows, because real data has a little noise you are willing to accept. With mostly = 0.95, the age range check fails (0.778 < 0.95), and so do income and grade (0.889 < 0.95). With mostly = 0.8 the income and grade checks would pass and age would still fail.

Notice the two different questions in this example. "Which rows are bad?" is answered row by row: rows 1, 3, 4 and 6 break a range, set or null rule, and rows 2 and 3 share an ID. "Is this batch acceptable?" is answered by comparing fractions with thresholds. A pipeline needs both answers: the second to decide whether to continue, the first to know what to quarantine and what to tell the data owner.`,
        check: {
          q: `In the table, the expectation "income between 0 and 100,000" is checked with mostly = 0.9. Does it pass?`,
          options: [
            "Yes: 9 of the 10 rows are within the range",
            "No: 8 of 9 non-null values pass, 0.889",
            "Yes: null values count as passing the check",
            "No: 0 itself lies outside the allowed range",
          ],
          answer: 1,
          why: `Only −10 breaks the range among the 9 non-null incomes, so the pass fraction is 8 / 9 = 0.889, just below 0.9. The null is excluded from the range check.`,
        },
      },
      {
        h: "Expectations, formally",
        md: `Write a row-level expectation on column x as a predicate φ (phi) that is true or false for each value, for example φ(v) = (18 ≤ v ≤ 100).

Let N be the number of rows in the batch where x is not null, and U the number of those rows where φ is false. The **unexpected fraction** is

u = U / N

and the expectation **succeeds** when

1 − u ≥ mostly

where mostly is a number in (0, 1] that defaults to 1, meaning every non-null value must pass. A not-null expectation is the special case where N counts all rows and U counts the nulls.

Expectations fall into three families, and they catch different failures.

1. **Schema expectations** describe the shape of the table: column exists, column has the expected type, the set of columns matches. They are all or nothing. If income is missing or has become text, there is no sensible row-level fix, and the batch must stop.
2. **Row-level expectations** apply φ to each value: ranges, allowed sets, not null, uniqueness, regular-expression formats, cross-column rules such as "discharge date is on or after admission date". They identify individual bad rows.
3. **Aggregate (distribution) expectations** describe the batch as a whole: row count between 9,000 and 12,000, mean income within 15% of last month, share of nulls under 2%, PSI of a key feature under 0.2. Each row can look fine while the batch is wrong, for example when a filter upstream drops half the customers. Only aggregate checks catch that.

Where do the numbers come from? Ranges with physical or business meaning (ages, probabilities, credit scores between 300 and 850) should be written by people who know the domain. Statistical bounds (row counts, means) are usually derived from history, for example the 1st to 99th percentile of the last 90 daily row counts, and reviewed when they fire too often. Tools can profile a reference dataset and propose expectations, but treat the proposal as a draft: a profile of last month's data describes what happened, not what is allowed.`,
        check: {
          q: `Every individual row in today's batch passes all range and set checks, but the batch has 4,100 rows when the usual range is 9,000 to 12,000. Which family of expectation catches this?`,
          options: [
            "Schema",
            "Row-level",
            "Aggregate",
            "None; this is not a data problem",
          ],
          answer: 2,
          why: `A row count is a property of the batch, not of any row. Aggregate expectations catch missing partitions, upstream filters and partial loads.`,
        },
      },
      {
        h: "Code: validators in pandas, pandera and Great Expectations",
        md: `Writing a validator yourself shows exactly what the libraries do. Rules live in data, not in code, so they can be reviewed and versioned:

~~~python
RULES = {
    "loan_id": {"dtype": "int", "nullable": False, "unique": True},
    "age":     {"dtype": "int", "nullable": False, "min": 18, "max": 100},
    "income":  {"dtype": "float", "nullable": False, "min": 0},
    "grade":   {"dtype": "str", "allowed": ["A", "B", "C", "D"]},
}

def row_masks(df, col, r):
    s = df[col]
    present = s.notna()
    if not r.get("nullable", True):
        yield "not_null", ~present
    if r.get("unique"):
        yield "unique", present & s.duplicated(keep=False)
    if "min" in r:
        yield "min", present & (s < r["min"])
    if "max" in r:
        yield "max", present & (s > r["max"])
    if "allowed" in r:
        yield "allowed", present & ~s.isin(r["allowed"])
~~~

Each mask is a boolean Series, True for a bad row. Summing a mask gives U; OR-ing all masks together gives the rows to quarantine. Note **duplicated(keep=False)**, which marks every row that shares a key, not just the second one: when two records claim the same ID you usually cannot tell which is right.

**pandera** expresses the same rules as a schema object and reports every failure at once with lazy=True:

~~~python
import pandera as pa

schema = pa.DataFrameSchema({
    "loan_id": pa.Column(int, unique=True),
    "age": pa.Column(int, pa.Check.in_range(18, 100)),
    "income": pa.Column(float, pa.Check.ge(0)),
    "grade": pa.Column(str, pa.Check.isin(["A", "B", "C", "D"]), nullable=True),
})

try:
    schema.validate(df, lazy=True)
except pa.errors.SchemaErrors as err:
    print(err.failure_cases)      # one row per failing value, with column and check
~~~

**Great Expectations** (GX Core 1.x shown; the older 0.x releases had a different API) separates the data source, the batch and the suite of expectations:

~~~python
import great_expectations as gx

context = gx.get_context()
source = context.data_sources.add_pandas("loans_source")
asset = source.add_dataframe_asset(name="applications")
batch_def = asset.add_batch_definition_whole_dataframe("daily")
batch = batch_def.get_batch(batch_parameters={"dataframe": df})

suite = context.suites.add(gx.ExpectationSuite(name="applications_suite"))
suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column="income"))
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeBetween(
    column="age", min_value=18, max_value=100, mostly=0.99))
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(
    column="grade", value_set=["A", "B", "C", "D"]))
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeUnique(column="loan_id"))

result = batch.validate(suite)
print(result.success)
~~~

The libraries add what a hand-written validator lacks: many ready-made checks, human-readable reports (GX's Data Docs), storage of results over time, and integrations with orchestrators and warehouses. The logic underneath is the predicate, the count and the threshold.`,
      },
      {
        h: "Fail, quarantine or warn",
        md: `A failed check needs a pre-agreed response. There are three, and choosing among them is a design decision, not an afterthought.

**Fail the batch** when the data cannot be trusted as a whole: a missing or retyped column, a row count far outside its range, an aggregate that has moved sharply, a duplicate rate that suggests a broken join. Downstream tasks do not run. For a nightly scoring job that means yesterday's scores stay in place, which is usually better than writing scores from broken inputs. Someone is paged.

**Quarantine rows** when the batch is sound but some records are not: an age of 230, an unknown grade, a negative income. Valid rows continue; invalid rows are written to a quarantine table with the reason, and the data owner gets a daily summary. Pair this with a ceiling: if more than, say, 2% of rows are quarantined, escalate to failing the batch, because a high error rate usually means a systematic problem rather than typos.

**Warn** for soft signals that deserve a look but should not block anything: a feature's PSI rising into the 0.1 to 0.25 band, a slight increase in nulls that stays inside tolerance. Warnings go to a dashboard or a channel, not a pager.

The same thinking extends to agreements between teams. A **data contract** is a written, versioned statement by the producer of a dataset of its schema, meaning and quality guarantees, often enforced by running the same expectations in the producer's pipeline. Contracts move checks upstream, so a breaking change is caught when it is made rather than when your model degrades.

Finally, validate in more than one place, because each place catches different errors: raw data at ingestion, features after transformation (where bugs in your own code show up), the training set before training (to stop a model being fit on a broken snapshot), and live requests at the serving boundary, as in Level 1.`,
        check: {
          q: `A nightly batch has 0.3% of rows with an unknown product code and everything else passes. What is the most sensible response?`,
          options: [
            "Fail the whole batch and page the on-call engineer to fix the codes tonight",
            "Quarantine those rows with a reason, score the rest, tell the data owner",
            "Silently drop the rows with unknown codes and score everything that is left",
            "Replace every unknown code with the most common product code and continue",
          ],
          answer: 1,
          why: `A small fraction of bad rows in an otherwise healthy batch is the case for quarantine. Silent dropping or imputing hides the problem from the people who can fix it.`,
        },
      },
      {
        h: "Pitfalls, and where validation pays for itself",
        md: `**Bounds learned from bad data.** If you profile a month that already contained a unit error, the profiler will happily include the wrong values in its "expected" range. Review proposed bounds against domain knowledge.

**Checks that always fire.** A validation suite that warns every day is ignored by the second week. Tune bounds until a warning is rare enough to be read, and remove checks nobody acts on.

**Validating only the training data.** A model trained on clean data and scored on unchecked data gets the worst of both worlds. Run the same suite, or a stricter one, on scoring batches.

**Comparing types loosely.** A column of integers with one missing value becomes float in pandas; a column of numbers stored as text sorts "1000" before "200". Check types explicitly, and decide whether a nullable integer type is acceptable.

**Losing the bad rows.** Dropping invalid records without keeping them makes the problem invisible and impossible to fix upstream. Quarantine keeps the evidence.

In **medicine**, validation protects against unit and coding changes in clinical feeds: laboratory systems are replaced, assays change, and diagnosis codes are revised. A range check that knows plausible clinical values, and a set check on code lists, catch most of these on the first day. In **banking and insurance**, where models feed regulated decisions, an auditable record that each scoring batch passed a defined suite is part of showing the model was used as intended. In **e-commerce and logistics**, aggregate checks on row counts and totals catch late or partial loads, which otherwise appear as a sudden drop in predicted demand.`,
      },
    ],
    caseStudy: {
      title: "A glucose feed changes units overnight",
      domain: "medicine",
      md: `A hospital runs a nightly model that flags adult inpatients at risk of deterioration in the next 24 hours. One input is the most recent blood glucose, which the laboratory feed reported in mg/dL. Typical values for inpatients run roughly from 70 to 250 mg/dL, and the training data had a median of 118.

During a planned laboratory system upgrade, the feed switched to mmol/L. The conversion factor for glucose is about 18, so a value of 118 mg/dL arrived as 6.6. The model's code did not change, nothing crashed, and every patient still received a risk score.

The team had a validation suite on the nightly extract, written with clinicians a year earlier. Three expectations fired on the first night:

- **glucose between 20 and 1,000** (a deliberately wide clinical range in mg/dL, mostly = 0.99): 97% of the 1,840 non-null values fell below 20, so the pass fraction was 0.03.
- **median glucose between 95 and 145** (an aggregate bound from two years of history): the median was 6.5.
- **PSI of glucose against the training baseline below 0.25**: PSI was above 5, because nearly every value fell into the lowest training bin.

Because the range check was configured to fail the batch, the scoring task did not run. The ward dashboards kept showing the previous day's scores with a banner saying they were stale, and the on-call engineer was paged at 02:10. By the morning the team had confirmed the unit change with the laboratory, added an explicit unit field to the feed contract, and deployed a conversion with a check that the unit is one of two allowed values.

The team later estimated the cost of not having the gate. With glucose near 6, the model would have treated every patient as having very low glucose. In a backtest on that night's data, the converted-wrongly inputs raised the number of patients above the alert threshold from 61 to 212 out of 1,903, more than tripling the alerts a nurse would have had to review, most of them false.`,
    },
    mistakes: [
      `Checking only that the pipeline ran, not that its output is plausible. Add row-level and aggregate expectations, not just task success.`,
      `Silently dropping invalid rows. Quarantine them with a reason and report counts to the data owner.`,
      `Using row-level checks alone. A partial load can pass every row check; add row-count and distribution checks.`,
      `Accepting profiler-generated bounds without review. Profiles describe last month, including its errors; ask a domain expert what is actually allowed.`,
      `Writing non-idempotent tasks that append on retry. Write to date partitions and overwrite them.`,
      `Letting range checks treat nulls as failures, or as passes, by accident. Decide null handling explicitly with a separate not-null expectation.`,
    ],
    interview: [
      {
        q: "How would you design data validation for a nightly batch-scoring pipeline?",
        a: `Gate the pipeline at ingestion and after feature building. Schema checks (columns, types) fail the batch. Row-level checks (ranges, allowed values, not-null, uniqueness) quarantine bad rows with reasons, with a ceiling above which the batch fails. Aggregate checks (row counts, means, null rates, PSI on key features) fail or warn depending on severity. Results are stored, failures page the owner, and scoring is skipped so yesterday's scores stay rather than being overwritten with bad ones.`,
      },
      {
        q: "What does idempotent mean for a pipeline task and why does it matter?",
        a: `Running the task more than once for the same input period produces the same output and no duplicates. Orchestrators retry tasks and engineers re-run backfills, so non-idempotent tasks corrupt data whenever something is re-run. Writing to date-keyed partitions and overwriting them is the standard way to achieve it.`,
      },
      {
        q: "What is the \"mostly\" parameter in Great Expectations, and when would you use it?",
        a: `It is the minimum fraction of non-null values that must satisfy the expectation for it to succeed. Use it where a small amount of noise is acceptable, such as free-text fields or rare data-entry errors, and set it from the error rate you are willing to tolerate. For keys, types and safety-critical ranges, leave it at 1.`,
      },
      {
        q: "What is a data contract?",
        a: `A versioned agreement in which the producer of a dataset states its schema, semantics, freshness and quality guarantees, often backed by automated checks in the producer's pipeline. It shifts detection of breaking changes upstream to where they are made, and gives consumers something concrete to depend on.`,
      },
      {
        q: `Every row of a batch passes your checks, but model scores look odd. What might your checks be missing?`,
        a: `Aggregate and relational properties: a partial load with the right shape, a shifted distribution within valid ranges, a join that duplicated or dropped entities, a stale partition that is valid but old, or a change in meaning such as a new coding scheme with the same values. I would add row-count, freshness, distribution and key-uniqueness checks, and compare against the previous batch.`,
      },
    ],
    keyPoints: [
      `Data errors rarely crash a model; they produce confident wrong predictions, so checks must be explicit.`,
      `Pipelines are DAGs of idempotent, time-parameterised tasks; validation tasks act as gates between stages.`,
      `An expectation is a predicate plus a threshold: success when the pass fraction of non-null values is at least mostly.`,
      `Schema checks are all or nothing; row checks identify bad records; aggregate checks catch problems no single row shows.`,
      `Decide in advance: fail the batch for untrustworthy data, quarantine bad rows with a ceiling, warn for soft signals.`,
      `Great Expectations and pandera package the same logic with many ready-made checks, reports and integrations.`,
      `Validate at ingestion, after features, before training and at serving; each place catches different errors.`,
    ],
    quiz: [
      {
        q: `A column has 200 rows, 20 of them null. Of the non-null values, 9 fall outside the allowed range. What is the pass fraction used for a range expectation?`,
        options: [
          "171 / 200 = 0.855",
          "171 / 180 = 0.95",
          "180 / 200 = 0.90",
          "191 / 200 = 0.955",
        ],
        answer: 1,
        why: "Range checks consider non-null values only: N = 180, U = 9, so 1 − 9/180 = 171/180 = 0.95.",
      },
      {
        q: `Why does the validator mark duplicated keys with keep=False rather than keeping the first occurrence?`,
        options: [
          "It is faster, because pandas does not need to sort the rows to find the first one",
          `You cannot tell which conflicting record is right, so all of them need review`,
          "pandas requires keep=False whenever duplicated() is used inside a validation step",
          "To make the count of duplicates smaller, so that fewer alerts reach the team",
        ],
        answer: 1,
        why: `Keeping the first silently chooses one record as correct. Quarantining all copies sends the conflict to someone who can resolve it.`,
      },
      {
        q: "The income column arrives as text in today's extract. What should a validation gate do?",
        options: [
          "Quarantine every row and score nothing",
          "Fail the batch: it is a schema failure",
          "Cast the column to float and continue",
          "Log a warning and continue as normal",
        ],
        answer: 1,
        why: `A type change is a schema problem. Casting might work or might hide a deeper change (such as a new format); stop and investigate.`,
      },
      {
        q: `Which property lets you re-run a pipeline for the last 30 days after fixing a feature bug, and get the right results?`,
        options: [
          "Tasks take the logical date and overwrite their own date partitions",
          "The DAG has many small tasks, so each one of them is quick to run again",
          "The orchestrator is written in Python, so any task can be rerun",
          "Every expectation uses mostly, so old bad rows do not fail the run",
        ],
        answer: 0,
        why: "Backfills depend on each run processing its own period and overwriting its own output.",
      },
      {
        q: `Which check would catch an upstream filter that accidentally removed all customers from one region?`,
        options: [
          "age must lie between 18 and 100 for every single customer row",
          "customer_id must be unique across the whole table every night",
          "row count within its usual range, or the share of rows per region",
          "grade must be one of the values in the allowed set for every single row",
        ],
        answer: 2,
        why: `Every remaining row is valid; only an aggregate check on counts or composition shows that something is missing.`,
      },
      {
        q: `A profiler proposes "glucose between 3.1 and 410" from last month's data. What is the right next step?`,
        options: [
          "Accept it as it is, because it was learned from real recent data and needs no review",
          `Review it with a clinician: the range mixes plausible values from two different units`,
          "Double the range to be safe, so that no real glucose reading is ever rejected by the check",
          "Keep the range but set mostly = 0.5, so the check only fails when half the rows fail",
        ],
        answer: 1,
        why: `A lower bound near 3 for glucose suggests mmol/L values mixed with mg/dL values. Profiles describe what happened, not what is valid.`,
      },
    ],
    practice: {
      type: "code",
      prompt: `Implement two functions over a pandas DataFrame and a rules dictionary like the one in the lesson.

**validate(df, rules)** returns a list of **(column, check, n_bad)** tuples for failing checks only (order does not matter). Checks per column:
- 'exists': the column is missing (n_bad = number of rows); skip the other checks for that column.
- 'dtype': 'int' must be an integer dtype, 'float' any numeric dtype, 'str' string values (n_bad = number of rows); skip the rest for that column.
- 'not_null' when nullable is False (nullable defaults to True), 'unique' (count every row involved in a duplicate, nulls excluded), 'min', 'max', 'allowed'. Range and set checks ignore nulls.

**quarantine(df, rules)** returns **(good, bad)**: rows failing any row-level check go to bad, the rest to good, keeping the original index. If any 'exists' or 'dtype' check fails, raise **ValueError** instead.

Hint: pandas.api.types has is_integer_dtype, is_numeric_dtype and infer_dtype(s, skipna=True), which returns 'string' for a column of strings.`,
      starter: `import pandas as pd
from pandas.api import types as pdt


def validate(df, rules):
    # return [(column, check, n_bad), ...] for failing checks
    return []


def quarantine(df, rules):
    # return (good_rows, bad_rows); raise ValueError on schema failures
    return df, df.iloc[0:0]
`,
      tests: `df = pd.DataFrame({
    'loan_id': [1, 2, 3, 3, 5, 6, 7, 8],
    'age': [34, 17, 52, 41, 29, 101, 45, 60],
    'income': [52000.0, 31000.0, None, 75000.0, -10.0, 88000.0, 40000.0, 61000.0],
    'grade': ['A', 'B', 'C', 'E', 'B', None, 'D', 'A'],
})
RULES = {
    'loan_id': {'dtype': 'int', 'nullable': False, 'unique': True},
    'age': {'dtype': 'int', 'nullable': False, 'min': 18, 'max': 100},
    'income': {'dtype': 'float', 'nullable': False, 'min': 0},
    'grade': {'dtype': 'str', 'allowed': ['A', 'B', 'C', 'D']},
}
res = validate(df, RULES)
assert isinstance(res, list), 'validate returns a list of (column, check, n_bad) tuples'
expected = {('loan_id', 'unique', 2), ('age', 'min', 1), ('age', 'max', 1),
            ('income', 'not_null', 1), ('income', 'min', 1), ('grade', 'allowed', 1)}
assert set(map(tuple, res)) == expected, f'got {res}'
assert validate(df.iloc[[0, 6, 7]], RULES) == [], 'a clean frame has no failures'
assert ('grade', 'exists', 8) in validate(df.drop(columns='grade'), RULES)
assert ('age', 'dtype', 8) in validate(df.assign(age=df['age'].astype(str)), RULES)
good, bad = quarantine(df, RULES)
assert list(good.index) == [0, 6, 7], f'good rows: {list(good.index)}'
assert list(bad.index) == [1, 2, 3, 4, 5], f'bad rows: {list(bad.index)}'
assert len(good) + len(bad) == len(df)
try:
    quarantine(df.drop(columns='income'), RULES)
    ok = False
except ValueError:
    ok = True
assert ok, 'a schema failure must raise ValueError, not quarantine rows'
print('All tests passed!')
`,
    },
    reading: [
      {
        title: "Great Expectations (GX Core) documentation",
        by: "Great Expectations project",
        note: "Expectations, suites, the mostly parameter and validation results in the 1.x API.",
      },
      {
        title: "Data Validation for Machine Learning",
        by: "E. Breck, N. Polyzotis, S. Roy, S. Whang, M. Zinkevich, SysML 2019",
        note: "How Google validates training and serving data at scale, from schemas to skew detection.",
      },
      {
        title: "Fundamentals of Data Engineering",
        by: "Joe Reis and Matt Housley (O'Reilly, 2022)",
        note: "Pipelines, orchestration, idempotency and data quality from the engineering side.",
      },
    ],
  },
  "mle-2-3": {
    minutes: 50,
    objectives: [
      `Choose between batch, online and hybrid serving from the freshness, volume and latency needs of a use case`,
      `Split an end-to-end latency budget into per-stage budgets and reason in percentiles, not averages`,
      `Use utilisation and Little's law to explain why latency explodes as a server approaches capacity`,
      "Explain dynamic batching and simulate its trade-off between waiting time and compute cost",
      `Write a FastAPI prediction service and a chunked batch-scoring job that load a registered model`,
    ],
    prerequisites: [
      "mle-1-2",
      "mle-2-1",
    ],
    sections: [
      {
        h: "Two ways to deliver a prediction",
        md: `A model is only useful when its predictions reach a decision. There are two basic ways to get them there.

**Batch (offline) serving** computes predictions for many entities on a schedule and stores them. Every night a job scores all 2 million customers for churn risk and writes the results to a table; the retention team's tool reads the table in the morning. The prediction is ready before anyone asks for it.

**Online (real-time) serving** computes a prediction when a request arrives. A customer clicks "apply" for a loan, the web application sends the applicant's details to a model service over HTTP, and the service answers within a fraction of a second. The prediction does not exist until someone asks.

Between them sits **streaming** (near-real-time) scoring, where events flow through a stream processor and predictions are produced seconds after each event, without a user waiting on the answer. Fraud monitoring of card transactions often works this way for follow-up actions, alongside an online check that can block the payment itself.

Three questions decide which you need.

1. **How fresh must the inputs be?** If the prediction depends on what happened in the last few seconds (the basket contents, the transaction amount, the vital signs just recorded), only online or streaming serving can use that information. If yesterday's data is good enough, batch works.
2. **Can you enumerate the entities in advance?** Batch serving needs a list: all customers, all products, all patients on a ward. A brand-new applicant, or a search query never seen before, cannot be pre-scored.
3. **Who is waiting?** If a person or a payment is blocked until the answer arrives, you have a latency budget, and the engineering is shaped by it.

Batch is simpler to build, cheaper to run (one efficient job instead of a server that is always on), and easier to monitor, because the whole set of predictions can be validated before anyone uses it. Prefer it whenever the three answers allow. Many production systems are **hybrids**: a nightly batch produces candidate lists or base scores, and an online service adjusts them with fresh context at request time.`,
      },
      {
        h: "Worked example: a latency budget by hand",
        md: `Suppose a lender wants a default-risk score inside its online application flow. Product research says the page must respond within **300 ms at the 99th percentile**, and the page does other work too, so the model call is given **200 ms p99** end to end, measured at the caller. You split that budget across the stages of a request:

| stage | p99 budget (ms) |
|---|---|
| network to and from the service, TLS | 30 |
| request parsing and validation | 10 |
| fetch features from the online store | 40 |
| model inference | 25 |
| business rules and response | 15 |
| **sum of stages** | **120** |
| headroom for retries, garbage collection, noisy neighbours | 80 |
| **total** | **200** |

Adding per-stage p99s is the usual conservative way to budget. Leaving real headroom matters because tail latencies come from rare events (a slow disk, a garbage-collection pause, a cold cache) that you cannot remove entirely.

Now check whether the plan survives contact with traffic. Peak load is 50 requests per second. If inference takes about 10 ms of CPU time per request, one worker process can do at most 1 / 0.010 = 100 requests per second, so at peak it is busy 50% of the time. That sounds comfortable, and the next section shows why 50% is about as busy as you should let it get.

Compare the batch alternative for the same model. Scoring 2,000,000 existing customers at 0.2 ms each (vectorised scoring is much cheaper per row than a request) takes 2,000,000 × 0.0002 s = 400 s, under 7 minutes on one core, once a night. For existing customers who receive pre-approved offers, that is the right tool. For new applicants, who cannot be pre-scored, it is not.

Percentiles, not averages, are the unit of a budget. A service with a mean latency of 40 ms can still have a p99 of 400 ms, and the users behind that 1% are real. Tails also compound. If a page calls 10 services in parallel and each is slow on 1% of calls, the page is slow whenever any of them is: 1 − 0.99¹⁰ = 1 − 0.904 = **9.6%** of page loads.`,
        check: {
          q: `A page calls 5 independent services in parallel; each exceeds its latency target on 2% of calls. On roughly what fraction of page loads is at least one call slow?`,
          options: [
            "2%",
            "10%",
            "9.6%",
            "0.4%",
          ],
          answer: 2,
          why: `1 − 0.98⁵ = 1 − 0.904 = 0.096. Tail latencies compound across fan-out, which is why each service needs a tighter target than the page.`,
        },
      },
      {
        h: "Utilisation, queues and Little's law",
        md: `Latency is not just the time to compute a prediction. It includes time spent **waiting** for a worker, and waiting is what grows without warning.

Let λ (lambda) be the arrival rate in requests per second and μ (mu) the service rate of one worker: how many requests it could finish per second if it never idled. The **utilisation** is

ρ = λ / μ

the fraction of time the worker is busy (rho, between 0 and 1 for a stable system). If ρ ≥ 1, requests arrive faster than they can be served and the queue grows forever.

The simplest queueing model, M/M/1 (random arrivals, random service times, one worker), gives the mean time a request spends in the system, waiting plus service, as

W = 1 / (μ − λ)

With μ = 100 per second (10 ms per request):

| arrival rate λ | utilisation ρ | mean time in system W |
|---|---|---|
| 50 / s | 0.50 | 1 / 50 = 20 ms |
| 80 / s | 0.80 | 1 / 20 = 50 ms |
| 90 / s | 0.90 | 1 / 10 = 100 ms |
| 95 / s | 0.95 | 1 / 5 = 200 ms |

The service time never changed: it is 10 ms throughout. The extra latency is all queueing, and it grows sharply as ρ approaches 1. Real traffic is burstier than this model, which makes the curve worse, not better. This is why capacity planning targets utilisation well below 100%, often around 50 to 70% at peak for latency-sensitive services.

**Little's law** links three averages for any stable system:

L = λ × W

where L is the average number of requests in the system (waiting or being served). At 500 requests per second with a mean latency of 20 ms, L = 500 × 0.020 = 10 requests are in flight on average. The law is useful in both directions: from measured concurrency and throughput you can infer latency, and from a latency target and expected traffic you can size connection pools and worker counts.`,
        check: {
          q: `Using W = 1 / (μ − λ) with μ = 200 requests per second, what is the mean time in system at λ = 180?`,
          options: [
            "5 ms",
            "20 ms",
            "50 ms",
            "0.9 ms",
          ],
          answer: 2,
          why: "μ − λ = 20 per second, so W = 1/20 s = 50 ms, ten times the 5 ms service time.",
        },
      },
      {
        h: "Dynamic batching: trading waiting for throughput",
        md: `Many models, especially neural networks on GPUs, are far more efficient in batches. Running 32 inputs through the network takes much less than 32 times as long as running one, because the hardware processes them in parallel. A useful approximation for one batch of b requests is

service time = base + per_item × b

where **base** is the fixed cost of a call (launching the computation, moving weights through caches) and **per_item** is the marginal cost of one more input. If base = 8 ms and per_item = 0.5 ms, one request costs 8.5 ms, but 32 requests cost 8 + 16 = 24 ms, or 0.75 ms each.

**Dynamic batching** collects requests as they arrive and sends them to the model together. Two settings control it: the **maximum batch size** B and the **maximum wait** w, the longest the oldest request may wait for the batch to fill. A batch is dispatched when it is full or when its oldest request has waited w, whichever comes first, and only when the model is free. Serving systems expose exactly these knobs; NVIDIA Triton Inference Server's dynamic batcher, for example, has preferred batch sizes and a maximum queue delay.

Work one example by hand with B = 2, w = 5 ms, base = 4 ms, per_item = 1 ms, and requests arriving at 0, 1, 2 and 10 ms.

- The first batch opens at 0. The second request arrives at 1, filling it. Service takes 4 + 2 = 6 ms, from 1 to 7. Latencies: 7 − 0 = **7** and 7 − 1 = **6** ms.
- The next batch opens with the request from time 2, deadline 2 + 5 = 7. Nothing else arrives by 7, and the model becomes free at 7, so it runs alone from 7 to 7 + 5 = 12. Latency 12 − 2 = **10** ms.
- The request at 10 waits its full 5 ms for a partner that never comes, runs from 15 to 20, latency **10** ms.

Total model busy time is 6 + 5 + 5 = 16 ms for four requests. The last request shows the cost of batching at low traffic: it waited 5 ms for nothing. At high traffic batches fill quickly and the wait is short. The right settings depend on traffic, which is why you simulate them against realistic arrival patterns before choosing, as you will in the practice exercise.

The interesting comparison is at load. At 500 requests per second with base = 8 ms and per_item = 0.5 ms, a server that processes requests one at a time needs 8.5 ms each but receives a new one every 2 ms on average: ρ = 4.25, and the queue grows without bound. Batching the same traffic in groups of 16 to 32 brings the per-request cost under the 2 ms arrival gap, and the system becomes stable with p99 latency in the tens of milliseconds.`,
        figure: {
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
<defs><marker id="m23a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<line x1="60" y1="230" x2="590" y2="230" marker-end="url(#m23a)"/>
<text x="596" y="234" fill="currentColor" stroke="none">ms</text>
<line x1="60" y1="225" x2="60" y2="235"/><text x="60" y="252" text-anchor="middle" fill="currentColor" stroke="none">0</text>
<line x1="185" y1="225" x2="185" y2="235"/><text x="185" y="252" text-anchor="middle" fill="currentColor" stroke="none">5</text>
<line x1="310" y1="225" x2="310" y2="235"/><text x="310" y="252" text-anchor="middle" fill="currentColor" stroke="none">10</text>
<line x1="435" y1="225" x2="435" y2="235"/><text x="435" y="252" text-anchor="middle" fill="currentColor" stroke="none">15</text>
<line x1="560" y1="225" x2="560" y2="235"/><text x="560" y="252" text-anchor="middle" fill="currentColor" stroke="none">20</text>
<text x="20" y="64" fill="currentColor" stroke="none">arrive</text>
<circle cx="60" cy="60" r="6" fill="var(--fig-accent)"/><circle cx="85" cy="60" r="6" fill="var(--fig-accent)"/>
<circle cx="110" cy="60" r="6" fill="var(--fig-accent-2)"/><circle cx="310" cy="60" r="6" fill="var(--fig-soft)"/>
<text x="20" y="144" fill="currentColor" stroke="none">model</text>
<rect x="85" y="125" width="150" height="30" rx="4" fill="var(--fig-accent)"/><text x="160" y="145" text-anchor="middle" fill="#fff" stroke="none">batch of 2</text>
<rect x="235" y="125" width="125" height="30" rx="4" fill="var(--fig-accent-2)"/><text x="297" y="145" text-anchor="middle" fill="currentColor" stroke="none">batch of 1</text>
<rect x="435" y="125" width="125" height="30" rx="4" fill="var(--fig-soft)"/><text x="497" y="145" text-anchor="middle" fill="currentColor" stroke="none">batch of 1</text>
<line x1="310" y1="90" x2="435" y2="90" stroke-dasharray="4 3"/><text x="372" y="84" text-anchor="middle" fill="currentColor" stroke="none">waits w = 5</text>
<line x1="110" y1="100" x2="235" y2="100" stroke-dasharray="4 3"/><text x="172" y="116" text-anchor="middle" fill="currentColor" stroke="none">waits for model</text>
<text x="60" y="200" fill="currentColor" stroke="none">latencies: 7, 6, 10, 10 ms   busy time: 16 ms</text>
</svg>`,
          caption: `Dynamic batching with B = 2, w = 5 ms, base 4 ms and 1 ms per item. The first two requests share a batch; the third waits for the model to free up; the last waits the full 5 ms for a partner that never arrives.`,
        },
        check: {
          q: `With base = 8 ms and per_item = 0.5 ms, what is the model time per request for a full batch of 16?`,
          options: [
            "8.5 ms",
            "1.0 ms",
            "0.5 ms",
            "16 ms",
          ],
          answer: 1,
          why: `A batch of 16 takes 8 + 0.5 × 16 = 16 ms, which is 1.0 ms per request, against 8.5 ms when served one at a time.`,
        },
      },
      {
        h: "Code: an online service and a batch job",
        md: `Level 1 built a small FastAPI service with input validation. A production version adds three things: the model is loaded **once at startup** from the registry, the endpoint accepts **a small batch** of inputs so callers and the model can use batching, and there is a **health endpoint** for the load balancer.

~~~python
from contextlib import asynccontextmanager

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_URI = "models:/loan-default@champion"
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = mlflow.sklearn.load_model(MODEL_URI)   # once, not per request
    yield
    state.clear()

app = FastAPI(lifespan=lifespan)

class Application(BaseModel):
    age: int = Field(ge=18, le=100)
    income: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    credit_score: int = Field(ge=300, le=850)

class ScoreRequest(BaseModel):
    items: list[Application] = Field(min_length=1, max_length=256)

@app.get("/health")
def health():
    return {"ok": "model" in state}

@app.post("/score")
def score(req: ScoreRequest):
    X = pd.DataFrame([a.model_dump() for a in req.items])
    p = state["model"].predict_proba(X)[:, 1]
    return {"p_default": [round(float(v), 4) for v in p], "model": MODEL_URI}
~~~

Run it with **uvicorn main:app --host 0.0.0.0 --port 8000 --workers 2**. Each worker is a separate process with its own copy of the model, which is how you use several CPU cores with a CPU-bound model. The endpoint is a plain def, not async def: FastAPI runs plain functions in a thread pool, so a slow prediction does not block the event loop that accepts new connections. Pydantic rejects invalid inputs with a 422 response before the model sees them, and the max_length cap protects the service from one caller sending a million rows.

The batch job for the same model is simpler and often more valuable. It reads a partition in chunks so memory stays bounded, scores each chunk with one vectorised call, and writes the results with the model version attached:

~~~python
import mlflow.sklearn
import pandas as pd
import pyarrow.parquet as pq

FEATURES = ["age", "income", "loan_amount", "credit_score"]
model = mlflow.sklearn.load_model("models:/loan-default@champion")

parts = []
pf = pq.ParquetFile("applications/date=2026-12-20/part-0.parquet")
for rb in pf.iter_batches(batch_size=100_000, columns=["loan_id"] + FEATURES):
    chunk = rb.to_pandas()
    chunk["p_default"] = model.predict_proba(chunk[FEATURES])[:, 1]
    parts.append(chunk[["loan_id", "p_default"]])

scores = pd.concat(parts, ignore_index=True).assign(model_version="7", scored_for="2026-12-20")
scores.to_parquet("scores/date=2026-12-20/scores.parquet", index=False)
~~~

Before the scores are published, the same validation ideas from the previous lesson apply: the row count should match the input, every score should lie in [0, 1], and the score distribution should be close to yesterday's. Batch serving gives you this chance to check every prediction before anyone acts on it; online serving does not.`,
      },
      {
        h: "Choosing, and keeping the online path safe",
        md: `A compact way to decide:

| situation | serving pattern |
|---|---|
| entities known in advance, daily freshness is enough | batch, written to a table or cache |
| inputs only exist at request time, a user or payment is waiting | online |
| events must trigger action within seconds, nobody is blocked | streaming |
| a large candidate set plus fresh context | hybrid: batch candidates, online re-ranking |

Recommendation systems are the classic hybrid. Scoring every product for every user on every page view is too slow, so a batch job produces a few hundred candidates per user overnight, and an online model re-ranks them using the current session in a few milliseconds.

If you go online, design for failure, because the model service will sometimes be slow or down:

- **Timeouts at the caller.** The application waits at most, say, 150 ms for a score. A hung model must not hang the checkout.
- **A fallback.** When the call times out or fails, use a simple rule, a cached batch score or a conservative default (for credit, "refer to manual review" rather than "approve"). Decide the fallback with the business owner; it is part of the product.
- **Load shedding and limits.** Cap request sizes and concurrency so a traffic spike degrades gracefully instead of pushing utilisation past 1.
- **Caching.** If the same entity is scored repeatedly with the same inputs, cache the result for a short time.
- **Measure at the caller.** Latency seen by the client includes the network and queueing. Record p50, p95 and p99 there, not only inside the service.
- **Log predictions.** Log the inputs, output and model version for each request (subject to privacy rules), so you can monitor drift and later join predictions to outcomes.`,
      },
      {
        h: "Pitfalls, and where each pattern is used",
        md: `**Building online serving when batch would do.** An always-on service with autoscaling, alerts and an on-call rota is a real cost. If the decision is made once a day, score once a day.

**Budgeting by averages.** A mean of 30 ms says little about the slowest 1% of requests. Set and monitor percentile targets.

**Running hot.** Sizing for 90% utilisation at peak looks efficient on a spreadsheet and produces long queues in practice. Leave headroom.

**Loading the model per request.** Deserialising a model on every call adds tens or hundreds of milliseconds. Load once per worker at startup.

**Training-serving skew in features.** The online path often computes features with different code from the batch training path, and the two drift apart. Share feature code, or use a feature store (a Level 3 topic), and test parity on saved rows as in Level 1.

**Stale batch scores without a flag.** If the nightly job fails, yesterday's scores remain. That is usually the right fallback, but consumers must be able to see the scores' date.

In **medicine**, most risk models (readmission, deterioration on a ward, no-show prediction for clinics) are batch or near-real-time: scores refresh every hour or night and appear in a worklist, and clinicians are not blocked waiting on them. Imaging models that support a radiologist reading a scan are closer to online, with latency budgets of seconds rather than milliseconds. In **finance**, card-fraud checks run online inside the payment authorisation, with tight budgets and a conservative fallback, while marketing propensity and collections prioritisation are batch. In **e-commerce**, search ranking and recommendations are hybrids, and demand forecasting is batch.`,
      },
    ],
    caseStudy: {
      title: "A lender adds real-time scoring without giving up batch",
      domain: "business",
      md: `A consumer lender scored its existing customers nightly for pre-approved personal-loan offers. The batch job scored 3.2 million customers in 22 minutes on a small cluster, validated the score distribution, and wrote results to a table read by the marketing system. It had run for two years with two incidents, both caught by validation before any offer went out.

The problem was new applicants. About 30% of applications came from people with no existing relationship, and they had no score. They went to manual review, which took a median of two days, and roughly a quarter abandoned their application while waiting.

The team built an online service for new applicants only, keeping the batch job for existing customers. The product requirement was a decision within 1 second at p99 for the whole page; the model call was given 250 ms p99 at the caller. The team measured each stage on a staging environment under realistic load: credit-bureau lookup p99 of 120 ms (outside their control), feature assembly 15 ms, model inference 6 ms for a gradient-boosted model, and network and serialisation 20 ms. The sum, 161 ms, left 89 ms of headroom.

Peak traffic was 40 applications per second. One worker process handled about 160 inference calls per second, so the team ran four workers across two machines, putting peak utilisation per worker near 6% for inference and leaving the bureau call as the dominant cost. Because the bureau sometimes stalled, the caller enforced a 250 ms timeout with a fallback of "refer to manual review", exactly the previous behaviour, so a failure could never be worse than the old process.

After launch, p99 latency at the caller was 190 ms, the fallback fired on 0.8% of applications (almost all bureau timeouts), and median time to a decision for new applicants fell from two days to under a second for the 70% that the model could approve or decline with confidence. The batch job kept running unchanged. When the team retrained the model, both paths loaded the same registry alias, and a parity test on 1,000 saved applications confirmed that batch and online scores matched to six decimal places.`,
    },
    mistakes: [
      `Choosing online serving by default. Start from freshness, entity enumeration and who is waiting; use batch whenever they allow.`,
      `Setting latency targets on the mean. Budget and monitor p95 and p99 measured at the caller.`,
      `Sizing servers for high utilisation. Queueing delay grows sharply as utilisation approaches 1; plan for headroom at peak.`,
      `No timeout or fallback on the caller side. Agree a conservative fallback with the business owner and enforce a timeout.`,
      `Loading the model inside the request handler. Load once per worker at startup and expose a health check.`,
      `Tuning dynamic batching on average traffic only. Simulate with realistic bursts and low-traffic periods, where the maximum wait dominates.`,
    ],
    interview: [
      {
        q: "How do you decide between batch and real-time serving?",
        a: `I ask whether the prediction needs inputs that only exist at request time, whether the entities can be listed in advance, and whether someone is blocked waiting. If yesterday's data is enough and the entities are known, batch is cheaper, simpler and can be validated before use. If not, online, with a latency budget. Often the answer is a hybrid: batch candidates or base scores, adjusted online with fresh context.`,
      },
      {
        q: `Your service's average latency is fine but users complain about slowness. What do you look at?`,
        a: `Tail percentiles measured at the caller, not the mean inside the service. Then queueing: utilisation at peak, worker count, request size distribution, and slow dependencies such as feature lookups. I would also check fan-out, since a page calling many services is slow whenever any of them is, and look for periodic stalls such as garbage collection or cold caches.`,
      },
      {
        q: "Explain dynamic batching and its main trade-off.",
        a: `The server groups requests that arrive close together and runs them through the model as one batch, which is much cheaper per item on GPUs and vectorised CPUs. It dispatches when the batch is full or the oldest request has waited a maximum time. Larger batches and longer waits raise throughput and lower cost per prediction but add queueing delay, especially at low traffic when batches do not fill. You tune the two settings against a latency percentile target using realistic traffic.`,
      },
      {
        q: "What is Little's law and how would you use it?",
        a: `L = λW: average items in the system equals arrival rate times average time in the system, for any stable system. At 400 requests per second and 25 ms average latency there are 10 requests in flight on average, which tells me the concurrency the service and its connection pools must support. Rearranged, it lets me estimate latency from measured concurrency and throughput.`,
      },
      {
        q: "The model service goes down during checkout. What should happen?",
        a: `The caller should hit its timeout quickly and apply a pre-agreed fallback, such as a cached batch score, a simple rule, or routing to manual review, chosen with the business so that failure is safe. Requests and fallbacks should be logged and alerted on, and the service should have health checks so the load balancer stops sending traffic to unhealthy instances.`,
      },
    ],
    keyPoints: [
      `Batch serving precomputes predictions for known entities on a schedule; online serving computes them per request; streaming sits between.`,
      `Freshness of inputs, whether entities can be enumerated, and who is waiting decide the pattern; prefer batch when they allow.`,
      `Latency budgets are written in percentiles and split across stages, with headroom for rare slow events.`,
      `Queueing delay grows sharply as utilisation ρ = λ/μ approaches 1; Little's law L = λW links throughput, latency and concurrency.`,
      `Dynamic batching trades a bounded wait for much cheaper per-item compute; tune batch size and maximum wait against a percentile target.`,
      "Online paths need caller timeouts, safe fallbacks, request limits and prediction logging.",
    ],
    quiz: [
      {
        q: "Which use case most clearly needs online serving?",
        options: [
          "Weekly churn scores for all subscribers",
          "A fraud check that must approve or block a card payment as it happens",
          "Monthly demand forecasts per store",
          "Ranking a fixed list of hospital patients each morning",
        ],
        answer: 1,
        why: `The payment is blocked until the answer arrives and the inputs (amount, merchant, time) exist only at that moment.`,
      },
      {
        q: `One worker serves 100 requests per second at most. Traffic rises from 60 to 90 per second. Under the M/M/1 model, how does mean time in system change?`,
        options: [
          "From 25 ms to 100 ms",
          "From 10 ms to 10 ms",
          "From 16.7 ms to 11.1 ms",
          "From 40 ms to 90 ms",
        ],
        answer: 0,
        why: `W = 1/(μ − λ): 1/40 s = 25 ms at 60 per second, 1/10 s = 100 ms at 90 per second. Service time is unchanged; queueing quadruples latency.`,
      },
      {
        q: `A service handles 200 requests per second with an average latency of 50 ms. On average, how many requests are in flight?`,
        options: [
          "4",
          "10",
          "250",
          "0.25",
        ],
        answer: 1,
        why: "Little's law: L = λW = 200 × 0.05 = 10.",
      },
      {
        q: "With dynamic batching, why can latency be worse at low traffic than at high traffic?",
        options: [
          "The model runs slower at night",
          `Batches do not fill, so requests wait up to the maximum wait for partners that do not arrive`,
          "GPUs cool down",
          "Little's law stops holding",
        ],
        answer: 1,
        why: `At high traffic batches fill almost immediately. At low traffic the maximum wait is often reached, adding that delay to every request.`,
      },
      {
        q: `Why should a FastAPI prediction endpoint that calls a CPU-bound scikit-learn model usually be declared with def rather than async def?`,
        options: [
          "async def is not allowed for POST",
          `FastAPI runs plain def endpoints in a thread pool, so a long prediction does not block the event loop`,
          "def is faster to type",
          "Pydantic validation only works with def",
        ],
        answer: 1,
        why: `Blocking CPU work inside async def holds up the event loop for every other request on that worker. A plain def is run in a worker thread.`,
      },
      {
        q: "A team adds the p99 of each stage of a request to set a budget. What is this approach?",
        options: [
          "Exactly the p99 of the total",
          "A common, conservative way to budget, which should still include headroom",
          "Wrong; budgets must use means",
          "Only valid for batch jobs",
        ],
        answer: 1,
        why: `Adding per-stage p99s is the usual rule of thumb for budgeting. The total still needs headroom for rare events such as retries and pauses.`,
      },
      {
        q: "What is the main advantage of batch serving over online serving for monitoring?",
        options: [
          "Batch models are more accurate",
          "The full set of predictions can be validated before anyone uses them",
          "Batch jobs never fail",
          "Batch serving needs no model registry",
        ],
        answer: 1,
        why: `A batch of scores can be checked for row count, range and distribution before publication; an online prediction is used the moment it is made.`,
      },
    ],
    practice: {
      type: "code",
      prompt: `Simulate a dynamic batcher on one model worker and choose settings under a latency budget.

**simulate(arrivals, max_batch, max_wait, base_ms, per_item_ms)** returns **(latencies, busy_ms)**: a numpy array of per-request latency in ms (in sorted-arrival order) and the total time the model was busy. Rules, starting from the oldest waiting request at time t:
- the batch would close when it is full (the arrival time of its max_batch-th request) if that is no later than t + max_wait, otherwise at t + max_wait;
- it actually starts at the later of that close time and the time the model becomes free;
- it contains every waiting request that has arrived by the start time, up to max_batch;
- it takes base_ms + per_item_ms × (batch size); each request's latency is finish time minus its arrival.

**best_config(arrivals, configs, budget_ms, base_ms, per_item_ms)** takes a list of (max_batch, max_wait) pairs and returns the pair whose p99 latency (np.percentile(lat, 99)) is within budget and whose busy time is smallest (ties: lower p99). Return None if no pair meets the budget.

Check yourself with the hand example from the lesson: arrivals [0, 1, 2, 10], B = 2, w = 5, base 4, per item 1 gives latencies [7, 6, 10, 10] and busy time 16.`,
      starter: `import numpy as np


def simulate(arrivals, max_batch, max_wait, base_ms, per_item_ms):
    t = sorted(arrivals)
    # walk through the requests, forming one batch at a time
    raise NotImplementedError


def best_config(arrivals, configs, budget_ms, base_ms, per_item_ms):
    raise NotImplementedError
`,
      tests: `lat, busy = simulate([0, 1, 2, 10], max_batch=2, max_wait=5, base_ms=4, per_item_ms=1)
assert np.allclose(lat, [7, 6, 10, 10]), f'hand example latencies: {lat}'
assert busy == 16, f'hand example busy time: {busy}'
lat, busy = simulate([0, 0, 0], max_batch=1, max_wait=0, base_ms=2, per_item_ms=1)
assert np.allclose(lat, [3, 6, 9]), 'batch size 1 is a plain FIFO queue'
lat, _ = simulate([5, 0], max_batch=1, max_wait=0, base_ms=1, per_item_ms=0)
assert np.allclose(sorted(lat), [1, 1]), 'sort the arrivals first'
rng = np.random.default_rng(7)
arrivals = np.cumsum(rng.exponential(2.0, 2000))   # about 500 requests per second
configs = [(1, 0), (4, 1), (8, 2), (16, 5), (32, 10), (32, 30), (64, 40), (128, 100)]
lat1, _ = simulate(arrivals, 1, 0, 8.0, 0.5)
assert np.percentile(lat1, 99) > 1000, 'without batching this server cannot keep up'
assert best_config(arrivals, configs, 50, 8.0, 0.5) == (32, 30)
assert best_config(arrivals, configs, 30, 8.0, 0.5) == (32, 10)
assert best_config(arrivals, configs, 5, 8.0, 0.5) is None
print('All tests passed!')
`,
    },
    reading: [
      {
        title: "FastAPI documentation",
        by: "Sebastián Ramírez and contributors",
        note: "Request models, lifespan events, and the concurrency notes on def versus async def.",
      },
      {
        title: "The Tail at Scale",
        by: "Jeffrey Dean and Luiz André Barroso, Communications of the ACM, 2013",
        note: "Why tail latency dominates in fan-out systems and how large services manage it.",
      },
      {
        title: "Site Reliability Engineering",
        by: "B. Beyer, C. Jones, J. Petoff, N. R. Murphy (O'Reilly, 2016)",
        note: "Service level objectives, load shedding and handling overload.",
      },
      {
        title: "Designing Machine Learning Systems",
        by: "Chip Huyen (O'Reilly, 2022)",
        note: "Batch versus online prediction and the hybrid patterns used in practice.",
      },
    ],
  },
  "mle-2-4": {
    minutes: 45,
    objectives: [
      `Explain the difference between an image and a container, and what a container does and does not isolate`,
      `Predict which layers Docker rebuilds after a change, and order a Dockerfile so ML dependencies stay cached`,
      "Write a multi-stage, non-root serving image with a health check and a .dockerignore",
      `Configure a containerised model at run time: environment variables, CPU and memory limits, thread counts, GPUs`,
      "Decide whether to bake a model into the image or load it at start-up",
    ],
    prerequisites: [
      "mle-1-2",
      "mle-1-4",
      "mle-2-3",
    ],
    sections: [
      {
        h: "What a container gives you",
        md: `In Level 1 you pinned Python packages with a lockfile and noted that a lockfile does not pin Python itself, the system libraries or the operating system. A container image pins all of those. This lesson is about building such images well for ML, and running them correctly.

Two words are often used loosely, so fix them first.

- An **image** is a read-only package: a filesystem (operating system files, Python, your libraries, your code, perhaps your model) plus metadata such as the default command, environment variables and the port the service listens on. Images are built from a **Dockerfile** and stored in a **registry**. They are identified by a name and tag, such as loan-api:1.4.0, and, exactly, by a content digest.
- A **container** is a running instance of an image: a process (or a few) on a host, with its own view of the filesystem, network and process list, and with limits on CPU and memory. You can run many containers from one image.

A container is **not a virtual machine**. It shares the host's operating-system kernel and is isolated by kernel features (namespaces for what it can see, control groups for what it can use). That is why containers start in well under a second and add little overhead, and also why some things leak through: the kernel version, and for GPUs the host's driver.

For ML work this gives you three concrete benefits.

1. **The same environment everywhere.** The image you tested in CI is byte-for-byte the image that runs in production. "It worked on my laptop" stops being a category of bug.
2. **A deployable unit.** Orchestrators such as Kubernetes, and managed services on every major cloud, accept an image and run it. Your serving code, its dependencies and its start command travel together.
3. **A record.** An image digest recorded next to a model version (as in the Level 1 reproducibility case) lets you rerun the exact serving or training environment years later, provided you keep the image.`,
      },
      {
        h: "Images are layers: a cache worked by hand",
        md: `Each instruction in a Dockerfile that changes the filesystem (FROM, RUN, COPY, ADD) produces a **layer**: the set of files it added or changed. An image is the stack of its layers. When you rebuild, Docker reuses a cached layer if nothing it depends on has changed, and rebuilds it otherwise.

Take this Dockerfile for a model service. The times are the build times you might see for each step on a laptop; they are illustrative, but their relative sizes are typical of ML images, where installing libraries dominates.

| # | instruction | build time |
|---|---|---|
| 1 | FROM python:3.12-slim | (pulled once) |
| 2 | RUN apt-get install libgomp1 | 20 s |
| 3 | COPY requirements.lock . | under 1 s |
| 4 | RUN pip install -r requirements.lock | 90 s |
| 5 | COPY app/ ./app/ | under 1 s |
| 6 | COPY model/ ./model/ | 2 s |

**You edit app/main.py.** Layers 1 to 4 are unchanged, so they are reused. Layer 5 copies files whose contents changed, so it is rebuilt, and every layer after it is rebuilt too, because each layer sits on top of the previous one. Rebuild time: about 3 seconds.

**You add a package to requirements.lock.** Layer 3 changes, so layers 3 to 6 rebuild: about 93 seconds. That is unavoidable and rare.

**Now the common mistake.** Suppose step 3 were COPY . . (copy the whole project) followed directly by the pip install. Every code edit changes the copied files, so the pip install layer is invalidated and re-run on every build: 90 seconds or more each time. A team building 30 times a day spends 30 × 90 s = 2,700 s, or 45 minutes, waiting for packages it already had. In CI, where caches are often colder, the cost is larger.

The rule of thumb follows directly: **order instructions from least to most frequently changed.** System packages, then the lockfile and its install, then code, then (if you bake it in) the model, or the model before the code if the model changes less often than the code in your project.`,
        figure: {
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
<defs><marker id="m24a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<text x="160" y="24" text-anchor="middle" fill="currentColor" stroke="none">After editing app/main.py</text>
<rect x="40" y="240" width="240" height="30" rx="4" fill="var(--fig-soft)"/><text x="160" y="260" text-anchor="middle" fill="currentColor" stroke="none">1 base image  (cached)</text>
<rect x="40" y="205" width="240" height="30" rx="4" fill="var(--fig-soft)"/><text x="160" y="225" text-anchor="middle" fill="currentColor" stroke="none">2 system packages  (cached)</text>
<rect x="40" y="170" width="240" height="30" rx="4" fill="var(--fig-soft)"/><text x="160" y="190" text-anchor="middle" fill="currentColor" stroke="none">3 lockfile  (cached)</text>
<rect x="40" y="135" width="240" height="30" rx="4" fill="var(--fig-soft)"/><text x="160" y="155" text-anchor="middle" fill="currentColor" stroke="none">4 pip install  (cached, 90 s saved)</text>
<rect x="40" y="100" width="240" height="30" rx="4" fill="var(--fig-accent)"/><text x="160" y="120" text-anchor="middle" fill="#fff" stroke="none">5 app code  (rebuilt)</text>
<rect x="40" y="65" width="240" height="30" rx="4" fill="var(--fig-accent)"/><text x="160" y="85" text-anchor="middle" fill="#fff" stroke="none">6 model  (rebuilt)</text>
<text x="480" y="24" text-anchor="middle" fill="currentColor" stroke="none">With COPY . . before pip install</text>
<rect x="360" y="240" width="240" height="30" rx="4" fill="var(--fig-soft)"/><text x="480" y="260" text-anchor="middle" fill="currentColor" stroke="none">1 base image  (cached)</text>
<rect x="360" y="205" width="240" height="30" rx="4" fill="var(--fig-soft)"/><text x="480" y="225" text-anchor="middle" fill="currentColor" stroke="none">2 system packages  (cached)</text>
<rect x="360" y="170" width="240" height="30" rx="4" fill="var(--fig-accent)"/><text x="480" y="190" text-anchor="middle" fill="#fff" stroke="none">3 whole project  (rebuilt)</text>
<rect x="360" y="135" width="240" height="30" rx="4" fill="var(--fig-accent-2)"/><text x="480" y="155" text-anchor="middle" fill="currentColor" stroke="none">4 pip install  (rebuilt, 90 s)</text>
<line x1="20" y1="270" x2="20" y2="70" marker-end="url(#m24a)"/><text x="14" y="60" fill="currentColor" stroke="none">later</text>
</svg>`,
          caption: `Layers stack from the base image upwards. The first changed layer and everything above it are rebuilt. Copying the whole project before installing dependencies forces the slow install to rerun on every code edit.`,
        },
        check: {
          q: "In the six-step Dockerfile, you change only a file under model/. Which steps rebuild?",
          options: [
            "All six",
            "Steps 4 to 6",
            "Only step 6",
            "Steps 5 and 6",
          ],
          answer: 2,
          why: `Step 6 is the first instruction whose inputs changed and it is the last one, so only it rebuilds. The app code layer below it is unchanged and reused.`,
        },
      },
      {
        h: "The cache rule and the size rule",
        md: `Two rules explain nearly every surprise people have with Docker builds.

**The cache rule.** Number the instructions 1 … n. Layer i is reused from cache if and only if

1. layer i − 1 was reused (every layer depends on the one below it), and
2. instruction i is textually the same as when the cached layer was built, and
3. for COPY and ADD, the contents of the copied files have the same checksum as before.

So the first instruction that misses the cache, call it k, forces rebuilding of layers k, k + 1, …, n. Note what rule 2 does not check: a RUN instruction is compared by its text, not by what it would download. RUN pip install pandas will be reused from cache even after a new pandas release, because the text did not change. That is one more reason to install from a lockfile with exact versions: the file's checksum changes exactly when the versions do.

**The size rule.** The size of an image is roughly the sum of the sizes of its layers. A file added in one layer and deleted in a later one still occupies space, because the earlier layer is part of the image; the deletion only hides it. Two consequences:

- Clean up **in the same RUN instruction** that created the mess. For system packages that means installing and removing the package index in one command: apt-get update, apt-get install, then rm -rf /var/lib/apt/lists/*, joined with &&. For pip it means --no-cache-dir, so the download cache is never written to the layer.
- Use a **multi-stage build** when you need heavy tools only to build something. Compilers, headers and build caches live in a first stage; the final stage copies only the result. The tools never enter the final image's layers at all.

Why does size matter for ML? Images with deep-learning frameworks and CUDA libraries commonly run to several gigabytes. Every new node in an autoscaling group must pull the image before it can serve, so a large image means slower scale-up exactly when traffic is rising. Smaller images also contain fewer packages with known vulnerabilities to patch.`,
        check: {
          q: `A Dockerfile has RUN pip download big-wheel.whl in one instruction and RUN rm big-wheel.whl in the next. Does the image shrink?`,
          options: [
            "Yes, because the file no longer exists in the final container",
            `No: it stays in the earlier layer; delete it in the same RUN`,
            "Yes, as long as pip runs with --no-cache-dir in the first step",
            "Only on Linux hosts, where deleted files free space in layers",
          ],
          answer: 1,
          why: `Layers are additive. A later deletion hides the file but the layer that added it is still part of the image.`,
        },
      },
      {
        h: "Code: a production serving image",
        md: `Here is a serving image for the FastAPI service from the previous lesson. It uses two stages: the first builds a virtual environment, the second copies only that environment, the code and the model into a clean base.

~~~dockerfile
# ---- build stage: tools needed only to install packages ----
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \\
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

# ---- runtime stage: what actually ships ----
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH"
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \\
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY model/ ./model/
COPY app/ ./app/
RUN useradd --create-home --uid 10001 appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \\
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
~~~

Line by line, the choices that matter:

- **Pinned base and lockfile.** python:3.12-slim fixes the Python minor version; for strict reproducibility pin the digest (python:3.12-slim@sha256:…), as Level 1 discussed. The lockfile pins every Python package.
- **libgomp1** is the GNU OpenMP runtime. Some ML wheels, LightGBM's for example, expect to find it on the system, and slim images do not include it. Install only what your packages actually need.
- **build-essential only in the build stage.** Compilers are needed if any package builds from source, but they never reach the runtime image.
- **PYTHONUNBUFFERED=1** sends logs straight to stdout, where the container platform collects them.
- **Non-root user.** If the service is compromised, the attacker does not hold root inside the container.
- **HEALTHCHECK** uses Python rather than curl, because slim images do not ship curl. Orchestrators such as Kubernetes ignore it and use their own probes, but it helps with plain Docker.
- **Exec-form CMD** (a JSON list) runs uvicorn as the main process, so it receives stop signals directly and shuts down cleanly.

Keep the build context small with a **.dockerignore** next to the Dockerfile. Without one, Docker sends your whole directory to the builder, including data and experiment folders that may be gigabytes:

~~~text
.git
data/
mlruns/
notebooks/
**/__pycache__
.env
~~~

Build, run with limits, and publish:

~~~bash
docker build -t loan-api:1.4.0 .
docker run --rm -p 8000:8000 --cpus 2 --memory 2g -e OMP_NUM_THREADS=1 loan-api:1.4.0
docker tag loan-api:1.4.0 registry.example.com/ml/loan-api:1.4.0
docker push registry.example.com/ml/loan-api:1.4.0
~~~

The .env line in .dockerignore matters more than it looks. Secrets such as database passwords or API keys must never be copied into an image: anyone who can pull the image can read every layer. Pass them at run time from the platform's secret store.`,
      },
      {
        h: "Running models in containers",
        md: `An image fixes what is installed. Several important choices are made when the container runs.

**Configuration through environment variables.** The same image should run in staging and production with different settings: the model URI or alias, the tracking server address, log level, number of workers. Read them with os.environ in the application and give sensible defaults. Build once, configure per environment.

**CPU and memory limits.** --cpus 2 limits the container to the equivalent of two cores; --memory 2g makes the kernel kill the container if it exceeds 2 GB. In Kubernetes the same ideas are resource requests and limits. Size memory from measurement: the model in memory, times the number of worker processes (each uvicorn worker holds its own copy), plus a margin for request data.

**Threads versus the CPU limit.** Numerical libraries (OpenBLAS, MKL, OpenMP used by scikit-learn and gradient-boosting libraries, PyTorch's intra-op pool) choose how many threads to start, and they may base that on the number of cores on the host rather than on your CPU limit. On a 64-core machine with a 2-CPU limit, each worker can start dozens of threads that fight over two cores' worth of time, and latency gets worse, not better. Set thread counts explicitly: OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS as environment variables, or torch.set_num_threads in code. A good starting point for a latency-sensitive service is workers × threads per worker ≈ CPU limit, then measure.

**Bake the model in, or load at start-up?** Two patterns are common.

| | model baked into the image | model loaded at start-up |
|---|---|---|
| what identifies a release | the image digest alone | image digest plus model URI |
| start-up | fast, no network dependency | needs registry access; slower cold start for large models |
| image size | grows with the model | stays small |
| rebuilds | one per model version | one image serves many model versions |

Baking in gives the simplest, most reproducible unit and suits small and medium models in regulated settings. Loading at start-up from the registry suits large models, frequent retraining and platforms that serve many models with one image. Either way, the running service should report both the image version and the model version, for example in its health response and in every prediction log.`,
        check: {
          q: `A container has a 4-CPU limit and runs 4 uvicorn workers. Each worker's numerical library starts 32 threads. What is the likely effect and fix?`,
          options: [
            "Faster inference, because more threads always means more work done at once",
            `Oversubscription and worse latency; set OMP_NUM_THREADS=1 for each worker`,
            "The container is given 128 CPUs, one for each thread, so nothing needs fixing",
            "Docker refuses to start the container until the number of threads is reduced",
          ],
          answer: 1,
          why: `128 busy threads competing for 4 CPUs of quota cause context switching and throttling. Matching workers × threads to the CPU limit is the usual starting point.`,
        },
      },
      {
        h: "GPUs in containers",
        md: `Deep-learning serving and training often need a GPU, and containers handle this with a split of responsibilities.

- The **host** provides the NVIDIA kernel driver and the NVIDIA Container Toolkit, which makes GPUs visible to containers.
- The **image** provides the user-space libraries: the CUDA runtime, cuDNN, and a framework build compiled against them. Framework wheels for PyTorch, for example, bundle the CUDA libraries they need; alternatively you start from one of NVIDIA's CUDA base images.
- At run time you request GPUs: docker run --gpus all … with plain Docker, or a GPU resource request in Kubernetes.

The constraint that bites is **driver compatibility**: the host driver must be new enough for the CUDA version inside the image. An image built against a recent CUDA release can fail to initialise the GPU on a host with an older driver, with an error that appears only at run time. Record the CUDA version in the image tag or labels, and check the driver version of your GPU nodes before upgrading the framework.

Inside the code, check rather than assume. A service that silently falls back to CPU when the GPU is not visible will pass a health check and then run ten or a hundred times slower:

~~~python
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU expected but not visible: check --gpus and the host driver")
device = torch.device("cuda")
model.to(device).eval()
~~~

GPU images are large, often several gigabytes, which makes the layer-ordering and multi-stage advice above more valuable: the framework layer should change rarely and stay cached on the nodes that pull it.`,
      },
      {
        h: "Pitfalls, and where containers matter",
        md: `**Using latest.** FROM python or FROM python:latest means a different base image whenever upstream publishes one. Pin a version tag at least, and a digest when reproducibility matters.

**Copying everything early.** COPY . . before installing dependencies reruns the install on every code change. Copy the lockfile, install, then copy code.

**Running as root.** The default user in most base images is root. Create a user and switch to it with USER.

**Secrets in layers.** Copying a .env or a credentials file into an image, even if a later step deletes it, leaves it readable in the earlier layer. Use .dockerignore and runtime secrets.

**Forgetting the start command.** An image without CMD or ENTRYPOINT relies on whoever runs it to know the command. Put the command in the image so it is versioned with the code.

**Ignoring CPU limits inside the process.** Libraries may size thread pools from the host's cores. Set thread counts explicitly and measure under the real limit.

In **regulated industries** such as banking and healthcare, the image digest is part of the record of what produced a decision: model reviewers can be shown the exact environment, and it can be re-run during an audit or a complaint. In **hospitals**, models are often deployed on-premises into environments where internet access is restricted; a self-contained image with the model baked in, scanned and approved once, is far easier to get through change control than an install script. In **technology and retail companies** running many models, a common pattern is one standard serving image per framework, maintained by a platform team, into which each model is loaded at start-up, so that security patches are applied once rather than per model.`,
      },
    ],
    caseStudy: {
      title: "Shrinking a clinical imaging model image to speed up scale-out",
      domain: "medicine",
      md: `A hospital group's imaging team served a chest X-ray triage model, a convolutional network that prioritises studies for radiologist review, on a small Kubernetes cluster with GPU nodes. Studies arrive in bursts after morning clinics, and the cluster added GPU nodes when the queue grew.

The original image had grown by accretion. It started from a full CUDA development image, installed Jupyter and plotting libraries that the training team used, copied the whole repository (including 3.1 GB of sample DICOM files kept for tests), and baked in the 210 MB model. The image was 14.6 GB. A new node took a median of 6 minutes 40 seconds to pull it before the first study could be scored, so during morning bursts the queue's 95th-percentile wait rose from under 2 minutes to over 9.

The team rebuilt the image in four steps:

1. A **.dockerignore** excluded data/, notebooks/ and .git. The sample DICOM files moved to the test job, which mounted them at run time. Saved 3.1 GB.
2. A **multi-stage build** compiled one image-decoding extension in a development stage and copied only the built package into a slim runtime stage based on a CUDA runtime image rather than the development one. Saved about 5.2 GB.
3. **Training-only packages** (Jupyter, plotting, experiment tools) were removed from the serving lockfile, which became a separate, smaller file. Saved about 1.4 GB.
4. Layers were **reordered** so the framework and CUDA libraries came first and the model and code last, so a model update changed only the top 210 MB layer.

The final image was 4.7 GB. Because the large framework layers rarely changed, nodes that had run any previous version already had them cached, and a model update pulled only the changed top layers. Median pull time on a fresh node fell to 2 minutes 5 seconds, and on a warm node to about 15 seconds. During morning bursts, the 95th-percentile queue wait stayed under 3 minutes. The team also added a start-up check that the GPU was visible, after discovering during the rebuild that one node pool had an outdated driver and had been silently scoring on CPU.`,
    },
    mistakes: [
      `Using an unpinned or latest base image. Pin a version tag, and a digest when the image is part of a reproducibility record.`,
      `Copying the whole project before installing dependencies. Copy the lockfile, install, then copy code, so code edits keep the install layer cached.`,
      `Deleting files in a later layer and expecting the image to shrink. Clean up in the same RUN, use --no-cache-dir, and use multi-stage builds.`,
      `Shipping secrets or data in the build context. Add a .dockerignore and pass secrets at run time.`,
      `Running as root and without a CMD. Add a non-root USER and an exec-form CMD so the image runs safely and predictably.`,
      `Letting numerical libraries oversubscribe CPUs inside a limited container. Set OMP_NUM_THREADS and related variables and measure latency under the real limit.`,
    ],
    interview: [
      {
        q: "What is the difference between a Docker image and a container?",
        a: `An image is an immutable, layered filesystem plus metadata (default command, environment, exposed ports), built from a Dockerfile and stored in a registry. A container is a running instance of an image: isolated processes sharing the host kernel, with their own filesystem view, network and resource limits. Many containers can run from one image.`,
      },
      {
        q: "How does Docker layer caching work, and how do you use it in an ML project?",
        a: `Each filesystem-changing instruction creates a layer. A layer is reused if the layer below was reused and the instruction, plus for COPY the checksums of the copied files, is unchanged; the first miss rebuilds everything above it. In ML projects dependency installation is the slowest step, so I copy only the lockfile, install, and then copy code and model, keeping the install cached across code edits.`,
      },
      {
        q: "Should the model be baked into the serving image?",
        a: `It depends. Baking it in makes the image digest a complete identifier of the release, avoids a network dependency at start-up and suits small to medium models in regulated settings. Loading it at start-up from a registry keeps images small and lets one image serve many models, which suits large models and frequent retraining. Either way the service should report both image and model versions.`,
      },
      {
        q: `Your containerised scikit-learn service is slower in production than on your laptop, despite similar hardware. What would you check?`,
        a: `CPU limits versus thread counts first: libraries may start one thread per host core and oversubscribe the container's quota, causing throttling. I would set OMP_NUM_THREADS and related variables, check worker count, memory limits and swapping, compare library versions and BLAS builds between environments, and measure latency under the production limits.`,
      },
      {
        q: "What do you need for a container to use a GPU?",
        a: `An NVIDIA driver and the NVIDIA Container Toolkit on the host, CUDA user-space libraries in the image compatible with that driver, and a GPU request at run time, such as --gpus all or a Kubernetes GPU resource. The code should check that the GPU is visible at start-up rather than silently falling back to CPU.`,
      },
    ],
    keyPoints: [
      `An image is a layered, read-only package; a container is a running instance that shares the host kernel.`,
      `The first changed layer and everything above it are rebuilt; order instructions from least to most frequently changed.`,
      `Layers are additive: clean up in the same RUN, use --no-cache-dir, and use multi-stage builds to keep tools out of the final image.`,
      `Pin the base image, install from a lockfile, run as a non-root user, set an exec-form CMD, and keep secrets and data out with .dockerignore.`,
      `Configure at run time with environment variables; set CPU and memory limits and matching thread counts.`,
      `GPUs need a host driver and the NVIDIA Container Toolkit; the image's CUDA version must be compatible with the driver.`,
      `Baking the model in gives a self-contained release; loading at start-up keeps one image for many models.`,
    ],
    quiz: [
      {
        q: "Why does a container start much faster than a virtual machine?",
        options: [
          "It uses its own smaller kernel that boots faster than a full one",
          `It shares the host kernel and starts processes, with no OS to boot`,
          "It skips loading Python and other runtimes until they are actually needed",
          "It runs only a single thread, so there is less to set up at start",
        ],
        answer: 1,
        why: `Containers are isolated processes on the host kernel. There is no guest operating system to boot.`,
      },
      {
        q: `Your Dockerfile has RUN pip install pandas (no version). Upstream releases a new pandas. You rebuild without changing anything. What do you get?`,
        options: [
          "The new pandas, because pip always installs the latest release",
          "The cached layer with old pandas: the instruction is unchanged",
          "A build error, because two versions of pandas now conflict",
          "Both versions of pandas, installed side by side in the image",
        ],
        answer: 1,
        why: `RUN layers are matched by instruction text. Install from a lockfile so a version change changes the copied file and invalidates the cache intentionally.`,
      },
      {
        q: "Which change is most likely to make an image smaller?",
        options: [
          "Adding RUN rm -rf /root/.cache as the very last instruction of the Dockerfile",
          `A build stage for compilers, copying only the built environment to a slim stage`,
          "Adding more COPY instructions so that each file gets its own small separate layer",
          "Using the latest tag instead of a version tag, because newer images are leaner",
        ],
        answer: 1,
        why: `A multi-stage build keeps build tools out of the final image's layers entirely. Deleting in a later layer does not remove earlier data.`,
      },
      {
        q: `A service image is used in staging and production with different model aliases. How should the alias be supplied?`,
        options: [
          "Build two images",
          "Hard-code it and edit before each deploy",
          "As an environment variable at run time",
          "In a file baked into the image",
        ],
        answer: 2,
        why: `Build once and configure per environment. The image stays identical across environments, which is the point of testing it in staging.`,
      },
      {
        q: "Why does the example HEALTHCHECK use python -c with urllib instead of curl?",
        options: [
          "curl is slower to start than Python for a single request",
          "Slim Python images lack curl, and Python is already there",
          "urllib parses the JSON reply, which curl cannot do at all",
          "Docker does not allow curl inside a HEALTHCHECK command",
        ],
        answer: 1,
        why: `Installing curl only for a health check adds a package and a layer; the interpreter is already there.`,
      },
      {
        q: `A GPU image works on new nodes but fails to initialise the GPU on an older node pool. What is the most likely cause?`,
        options: [
          "The model file was corrupted while being copied to the older nodes",
          "The host driver is too old for the CUDA version in the image",
          "The container runs as a non-root user, which cannot open the GPU",
          "The image is too small to hold the GPU libraries the older nodes need",
        ],
        answer: 1,
        why: `The driver lives on the host and must support the CUDA version the image was built against.`,
      },
      {
        q: `Each uvicorn worker loads a 600 MB, because the workers share one copy of the model model. You run 4 workers. Roughly what memory limit is a sensible starting point?`,
        options: [
          "600 MB",
          "About 2.4 GB plus a margin for requests and the runtime",
          "150 MB per worker, because the model is split four ways",
          "No limit at all, so the workers can never run out of memory",
        ],
        answer: 1,
        why: `Each worker process holds its own copy: 4 × 600 MB = 2.4 GB, plus headroom. Measure and adjust.`,
      },
    ],
    practice: {
      type: "code",
      prompt: `Write a small Dockerfile linter for the rules in this lesson. **lint_dockerfile(text)** returns a **sorted list** of issue codes (each at most once):

- **'unpinned-base'**: a FROM image has no tag or uses the tag latest. An image pinned by digest (it contains @sha256:) is fine. Careful: in registry.local:5000/python the 5000 is a port, not a tag.
- **'pip-cache'**: a RUN containing pip install lacks --no-cache-dir.
- **'copy-before-install'**: a COPY whose first argument is . appears before the first RUN containing pip install.
- **'runs-as-root'**: the final stage (after the last FROM) has no USER instruction, or its last USER is root or 0.
- **'no-cmd'**: there is no CMD or ENTRYPOINT.

Ignore blank lines and lines starting with #. Instructions are case-insensitive. A line ending in a backslash continues on the next line; in the code, chr(92) is the backslash character, which saves you from escaping it.`,
      starter: `def parse(text):
    # return a list of (INSTRUCTION, args) pairs
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            word, _, args = line.partition(' ')
            out.append((word.upper(), args))
    return out


def lint_dockerfile(text):
    issues = set()
    # check each rule here
    return sorted(issues)
`,
      tests: `BS = chr(92)
GOOD = f"""
# serving image
FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir {BS}
    -r requirements.txt
COPY . .
RUN useradd --create-home app
USER app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
"""
BAD = """
FROM python
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8000
"""
assert lint_dockerfile(GOOD) == [], f'clean file flagged: {lint_dockerfile(GOOD)}'
assert lint_dockerfile(BAD) == ['copy-before-install', 'no-cmd', 'pip-cache', 'runs-as-root', 'unpinned-base'], lint_dockerfile(BAD)
assert 'unpinned-base' in lint_dockerfile(GOOD.replace('python:3.12-slim', 'python:latest'))
assert 'unpinned-base' not in lint_dockerfile(GOOD.replace('python:3.12-slim', 'registry.local:5000/py@sha256:abc123'))
assert 'unpinned-base' in lint_dockerfile(GOOD.replace('python:3.12-slim', 'registry.local:5000/python'))
assert 'runs-as-root' in lint_dockerfile(GOOD.replace('USER app', 'USER root'))
two_stage = "FROM python:3.12 AS build" + chr(10) + "USER app" + chr(10) + GOOD.replace('USER app', '')
assert 'runs-as-root' in lint_dockerfile(two_stage), 'only USER lines in the final stage count'
assert 'pip-cache' in lint_dockerfile(GOOD.replace(' --no-cache-dir', ''))
assert lint_dockerfile(GOOD.replace('CMD', 'ENTRYPOINT')) == []
assert lint_dockerfile(GOOD.lower().replace('python:3.12-slim', 'python:3.12-slim')) == [], 'instructions are case-insensitive'
print('All tests passed!')
`,
    },
    reading: [
      {
        title: "Docker documentation: Dockerfile reference and build best practices",
        by: "Docker Inc.",
        note: `The authoritative description of instructions, the build cache, multi-stage builds and .dockerignore.`,
      },
      {
        title: "NVIDIA Container Toolkit documentation",
        by: "NVIDIA",
        note: "How GPUs are exposed to containers and the driver requirements for CUDA images.",
      },
      {
        title: "Kubernetes documentation: Resource management for pods and containers",
        by: "The Kubernetes project",
        note: "Requests, limits and how CPU quotas are enforced, which explains thread oversubscription.",
      },
    ],
  },
};
