// ML engineering project: a model registry and a CI evaluation gate. See content/PROJECT_SPEC.md.

export default {
  id: 'proj-model-ci-gate',
  course: 'mle',
  title: 'A model registry and CI gate for a credit model',
  domain: 'finance',
  level: 'Advanced',
  minutes: 140,
  roles: ['ML engineer', 'MLOps engineer', 'Model risk analyst'],
  skills: [
    'Content-addressed model versioning with SHA-256 hashes',
    'Required metadata and data fingerprints for lineage',
    'Champion vs challenger evaluation on a frozen holdout',
    'Slice metrics and a fairness check in the release gate',
    'Generating a model card from evaluation results',
    'Promotion and rollback through registry aliases with an audit log',
  ],
  trend: `Regulated teams in lending, insurance and health cannot ship a model because a notebook says it is better. They run every candidate through an automated gate in CI that compares it with the model in production on the same frozen data, on every important slice, and records the decision. Registries such as MLflow and Vertex AI Model Registry hold the versions; the gate logic is usually the team's own code, which is what you write here.`,
  brief: `You are an ML engineer at a consumer lender. The credit-risk team retrains its repayment model every month. Last year a retrained model scored better overall but worse for one region, it went live, and the issue only surfaced in a complaint review. Nobody could say which exact artifact had been serving, or what data trained it.

Your stakeholder, Daniel Okafor, head of model risk, has set the rules for any model that reaches production:

1. Every artifact is **versioned by its content hash** and carries required metadata: owner, features, parameters, a fingerprint of its training data, intended use and limitations.
2. A candidate is compared with the **current production model** on a fixed holdout that is never used for training, overall and on every slice with enough rows.
3. The gate checks **fairness** across age groups and refuses models that use age directly.
4. Every candidate gets a **model card**, whether it passes or fails.
5. Promotion moves a **production alias**, and **rollback** is one call that restores the previous version. Every action is in an audit log.

The data is synthetic and the figures are illustrative; the approval threshold, fairness limits and slice tolerances are examples of policy, not recommendations. In a real system the registry is MLflow or a cloud registry and the gate runs in GitHub Actions or a similar CI service; here both are plain Python so you can see every decision.`,
  data: `**make_applications(n, seed)** in the setup generates loan applications with np.random.default_rng: age (19 to 70) and age_group (under_30 or 30_plus), region (east, north, south, west, with north the smallest), income_k, debt_ratio, late_payments and tenure_months, and the label **repaid**. Repayment depends on income, debt ratio, late payments and tenure, not on age; younger applicants have slightly lower incomes. **TRAIN** has 4,000 rows (seed 1) and **HOLDOUT** 2,000 (seed 99). The setup also trains **prod_model** on PROD_FEATURES = ['income_k', 'debt_ratio'], and defines **train(data, features, C)**, **REQUIRED_METADATA** and **meta_for(features)**, which builds a complete metadata dict.`,
  steps: [
    { h: 'Step 1: content-addressed versions in a registry',
      md: `A version number alone tells you nothing about what is deployed. A hash of the artifact's bytes does: if two artifacts have the same SHA-256, they are the same model.

Write:

- **artifact_hash(model)**: the SHA-256 hex digest of pickle.dumps(model).
- **data_fingerprint(df)**: the SHA-256 hex digest of pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes(). It changes if any value, or the row order, changes.
- **new_registry()**: returns {'versions': {}, 'aliases': {}, 'audit': []}.
- **register(registry, name, model, metadata)**: raise ValueError if any key in REQUIRED_METADATA is missing. If a version of this name already has the same hash, return that entry unchanged. Otherwise append and return a new entry {'name', 'version' (1, 2, ...), 'sha256', 'metadata', 'model'} and add {'action': 'register', 'name', 'version'} to the audit list.

Finish with **registry = new_registry()** and **v1 = register(registry, 'credit-risk', prod_model, meta_for(PROD_FEATURES))**.

**What a senior engineer checks:** that registering the same bytes twice is a no-op, so a retried CI job cannot create phantom versions; that metadata is validated at registration, not at incident time; and that pickle is only ever loaded from your own registry, because unpickling untrusted bytes runs arbitrary code. Pickle bytes also depend on library versions, so record those versions in production metadata.`,
      setup: `import hashlib
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

REGIONS = ['east', 'north', 'south', 'west']

def make_applications(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.integers(19, 71, n)
    region = rng.choice(REGIONS, n, p=[0.3, 0.1, 0.35, 0.25])
    income_k = np.round(rng.lognormal(3.9, 0.35, n) * (0.85 + 0.005 * np.minimum(age - 19, 30)), 1)
    debt_ratio = np.round(rng.beta(2, 5, n), 3)
    late_payments = rng.poisson(0.6, n)
    tenure_months = np.round(rng.exponential(30, n))
    logit = (1.6 + 0.03 * (income_k - 50) - 4.0 * (debt_ratio - 0.3)
             - 0.9 * late_payments + 0.01 * (tenure_months - 30))
    repaid = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({'age': age, 'age_group': np.where(age < 30, 'under_30', '30_plus'),
                         'region': region, 'income_k': income_k, 'debt_ratio': debt_ratio,
                         'late_payments': late_payments, 'tenure_months': tenure_months,
                         'repaid': repaid})

def train(data, features, C=1.0):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500))
    return model.fit(data[features], data['repaid'])

TRAIN = make_applications(4000, seed=1)
HOLDOUT = make_applications(2000, seed=99)
PROD_FEATURES = ['income_k', 'debt_ratio']
prod_model = train(TRAIN, PROD_FEATURES)

REQUIRED_METADATA = ['owner', 'features', 'params', 'train_data', 'intended_use', 'limitations']

def meta_for(features, C=1.0):
    return {'owner': 'credit-risk-ml', 'features': list(features), 'params': {'C': C},
            'train_data': data_fingerprint(TRAIN),
            'intended_use': 'Rank personal-loan applicants by probability of repayment for human-reviewed decisions.',
            'limitations': 'Trained on synthetic applications; not validated for small-business loans.'}
`,
      starter: `def artifact_hash(model):
    return ''

def data_fingerprint(df):
    return ''

def new_registry():
    return {'versions': {}, 'aliases': {}, 'audit': []}

def register(registry, name, model, metadata):
    return {}

registry = new_registry()
v1 = register(registry, 'credit-risk', prod_model, meta_for(PROD_FEATURES))
`,
      tests: `assert v1['version'] == 1 and v1['name'] == 'credit-risk' and v1['model'] is prod_model
assert v1['sha256'] == hashlib.sha256(pickle.dumps(prod_model)).hexdigest()
assert artifact_hash(train(TRAIN, PROD_FEATURES)) == v1['sha256'], 'same data and params give the same bytes'
assert artifact_hash(train(TRAIN, PROD_FEATURES, C=0.01)) != v1['sha256']
fp = data_fingerprint(TRAIN)
assert len(fp) == 64 and fp == data_fingerprint(TRAIN.copy())
t = TRAIN.copy()
t.loc[0, 'income_k'] += 0.1
assert data_fingerprint(t) != fp
r = new_registry()
a = register(r, 'm', prod_model, meta_for(PROD_FEATURES))
b = register(r, 'm', train(TRAIN, PROD_FEATURES), meta_for(PROD_FEATURES))
assert a is b and len(r['versions']['m']) == 1, 'same bytes must not create a new version'
c = register(r, 'm', train(TRAIN, PROD_FEATURES, C=0.01), meta_for(PROD_FEATURES, C=0.01))
assert c['version'] == 2 and [x['action'] for x in r['audit']] == ['register', 'register']
bad = meta_for(PROD_FEATURES)
del bad['intended_use']
try:
    register(r, 'm', train(TRAIN, ['income_k']), bad)
    raise AssertionError('missing metadata must raise ValueError')
except ValueError:
    pass
assert len(r['versions']['m']) == 2
print('All tests passed!')
`,
    },
    { h: 'Step 2: evaluate on the frozen holdout, overall and by slice',
      md: `Write **evaluate(model, data, features, slice_cols=('region', 'age_group'), protected='age_group', threshold=0.7)** returning:

- **overall**: {'n', 'auc', 'approval_rate'}, where AUC is roc_auc_score of repaid against the predicted probability of repayment, and approval_rate is the share of rows with probability at or above threshold (the lending policy's cutoff).
- **slices**: one entry per value of each slice column, keyed "column=value" (values sorted), with the same three metrics.
- **fairness**: {'attribute': protected, 'approval_ratio', 'tpr_gap'}. approval_ratio is the lowest group approval rate divided by the highest. tpr_gap is the largest minus the smallest approval rate among applicants who actually repaid, the true positive rate per group.

Then create **prod_eval = evaluate(prod_model, HOLDOUT, PROD_FEATURES)**.

Why these two fairness numbers. The approval ratio is the idea behind the "four-fifths rule" in US employment guidelines: a group selected at under 80 percent of the most-selected group's rate is a warning sign. The TPR gap is the "equal opportunity" criterion: people who would repay should be approved at similar rates whatever their group. They can disagree, and no single number settles fairness; the gate makes the trade-off visible and reviewable.

**What a senior engineer checks:** that the holdout is frozen and fingerprinted (if it changes between runs, the comparison means nothing), that AUC is computed on probabilities rather than on 0/1 decisions, and that slice sizes are reported next to slice metrics. The north region has under 200 rows, so its AUC is noisy.`,
      starter: `def evaluate(model, data, features, slice_cols=('region', 'age_group'), protected='age_group', threshold=0.7):
    p = model.predict_proba(data[features])[:, 1]
    return {'overall': {}, 'slices': {}, 'fairness': {}}

prod_eval = evaluate(prod_model, HOLDOUT, PROD_FEATURES)
`,
      tests: `p = prod_model.predict_proba(HOLDOUT[PROD_FEATURES])[:, 1]
y = HOLDOUT['repaid'].to_numpy()
o = prod_eval['overall']
assert o['n'] == 2000 and abs(o['auc'] - roc_auc_score(y, p)) < 1e-12
assert abs(o['approval_rate'] - (p >= 0.7).mean()) < 1e-12
assert set(prod_eval['slices']) == {'region=east', 'region=north', 'region=south', 'region=west', 'age_group=30_plus', 'age_group=under_30'}
assert sum(prod_eval['slices']['region=' + r]['n'] for r in REGIONS) == 2000
k = (HOLDOUT['region'] == 'north').to_numpy()
assert abs(prod_eval['slices']['region=north']['auc'] - roc_auc_score(y[k], p[k])) < 1e-12
young = (HOLDOUT['age_group'] == 'under_30').to_numpy()
rates = [(p[young] >= 0.7).mean(), (p[~young] >= 0.7).mean()]
tprs = [(p[young & (y == 1)] >= 0.7).mean(), (p[~young & (y == 1)] >= 0.7).mean()]
f = prod_eval['fairness']
assert f['attribute'] == 'age_group'
assert abs(f['approval_ratio'] - min(rates) / max(rates)) < 1e-12 and abs(f['tpr_gap'] - abs(tprs[0] - tprs[1])) < 1e-12
assert evaluate(prod_model, HOLDOUT, PROD_FEATURES, threshold=0.0)['overall']['approval_rate'] == 1.0
print('All tests passed!')
`,
    },
    { h: 'Step 3: the gate',
      md: `Write **gate(cand, prod, cand_meta, policy=POLICY)** returning **(passed, reasons)**, where reasons is a list of machine-readable codes and passed is True only if it is empty. Define

~~~python
POLICY = {'min_auc_delta': 0.0, 'max_slice_drop': 0.02, 'min_slice_n': 100,
          'min_approval_ratio': 0.8, 'max_tpr_gap': 0.1, 'forbidden_features': ['age', 'age_group']}
~~~

Add, in this order:

1. "forbidden_feature:<f>" for each candidate feature in forbidden_features,
2. "overall_auc" if candidate AUC minus production AUC is below min_auc_delta,
3. "slice_auc:<slice>" for each slice with at least min_slice_n rows where production AUC minus candidate AUC exceeds max_slice_drop,
4. "fairness:approval_ratio" if below min_approval_ratio, and "fairness:tpr_gap" if above max_tpr_gap.

Then train the challenger: **CAND_FEATURES = PROD_FEATURES + ['late_payments', 'tenure_months']**, **cand_model = train(TRAIN, CAND_FEATURES)**, **cand_meta = meta_for(CAND_FEATURES)**, **cand_eval = evaluate(cand_model, HOLDOUT, CAND_FEATURES)** and **decision = gate(cand_eval, prod_eval, cand_meta)**.

The slice rule is the one that would have caught last year's incident: a candidate can win overall while losing badly on a region. Slices below min_slice_n are skipped, not silently passed; the model card shows them so a reviewer can judge.

**What a senior engineer checks:** that removing age from the inputs does not remove the question. Income and tenure correlate with age, so the fairness metrics still have to be measured on outcomes. A forbidden-feature rule is necessary but never sufficient.`,
      starter: `POLICY = {'min_auc_delta': 0.0, 'max_slice_drop': 0.02, 'min_slice_n': 100,
          'min_approval_ratio': 0.8, 'max_tpr_gap': 0.1, 'forbidden_features': ['age', 'age_group']}

def gate(cand, prod, cand_meta, policy=POLICY):
    return True, []

CAND_FEATURES = PROD_FEATURES + ['late_payments', 'tenure_months']
cand_model = train(TRAIN, CAND_FEATURES)
cand_meta = meta_for(CAND_FEATURES)
cand_eval = evaluate(cand_model, HOLDOUT, CAND_FEATURES)
decision = gate(cand_eval, prod_eval, cand_meta)
`,
      tests: `import copy
assert decision == (True, []), decision
assert cand_eval['overall']['auc'] > prod_eval['overall']['auc'] + 0.03
assert gate(prod_eval, cand_eval, meta_for(PROD_FEATURES))[1][0] == 'overall_auc'
c = copy.deepcopy(cand_eval)
c['slices']['region=west']['auc'] = prod_eval['slices']['region=west']['auc'] - 0.05
ok, why = gate(c, prod_eval, cand_meta)
assert not ok and why == ['slice_auc:region=west'], why
c['slices']['region=west']['n'] = 50
assert gate(c, prod_eval, cand_meta) == (True, []), 'small slices are not gated'
c = copy.deepcopy(cand_eval)
c['fairness']['approval_ratio'] = 0.7
c['fairness']['tpr_gap'] = 0.15
assert gate(c, prod_eval, cand_meta)[1] == ['fairness:approval_ratio', 'fairness:tpr_gap']
ok, why = gate(cand_eval, prod_eval, meta_for(CAND_FEATURES + ['age']))
assert not ok and why == ['forbidden_feature:age'], why
print('All tests passed!')
`,
    },
    { h: 'Step 4: generate the model card',
      md: `A model card (Mitchell and colleagues, "Model Cards for Model Reporting", 2019) is a short document that travels with a model: what it is for, what it was trained on, how it performs and for whom, and where it should not be used. Generate it from the evaluation so it can never drift from the numbers.

Write **model_card(entry, ev, decision)** returning a markdown string, lines joined with newline characters, in this order:

- "# Model card: <name> v<version>", then "**Artifact:** sha256 <first 12 hex chars>"
- "## Intended use" followed by metadata intended_use
- "## Training data" followed by "Fingerprint <first 12 chars of train_data>"
- "## Features" followed by the features joined with ", "
- "## Evaluation" followed by the table header "| slice | n | AUC | approval rate |", the separator "|---|---|---|---|", then one row for overall and one per slice, formatted like "| region=north | 188 | 0.800 | 0.644 |" (three decimals)
- "## Fairness" followed by "Attribute age_group: approval ratio 0.910, TPR gap 0.023" (your numbers, three decimals)
- "## Gate decision" followed by "PASS" or "FAIL", then one "- <reason>" line per reason
- "## Limitations" followed by metadata limitations

Put a blank line before each "##" heading. Then **cand_entry = register(registry, 'credit-risk', cand_model, cand_meta)** and **card = model_card(cand_entry, cand_eval, decision)**.

**What a senior engineer checks:** that failed candidates get a card too. The record of what was rejected and why is exactly what a model-risk reviewer or auditor asks for.`,
      starter: `def model_card(entry, ev, decision):
    return '# Model card'

cand_entry = register(registry, 'credit-risk', cand_model, cand_meta)
card = model_card(cand_entry, cand_eval, decision)
`,
      tests: `lines = card.splitlines()
assert cand_entry['version'] == 2
assert lines[0] == '# Model card: credit-risk v2' and ('**Artifact:** sha256 ' + cand_entry['sha256'][:12]) in lines
heads = [l for l in lines if l.startswith('## ')]
assert heads == ['## Intended use', '## Training data', '## Features', '## Evaluation', '## Fairness', '## Gate decision', '## Limitations'], heads
assert 'Fingerprint ' + data_fingerprint(TRAIN)[:12] in lines
assert 'income_k, debt_ratio, late_payments, tenure_months' in lines
o = cand_eval['overall']
assert '| overall | 2000 | %.3f | %.3f |' % (o['auc'], o['approval_rate']) in lines
for name, m in cand_eval['slices'].items():
    assert '| %s | %d | %.3f | %.3f |' % (name, m['n'], m['auc'], m['approval_rate']) in lines, name
i = lines.index('## Gate decision')
assert lines[i + 1] == 'PASS' and lines[i - 1] == ''
f = cand_eval['fairness']
assert 'Attribute age_group: approval ratio %.3f, TPR gap %.3f' % (f['approval_ratio'], f['tpr_gap']) in lines
fail = model_card(cand_entry, cand_eval, (False, ['slice_auc:region=west', 'fairness:tpr_gap'])).splitlines()
j = fail.index('## Gate decision')
assert fail[j + 1:j + 4] == ['FAIL', '- slice_auc:region=west', '- fairness:tpr_gap']
print('All tests passed!')
`,
    },
    { h: 'Step 5: promotion and rollback through an alias',
      md: `Serving code should never ask for "version 7". It asks for the **production alias**, and the registry decides what that points to. Promotion and rollback then become pointer moves that take effect without redeploying the service. MLflow's registry works this way:

~~~python
from mlflow import MlflowClient
import mlflow

client = MlflowClient()
client.set_registered_model_alias("credit-risk", "production", 2)
model = mlflow.pyfunc.load_model("models:/credit-risk@production")
~~~

Write:

- **promote(registry, name, version, decision)**: raise ValueError if decision[0] is False and KeyError if the version does not exist. Otherwise, in registry['aliases'][name] (create {'production': None, 'history': []} if absent), push the current production version onto history (if there is one), set production to version, and append {'action': 'promote', 'name', 'version', 'previous'} to the audit log.
- **rollback(registry, name)**: raise ValueError if history is empty; otherwise pop the last version from history into production, append {'action': 'rollback', 'name', 'version' (the restored one), 'previous'} and return the restored version.
- **load_production(registry, name)**: the model object of the production version.

Then promote version 1 with **(True, [])** (the first model has nothing to compare against; record that it was bootstrapped), and promote cand_entry's version with decision.

**What a senior engineer checks:** that a failed gate cannot be bypassed by calling promote directly, that rollback is tested before it is needed, and that the audit log records the previous version, so "what was serving at 14:00 on the 3rd?" has an answer.`,
      starter: `def promote(registry, name, version, decision):
    registry['aliases'][name] = {'production': version, 'history': []}

def rollback(registry, name):
    return None

def load_production(registry, name):
    return None

promote(registry, 'credit-risk', 1, (True, []))
promote(registry, 'credit-risk', cand_entry['version'], decision)
`,
      tests: `import copy
a = registry['aliases']['credit-risk']
assert a['production'] == 2 and a['history'] == [1], a
assert load_production(registry, 'credit-risk') is cand_model
assert [x['action'] for x in registry['audit']] == ['register', 'register', 'promote', 'promote']
assert registry['audit'][-1] == {'action': 'promote', 'name': 'credit-risk', 'version': 2, 'previous': 1}
r = copy.deepcopy(registry)
try:
    promote(r, 'credit-risk', 1, (False, ['overall_auc']))
    raise AssertionError('a failed gate must raise ValueError')
except ValueError:
    pass
try:
    promote(r, 'credit-risk', 9, (True, []))
    raise AssertionError('unknown version must raise KeyError')
except KeyError:
    pass
assert r['aliases']['credit-risk']['production'] == 2
assert rollback(r, 'credit-risk') == 1 and r['aliases']['credit-risk'] == {'production': 1, 'history': []}
assert r['audit'][-1] == {'action': 'rollback', 'name': 'credit-risk', 'version': 1, 'previous': 2}
try:
    rollback(r, 'credit-risk')
    raise AssertionError('rollback with no history must raise ValueError')
except ValueError:
    pass
print('All tests passed!')
`,
    },
    { h: 'Step 6: the CI job',
      md: `Put the pieces together as the function a CI pipeline calls after every training run. Write **ci_run(registry, name, model, metadata, holdout)** that:

1. registers the model (a retrained identical model returns the existing entry),
2. evaluates the current production model (using the features in its own metadata) and the candidate on holdout,
3. runs the gate, stores the model card in the entry under **'card'**,
4. promotes the candidate if it passed and is not already in production,
5. returns {'version', 'passed', 'reasons', 'promoted'}.

Then simulate a month in which the team had to roll back: call **rollback(registry, 'credit-risk')**, so version 1 is serving again. Run two training jobs and collect their results in a list **results**: first a retrained challenger, ci_run(registry, 'credit-risk', train(TRAIN, CAND_FEATURES), meta_for(CAND_FEATURES), HOLDOUT); then a model that adds age, with **AGE_FEATURES = CAND_FEATURES + ['age']**.

The first should be recognised as the existing version 2 and re-promoted; the second should be registered as version 3, receive a FAIL card, and never serve.

**What a senior engineer checks:** that the CI job is deterministic and idempotent (run it twice, get the same registry), that it never trains on the holdout, and that a red gate fails the pipeline with the reasons in the log. In GitHub Actions that means exiting non-zero so the merge is blocked.`,
      starter: `def ci_run(registry, name, model, metadata, holdout):
    entry = register(registry, name, model, metadata)
    return {'version': entry['version'], 'passed': True, 'reasons': [], 'promoted': True}

results = []
`,
      tests: `assert results[0] == {'version': 2, 'passed': True, 'reasons': [], 'promoted': True}, results[0]
assert results[1]['version'] == 3 and not results[1]['passed'] and not results[1]['promoted']
assert 'forbidden_feature:age' in results[1]['reasons']
assert registry['aliases']['credit-risk']['production'] == 2
assert len(registry['versions']['credit-risk']) == 3
v3 = registry['versions']['credit-risk'][2]
assert v3['card'].splitlines()[0] == '# Model card: credit-risk v3' and 'FAIL' in v3['card'].splitlines()
assert 'PASS' in registry['versions']['credit-risk'][1]['card'].splitlines()
assert [x['action'] for x in registry['audit']][-3:] == ['rollback', 'promote', 'register']
again = ci_run(registry, 'credit-risk', train(TRAIN, CAND_FEATURES), meta_for(CAND_FEATURES), HOLDOUT)
assert again == {'version': 2, 'passed': True, 'reasons': [], 'promoted': False}, 'already in production'
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Shows the registry contents: each version with its hash, metadata, gate decision and card, and the audit log of promotions and the rollback.',
    'Explains the holdout discipline: frozen, fingerprinted, never trained on, and the same for champion and challenger.',
    'Presents slice metrics with their sizes and argues for the min_slice_n and max_slice_drop values chosen.',
    'Discusses the two fairness metrics, how they can disagree, and why dropping age from the features does not settle the question.',
    'Describes how the same gate would run in CI against a real registry, and what happens when it fails.',
  ],
  stretch: [
    'Replace the fixed slice tolerance with a bootstrap confidence interval for the AUC difference on each slice, and only fail when the interval lies entirely below the tolerance.',
    'Add a shadow stage: the candidate scores live traffic alongside production for a week, and promotion also requires agreement and calibration checks on that traffic.',
    'Add a calibration check (Brier score or expected calibration error) to the gate, since an approval threshold relies on calibrated probabilities.',
    'At production scale: log models to MLflow with mlflow.sklearn.log_model, register them, run the gate in a GitHub Actions job, and move the production alias with set_registered_model_alias only from that job.',
  ],
  tools: ['MLflow Model Registry', 'GitHub Actions', 'Vertex AI Model Registry', 'Amazon SageMaker Model Registry', 'Fairlearn', 'DVC'],
};
