// Portfolio project (course 'ai'): clinical referral-note triage with de-identification, calibration and abstention.
export default {
  id: 'proj-clinical-notes-nlp',
  course: 'ai',
  title: 'Clinical note triage: de-identify, route, and know when to ask a human',
  domain: 'medicine',
  level: 'Intermediate',
  minutes: 150,
  roles: ['NLP engineer', 'Clinical data scientist', 'Machine learning engineer'],
  skills: [
    'Rule-based de-identification of free text with regular expressions',
    'TF-IDF features and a linear text classifier in a Pipeline',
    'Per-class precision, recall and F1 for a multi-class problem',
    'Measuring calibration with expected calibration error',
    'Temperature scaling on out-of-fold predictions',
    'Selective prediction: abstaining below a confidence threshold',
    'Writing a model summary with clinical safety caveats',
  ],
  trend: `Hospitals and insurers are adding language models to referral, coding and documentation workflows, and the hard part is rarely the classifier: it is keeping patient identifiers out of training data and logs, and deciding which cases a machine may handle alone. Human-in-the-loop designs that abstain when unsure are the common pattern in clinical deployments, because a confident wrong route can delay care.`,
  brief: `A regional hospital group receives several hundred referral letters a day from family doctors. Today a nurse reads each letter and forwards it to one of five outpatient specialties. Dr Amara Osei, the clinical informatics lead, wants a tool that routes the clear cases automatically and leaves the unclear ones for the nurse, so that the nurse's time goes where judgement is needed.

Her conditions are strict, and they are the ones you will meet in any clinical NLP job:

1. **No patient identifiers** may enter the model, its vocabulary or its logs. Names, dates, record numbers and phone numbers must be removed first.
2. The tool must report how well it does **per specialty**, not only overall, because a weak specialty hidden inside a good average is a safety problem.
3. Its confidence must mean something: when it says 90%, it should be right about 90% of the time.
4. It must **abstain** and send a note to a human when it is not confident enough, with the threshold set to meet an accuracy target the clinical team agrees.

**Deliverable:** the de-identification function with tests, the routing model, a table of per-class metrics, the calibration result, the chosen threshold with its coverage, and a short summary for Dr Osei.

**The data are entirely synthetic.** No real patient appears anywhere, and every number you produce describes the method, not real clinical performance. In a real system the de-identifier would be a validated tool and the classifier might be a fine-tuned clinical language model; here TF-IDF and logistic regression stand in so everything runs offline in the browser.`,
  data: `The step 1 setup defines make_notes(n=1500, seed=7), which plays the role of an export from the hospital's document system. Each synthetic note has a visit date, a patient name, date of birth, a 7-digit record number (MRN), a phone number, a title and surname, two findings typical of the true specialty, one symptom shared across specialties (chest pain, fatigue, dizziness...), and one general history item. About a third also mention a finding from a random specialty (a comorbidity), 15% are vague notes with only shared symptoms, and 4% of labels are replaced at random to mimic disagreement between past routing decisions. The five specialties are roughly balanced at about 300 notes each.`,
  steps: [
    { h: 'Step 1: Audit the export before touching a model', md: `The setup gives you **make_notes()** and the phrase lists it uses (SPECIALTIES, SPECIFIC, AMBIGUOUS, GENERAL, FIRST, LAST). Print a few notes and read them; you will find a full set of identifiers in every one.

Write **audit_notes(df)** returning a dict with:

- 'n_notes': number of rows
- 'class_counts': dict from specialty to count
- 'mean_words': mean number of whitespace-separated words per note
- 'share_with_mrn': share of notes that contain the string 'MRN'
- 'share_without_own_phrase': share of notes whose text contains **none** of the SPECIFIC phrases of their own label

The last number, about 17%, is a ceiling on what any model can learn from vocabulary alone: those notes are vague or mislabelled. A senior data scientist computes something like it before training, because it tells Dr Osei early that a fully automatic router is not realistic and that abstention is part of the design, not a patch.`,
      setup: `import numpy as np
import pandas as pd

SPECIALTIES = ['cardiology', 'respiratory', 'gastroenterology', 'neurology', 'orthopaedics']
SPECIFIC = {
    'cardiology': ['palpitations on exertion', 'ankle swelling worse in the evening', 'ECG shows atrial fibrillation',
                   'raised troponin', 'murmur heard at the apex', 'known hypertension, poorly controlled',
                   'echo requested to assess ejection fraction', 'pain radiating to the left arm'],
    'respiratory': ['productive cough for three weeks', 'wheeze on auscultation', 'oxygen saturation 91% on air',
                    'smoker of 30 pack years', 'chest x-ray shows right lower lobe shadowing',
                    'spirometry suggests obstruction', 'night sweats and haemoptysis', 'inhaler use has doubled'],
    'gastroenterology': ['epigastric pain after meals', 'dark tarry stools', 'abnormal liver function tests',
                         'weight loss and difficulty swallowing', 'altered bowel habit for two months',
                         'heartburn not settling on omeprazole', 'iron deficiency anaemia', 'right upper quadrant tenderness'],
    'neurology': ['new onset seizure', 'unilateral weakness of the right hand', 'slurred speech that resolved within an hour',
                  'tremor at rest', 'numbness and tingling in both feet', 'sudden severe headache',
                  'double vision on looking left', 'memory decline noticed by family'],
    'orthopaedics': ['swollen knee after a fall', 'unable to bear weight', 'hip pain on walking', 'suspected scaphoid fracture',
                     'shoulder stiffness and reduced range of movement', 'x-ray shows joint space narrowing',
                     'locking of the knee', 'ankle injury while playing football'],
}
AMBIGUOUS = ['chest pain', 'shortness of breath', 'fatigue', 'dizziness', 'back pain', 'nausea', 'pain at night', 'reduced mobility']
GENERAL = ['referred by the GP', 'no known drug allergies', 'lives alone', 'takes metformin for diabetes', 'ex-smoker',
           'symptoms for two weeks', 'previously fit and well', 'family history of heart disease']
FIRST = ['Amelia', 'Oliver', 'Isla', 'George', 'Ava', 'Arthur', 'Freya', 'Noah', 'Maya', 'Leo', 'Zara', 'Omar']
LAST = ['Hartley', 'Okonkwo', 'Fairbanks', 'Lindqvist', 'Castellano', 'Brennan', 'Achebe', 'Whitlock', 'Nakamura', 'Delacroix']

def make_notes(n=1500, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        spec = SPECIALTIES[rng.integers(5)]
        k = int(rng.integers(len(FIRST)))
        first, last, title = FIRST[k], LAST[rng.integers(len(LAST))], ('Ms' if k % 2 == 0 else 'Mr')
        visit = f'2024-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 29)):02d}'
        dob = f'{int(rng.integers(1, 29)):02d}/{int(rng.integers(1, 13)):02d}/{int(rng.integers(1940, 2004))}'
        mrn = f'MRN {int(rng.integers(1000000, 9999999))}'
        phone = f'07700 {int(rng.integers(900000, 999999))}'
        findings = list(rng.choice(SPECIFIC[spec], size=2, replace=False)) + [rng.choice(AMBIGUOUS), rng.choice(GENERAL)]
        if rng.random() < 0.35:
            findings.append(rng.choice(SPECIFIC[SPECIALTIES[rng.integers(5)]]))
        if rng.random() < 0.15:
            findings = [rng.choice(AMBIGUOUS), rng.choice(AMBIGUOUS), rng.choice(GENERAL)]
        body = '; '.join(str(findings[j]) for j in rng.permutation(len(findings)))
        text = (f'Seen {visit}. Patient: {first} {last}, DOB {dob}, {mrn}, tel {phone}. '
                f'{title} {last} presents with {body}. Reviewed by Dr {LAST[rng.integers(len(LAST))]}.')
        label = SPECIALTIES[rng.integers(5)] if rng.random() < 0.04 else spec
        rows.append((f'N{i:05d}', text, label))
    return pd.DataFrame(rows, columns=['note_id', 'text', 'specialty'])
`,
      starter: `def audit_notes(df):
    return {}
`,
      tests: `df = make_notes()
a = audit_notes(df)
assert a['n_notes'] == 1500
assert set(a['class_counts']) == set(SPECIALTIES) and sum(a['class_counts'].values()) == 1500
assert min(a['class_counts'].values()) > 250
assert 30 < a['mean_words'] < 40, a['mean_words']
assert a['share_with_mrn'] == 1.0
assert 0.14 < a['share_without_own_phrase'] < 0.21, a['share_without_own_phrase']
assert make_notes().equals(df)
print('All tests passed!')
`,
    },
    { h: 'Step 2: De-identify with regular expressions', md: `Write **PATTERNS**, a list of (regex, tag) pairs applied in order, and **deidentify(text)** that applies them with re.sub. Cover:

- ISO dates such as 2024-03-14 and slash dates such as 07/01/1959 → [DATE]
- record numbers such as MRN 3565603 → [ID]
- phone numbers of the form 07700 912345 → [PHONE]
- a title (Mr, Mrs, Ms, Dr) followed by one or two capitalised words → [NAME]
- the full name after "Patient: " → [NAME] (a lookbehind such as (?<=Patient: ) keeps the label)

Use word boundaries (\\b) so that numbers inside other tokens are not partly replaced. Order matters: replace dates before anything that might match part of a date.

Two failure modes matter, and reviewers test both. **Under-redaction** leaks a surname; the tests check that no surname from LAST survives in any of the 1,500 notes. **Over-redaction** destroys clinical meaning; "Known Parkinson disease" must survive, because an eponymous disease name is capitalised but is not an identifier. Rule-based redaction is brittle: it handles the formats you anticipated and misses the rest, which is why production systems combine rules with a trained named-entity model and measure recall on a hand-labelled sample.`,
      starter: `import re

PATTERNS = []

def deidentify(text):
    return text
`,
      tests: `s = 'Dr Patel reviewed. Known Parkinson disease, seen 03/02/2024, MRN 1234567, tel 07700 912345.'
assert deidentify(s) == '[NAME] reviewed. Known Parkinson disease, seen [DATE], [ID], tel [PHONE].', deidentify(s)
assert deidentify('Seen 2024-11-24. Patient: Noah Achebe, DOB 07/01/1959.') == 'Seen [DATE]. Patient: [NAME], DOB [DATE].'
assert deidentify('Ms Okonkwo has a 2 cm lesion') == '[NAME] has a 2 cm lesion'
df = make_notes()
clean = df['text'].map(deidentify)
for name in LAST + FIRST:
    assert not clean.str.contains(name).any(), name
assert not clean.str.contains('MRN').any() and not clean.str.contains('07700').any()
assert clean.str.contains('presents with').all(), 'clinical text must survive'
print('All tests passed!')
`,
    },
    { h: 'Step 3: Split, vectorise and train a router', md: `Write:

- **CLASSES = np.array(sorted(SPECIALTIES))**, the order scikit-learn uses for predict_proba columns.
- **make_dataset(seed=7)**: build the notes, add a 'clean' column with deidentify applied, and return train_test_split(df, test_size=0.25, stratify=df['specialty'], random_state=0) with both frames' indexes reset.
- **build_model()**: an unfitted Pipeline of 'tfidf' TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True) and 'clf' LogisticRegression(max_iter=1000).
- **macro_f1(model, df)**: the macro-averaged F1 of model on df['clean'].

Train on the training frame only. Expect a macro F1 near 0.83.

Why bigrams? "chest pain" and "shortness of breath" mean more than their words do apart. Why macro F1? It weights every specialty equally, so a weak class cannot hide behind the others. And one check reviewers make that people forget: look inside the fitted vocabulary. If a surname appears there, de-identification failed upstream and the model has memorised a patient. The tests check that none does.`,
      starter: `from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

CLASSES = None

def make_dataset(seed=7):
    pass

def build_model():
    pass

def macro_f1(model, df):
    return 0.0
`,
      tests: `import numpy as np
tr, te = make_dataset()
assert len(tr) == 1125 and len(te) == 375 and 'clean' in tr.columns
assert list(CLASSES) == sorted(SPECIALTIES)
assert not set(tr['note_id']) & set(te['note_id'])
m = build_model().fit(tr['clean'], tr['specialty'])
assert list(m.classes_) == list(CLASSES)
f = macro_f1(m, te)
assert 0.78 < f < 0.9, f
vocab = m.named_steps['tfidf'].vocabulary_
assert not [n for n in LAST + FIRST if n.lower() in vocab], 'identifiers leaked into the vocabulary'
assert 'chest pain' in vocab
print('All tests passed!')
`,
    },
    { h: 'Step 4: Per-class metrics and calibration', md: `Write **per_class_metrics(y_true, y_pred)** returning, for each class in CLASSES, a dict with 'precision', 'recall', 'f1' and 'support' (precision_recall_fscore_support with labels=CLASSES does the work).

Then measure calibration. **Expected calibration error** (ECE) bins predictions by confidence (the top probability) into 10 equal-width bins, and averages |accuracy − mean confidence| over bins, weighted by the share of predictions in each bin. Write **ece(probs, y, n_bins=10)**; put confidence 1.0 in the last bin.

Logistic regression on TF-IDF with default regularisation is usually **under-confident** on data like this: it says 75% when it is right 85% of the time. Fix it with **temperature scaling**, the method popularised for neural networks: divide the log-probabilities by T and re-normalise with softmax. T < 1 sharpens, T > 1 softens. Write:

- **oof_proba(df)**: out-of-fold probabilities from cross_val_predict(build_model(), ..., cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')
- **apply_temperature(probs, T)** and **nll(probs, y)**, the mean negative log-likelihood of the true class
- **fit_temperature(probs, y)**: the T in np.round(np.arange(0.1, 3.0001, 0.05), 2) with the lowest NLL

Fit T on out-of-fold training predictions, never on the test set. Temperature scaling does not change which class wins, so accuracy is unchanged; only the confidence moves. Expect T near 0.65 and test ECE to roughly halve.`,
      starter: `from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_recall_fscore_support

def per_class_metrics(y_true, y_pred):
    return {}

def ece(probs, y, n_bins=10):
    return 0.0

def oof_proba(df):
    pass

def apply_temperature(probs, T):
    return probs

def nll(probs, y):
    return 0.0

def fit_temperature(probs, y):
    return 1.0
`,
      tests: `import numpy as np
P = np.array([[0.9, 0.1, 0, 0, 0], [0.6, 0.4, 0, 0, 0], [0.2, 0.8, 0, 0, 0], [0.55, 0.45, 0, 0, 0]])
y = np.array([CLASSES[0], CLASSES[1], CLASSES[1], CLASSES[0]])
assert abs(ece(P, y) - 0.25 * (0.1 + 0.6 + 0.2 + 0.45)) < 1e-9, ece(P, y)
assert np.allclose(apply_temperature(P[:1] + 1e-9, 1.0), P[:1] / P[:1].sum(), atol=1e-6)
assert apply_temperature(P, 0.5)[0, 0] > 0.9 and np.allclose(apply_temperature(P, 0.5).sum(axis=1), 1)
pc = per_class_metrics(list(y), [CLASSES[0], CLASSES[0], CLASSES[1], CLASSES[0]])
assert pc[CLASSES[1]]['recall'] == 0.5 and pc[CLASSES[0]]['precision'] == 2 / 3 and pc[CLASSES[2]]['support'] == 0
tr, te = make_dataset()
oof = oof_proba(tr)
assert oof.shape == (1125, 5)
T = fit_temperature(oof, tr['specialty'])
assert 0.4 <= T <= 0.9, T
m = build_model().fit(tr['clean'], tr['specialty'])
Pt = m.predict_proba(te['clean'])
before, after = ece(Pt, te['specialty']), ece(apply_temperature(Pt, T), te['specialty'])
assert after < 0.7 * before, (before, after)
assert (apply_temperature(Pt, T).argmax(1) == Pt.argmax(1)).all()
print('All tests passed!')
`,
    },
    { h: 'Step 5: Abstain below a confidence threshold', md: `Selective prediction turns one hard question ("is the model good enough?") into a tunable trade-off between **coverage** (the share of notes routed automatically) and **accuracy on what is routed**.

Write, with **REVIEW = 'human_review'**:

- **route(probs, threshold)**: an object array with the predicted class for each row, or REVIEW where the top probability is below threshold.
- **routing_stats(routed, y)**: {'coverage', 'auto_accuracy'}, the share not sent to review and the accuracy on those rows.
- **choose_threshold(probs, y, target=0.96)**: scan t in np.round(np.arange(0.30, 0.991, 0.01), 2) and return the smallest t whose auto_accuracy is at least target (with non-zero coverage); return 1.0 if none qualifies.

Choose the threshold on temperature-scaled **out-of-fold** training probabilities, then apply it once to the test set. Expect roughly 80% coverage at about 97 to 98% accuracy on the test set.

Notice what limits you. The 4% random label changes put a ceiling on measured accuracy, so asking for 99.5% would send nearly everything to the nurse. That is a conversation with the clinical team about label quality, not a modelling problem. The target itself is their decision; your job is to show them the coverage they get for each target.`,
      starter: `REVIEW = 'human_review'

def route(probs, threshold):
    return CLASSES[probs.argmax(axis=1)].astype(object)

def routing_stats(routed, y):
    return {'coverage': 1.0, 'auto_accuracy': 0.0}

def choose_threshold(probs, y, target=0.96):
    return 0.5
`,
      tests: `import numpy as np
P = np.array([[0.9, 0.1, 0, 0, 0], [0.5, 0.5, 0, 0, 0], [0.1, 0.7, 0.2, 0, 0]])
r = route(P, 0.6)
assert list(r) == [CLASSES[0], REVIEW, CLASSES[1]]
s = routing_stats(r, [CLASSES[0], CLASSES[0], CLASSES[2]])
assert abs(s['coverage'] - 2 / 3) < 1e-12 and s['auto_accuracy'] == 0.5
tr, te = make_dataset()
oof = oof_proba(tr)
T = fit_temperature(oof, tr['specialty'])
cal = apply_temperature(oof, T)
t = choose_threshold(cal, tr['specialty'])
assert routing_stats(route(cal, t), tr['specialty'])['auto_accuracy'] >= 0.96
if t > 0.30:
    assert routing_stats(route(cal, round(t - 0.01, 2)), tr['specialty'])['auto_accuracy'] < 0.96, 'return the smallest threshold'
assert choose_threshold(cal, tr['specialty'], target=1.01) == 1.0
m = build_model().fit(tr['clean'], tr['specialty'])
st = routing_stats(route(apply_temperature(m.predict_proba(te['clean']), T), t), te['specialty'])
assert 0.7 < st['coverage'] < 0.92 and st['auto_accuracy'] > 0.94, st
print('All tests passed!')
`,
    },
    { h: 'Step 6: The triage report for the clinical lead', md: `Write **triage_report(tr, te, target=0.96)** that runs the whole procedure once (out-of-fold probabilities, temperature, threshold, a model fitted on all training rows, test-set routing) and returns a dict with 'temperature', 'threshold', 'coverage', 'auto_accuracy', 'review_rate' (a dict from each class to the share of its test notes sent to review) and 'summary'.

The **summary** is 50 to 150 words for Dr Osei. It must state the threshold to two decimals, the word "synthetic", the share routed automatically and its accuracy, which specialty is sent to review most often, why notes go to review, and that a clinical safety review is required before live use.

The review rate per class is the number a nurse manager will ask about first, because it sets staffing. A senior engineer also checks that no identifier can reach the logs: the report contains only aggregates, and any per-note audit log should store the note ID and the de-identified text, never the raw letter.`,
      starter: `def triage_report(tr, te, target=0.96):
    return {}
`,
      tests: `tr, te = make_dataset()
r = triage_report(tr, te)
for k in ['temperature', 'threshold', 'coverage', 'auto_accuracy', 'review_rate', 'summary']:
    assert k in r, k
assert set(r['review_rate']) == set(SPECIALTIES) and all(0 <= v <= 1 for v in r['review_rate'].values())
assert 0.7 < r['coverage'] < 0.92 and r['auto_accuracy'] > 0.94
n = len(r['summary'].split())
assert 50 <= n <= 150, n
assert f"{r['threshold']:.2f}" in r['summary'] and 'synthetic' in r['summary'].lower()
assert max(r['review_rate'], key=r['review_rate'].get) in r['summary']
for name in LAST:
    assert name not in r['summary']
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'States plainly that the data are synthetic and that the numbers describe the method, not clinical performance.',
    'Tests de-identification for both under-redaction (no identifier survives) and over-redaction (clinical terms survive), and names the limits of regex rules.',
    'Reports per-class precision, recall and F1 and calls out the weakest specialty, rather than only an overall score.',
    'Shows ECE before and after temperature scaling, fitted on out-of-fold predictions, and explains that accuracy is unchanged.',
    'Presents coverage against accuracy for several targets so the clinical team can choose, and explains the ceiling set by label noise.',
    'Describes how the review queue, audit logging and monitoring would work in a live deployment.',
  ],
  stretch: [
    'Plot coverage against auto-accuracy for targets from 0.90 to 0.99 (a risk-coverage curve) and mark the operating point.',
    'Add a cost-sensitive rule: for urgent findings such as sudden severe headache or slurred speech, always send to review regardless of confidence, and measure the effect on coverage.',
    'Replace the regex de-identifier with a named-entity approach (for example Microsoft Presidio with a clinical model) on your own machine and compare recall on a hand-labelled sample of 100 notes.',
    'At production scale, fine-tune a clinical language model on de-identified notes, keep temperature scaling and the abstention threshold, and monitor the review rate per class weekly for drift.',
  ],
  tools: ['scikit-learn', 'spaCy', 'Microsoft Presidio', 'Hugging Face Transformers', 'MLflow'],
};
