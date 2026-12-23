// Long-form lessons: course 'ai', level 1.
export default {
  'ai-1-1': {
    minutes: 40,
    objectives: [
      'Define artificial intelligence by the task it performs, and explain why that definition covers very different methods',
      'Place a given system correctly inside the AI, machine learning, deep learning and generative AI hierarchy',
      'Describe any AI product as an agent: percepts, actions, environment and performance measure',
      'Explain what "learning from data" means formally, using empirical risk',
      'Ask the four production questions (input, output, metric, failure) of any AI system',
    ],
    prerequisites: [],
    visual: 'aimap', visualAt: 2,
    sections: [
      { h: 'AI is defined by the job, not the method', md: `Ask ten engineers what artificial intelligence is and you will hear "neural networks", "machine learning", "ChatGPT" and "robots". Each answer names a *method* or a *product*. The field itself is defined differently: **artificial intelligence is the study and construction of systems that perform tasks we would call intelligent if a person did them** — perceiving, reasoning, planning, deciding, communicating.

That definition is deliberately about behaviour. A chess engine that searches millions of positions, a fraud filter built from fifty hand-written rules, and a large language model that predicts the next word are all AI, even though they share almost no machinery. Holding on to this idea saves you from a common confusion: when someone says "we should use AI for this", the real question is *which kind*, and the honest answer is sometimes "a few rules and a database query".

The name dates from a 1956 summer workshop at Dartmouth College, where John McCarthy and colleagues proposed studying how machines could use language, form abstractions and improve themselves. Six years earlier Alan Turing had sidestepped the question "can machines think?" by proposing a behavioural test: if an interrogator cannot reliably tell a machine from a person in conversation, the question loses its force. Both framings judge the system by what it does.

Modern textbooks, most famously Russell and Norvig's *Artificial Intelligence: A Modern Approach*, sharpen this into the idea of a **rational agent**: something that perceives its environment and chooses actions that are expected to maximise a measure of performance. You will use that framing for the rest of this course, because it forces you to say exactly what "good" means before you build anything.` },

      { h: 'The agent view: percepts, actions and a performance measure', md: `An **agent** is anything that takes in *percepts* (observations) and produces *actions*. A thermostat is a very simple agent; a self-driving car is a very complicated one. To describe an agent precisely, practitioners list four things, sometimes remembered as PEAS:

- **Performance measure** — how success is scored.
- **Environment** — the world the agent operates in.
- **Actuators** — the actions it can take.
- **Sensors** — what it can observe.

Take an emergency-department triage assistant. Its *sensors* are the vital signs, age, chief complaint and nurse notes entered at arrival. Its *actuators* are modest: it displays a suggested priority level and flags patients for immediate review. Its *environment* is a busy department with missing data, shift changes and patients who deteriorate. Its *performance measure* is the hard part. Is it accuracy? Probably not. Missing a patient who is having a heart attack is far worse than over-prioritising someone with a sprained ankle, so a sensible measure weights false negatives on critical patients heavily and also tracks how many patients it pushes to the front of the queue.

Writing the PEAS description first exposes design questions early. If the sensor list does not include something a clinician relies on, the agent cannot use it. If the performance measure is vague, the team will optimise whatever is easiest to compute.

Environments also differ in ways that decide which methods work. A chess board is **fully observable** (you see every piece) and **deterministic** (a move has one outcome). Triage is **partially observable** (you cannot see inside the patient) and **stochastic** (the same symptoms lead to different outcomes). Search and logic shine in the first kind; probabilistic and learned models are usually needed for the second.`,
        check: { q: 'For a triage assistant, why is plain accuracy a poor performance measure?', options: ['Accuracy cannot be computed on medical data, because diagnoses are confidential', 'Errors cost different amounts: missing a critical patient is far worse', 'Accuracy only applies to deep learning models, not to rule-based assistants', 'Triage has no correct answers, so there is nothing to compare predictions with'], answer: 1, why: 'Accuracy treats every error as equal. The performance measure should reflect that some mistakes are much more harmful than others.' } },

      { h: 'AI, machine learning, deep learning and generative AI', md: `The four terms you hear every day are nested sets, not competitors.

- **Artificial intelligence** is the whole field. It includes search, planning, logic, rule engines, optimisation and everything below.
- **Machine learning (ML)** is the part of AI where the system's behaviour comes from **data rather than hand-written rules**. A spam filter trained on labelled emails is ML. Tom Mitchell's textbook definition is the clearest one: a program learns if its performance on some task, as measured by some metric, improves with experience.
- **Deep learning (DL)** is ML that uses **neural networks with many layers**, which learn their own features from raw inputs such as pixels, audio or text. It dominates perception tasks: images, speech, language.
- **Generative AI** is the slice of deep learning whose output is new content — text, images, code, audio. Large language models (LLMs) are the best-known example.

Each inner set inherits the definition of the outer one. Every deep learning model is a machine learning model, and every machine learning model is an AI system. The reverse is false: a route planner using the A\\* algorithm is AI with no learning at all, and a logistic regression credit model is ML with no depth.

Why should a data scientist care about the labels? Because each ring brings different costs. Rules need experts but no data. Classical ML needs labelled tabular data and gives you models you can inspect. Deep learning needs much more data and compute, and is harder to explain, but handles raw unstructured inputs that the others cannot. Choosing the smallest ring that solves the problem is usually the cheapest, most maintainable decision.`,
        figure: {
          svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13"><ellipse cx="260" cy="150" rx="240" ry="135" fill="var(--fig-soft)" stroke="currentColor"/><ellipse cx="300" cy="165" rx="175" ry="100" fill="none" stroke="currentColor"/><ellipse cx="335" cy="180" rx="115" ry="68" fill="none" stroke="var(--fig-accent)" stroke-width="2"/><ellipse cx="360" cy="192" rx="60" ry="36" fill="var(--fig-accent)" fill-opacity="0.25" stroke="var(--fig-accent-2)" stroke-width="2"/><text x="60" y="80" fill="currentColor" font-weight="bold">Artificial intelligence</text><text x="60" y="98" fill="currentColor">search, logic, rules, planning</text><text x="150" y="128" fill="currentColor" font-weight="bold">Machine learning</text><text x="150" y="146" fill="currentColor">learns rules from data</text><text x="260" y="150" fill="currentColor" font-weight="bold">Deep learning</text><text x="312" y="190" fill="currentColor" font-weight="bold">Generative</text><text x="330" y="206" fill="currentColor">LLMs</text><line x1="505" y1="60" x2="470" y2="95" stroke="currentColor"/><text x="508" y="58" fill="currentColor">A* route planner</text><line x1="530" y1="120" x2="420" y2="140" stroke="currentColor"/><text x="532" y="118" fill="currentColor">credit scorecard</text><line x1="560" y1="200" x2="440" y2="180" stroke="currentColor"/><text x="545" y="218" fill="currentColor">X-ray classifier</text><line x1="560" y1="260" x2="400" y2="205" stroke="currentColor"/><text x="520" y="278" fill="currentColor">chat assistant</text></svg>',
          caption: 'The nested sets. Each example sits in the innermost ring that describes it: an A* planner is AI but not ML; a logistic-regression scorecard is ML but not deep; an X-ray CNN is deep learning; a chat assistant is generative AI.' } },

      { h: 'Three ways to get a decision rule: write it, search for it, learn it', md: `Every AI system ends up applying some rule that maps inputs to outputs. There are three broad ways to obtain that rule.

1. **Write it.** An expert states the rule: "flag an email as spam if it contains three or more links".
2. **Search for it.** You define what a good answer looks like and let an algorithm explore possibilities: the shortest route, the best chess move, the schedule with the fewest conflicts.
3. **Learn it.** You collect examples with known answers and let an algorithm pick the rule that fits them best.

Here is a tiny worked example. Eight emails, each with its number of links and a label:

| Email | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Links | 0 | 1 | 2 | 5 | 3 | 4 | 6 | 1 |
| Spam? | no | no | no | yes | yes | no | yes | yes |

**The written rule** "spam if links ≥ 3" predicts spam for emails 4, 5, 6 and 7. It is right on 1, 2, 3, 4, 5 and 7, and wrong on 6 (a newsletter with four links) and 8 (spam with one link). Accuracy: 6 of 8, or 75%.

**The learned rule.** Instead of trusting the expert's "3", try every threshold t in "spam if links ≥ t" and count correct answers:

| t | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Correct (of 8) | 5 | 5 | 6 | 5 | 6 | 5 | 4 |

Two thresholds, 3 and 5, tie at 6 of 8. Notice what just happened: *learning was a search over candidate rules, scored against data*. That is the whole of machine learning in miniature. Real models search over millions of parameters instead of one threshold, and they use smarter search than trying every value, but the logic is identical.

Also notice what learning could not fix. Email 8 is spam with one link, and no threshold on link count will catch it without also flagging honest emails. When a feature cannot separate the classes, the cure is better features (sender reputation, wording), not a cleverer algorithm.`,
        check: { q: 'In the worked example, what does "learning" the threshold actually consist of?', options: ['Asking an expert for a better number and testing it on new emails', 'Scoring candidate thresholds on labelled examples, keeping the best', 'Adding more links to the emails until the threshold separates them', 'Training a deep neural network that outputs the threshold number directly'], answer: 1, why: 'Learning here is a search over candidate rules, each scored against the labelled data. Larger models do the same over many more parameters.' } },

      { h: 'What "learning" means, formally', md: `The worked example generalises into one sentence of mathematics, and it is worth knowing early because every later course uses it.

You have a dataset of n examples, D = {(x₁, y₁), …, (xₙ, yₙ)}. Each **xᵢ** is an input (the link count of email i) and each **yᵢ** is the correct output (spam or not). You choose a **hypothesis class H**: the set of rules you are willing to consider (all thresholds "links ≥ t"). You choose a **loss function L(ŷ, y)** that scores a prediction ŷ against the truth y; for classification the simplest is the 0–1 loss, which is 1 for a wrong answer and 0 for a right one.

Learning then means picking the rule f in H that minimises the **empirical risk**:

R̂(f) = (1/n) · Σᵢ L(f(xᵢ), yᵢ)

Read it symbol by symbol: for every example i, apply the rule f to the input xᵢ, compare with the truth yᵢ using L, add up those losses with Σ, and divide by n to get the average. With the 0–1 loss, R̂ is simply the error rate. For t = 3 in our example, two of eight emails are wrong, so R̂ = 2/8 = 0.25.

Two warnings come with this definition.

First, a small empirical risk on the data you trained on does not guarantee good behaviour on new data. What you actually care about is the **true risk**, the expected loss on future examples from the same source. The gap between the two is overfitting, and it is why every serious project holds out test data.

Second, the choice of H and L is a human decision. Choosing a richer H (deep networks instead of thresholds) lets the model fit more complicated patterns and also makes overfitting easier. Choosing L encodes what you think a mistake costs. Neither is discovered from the data.`,
        check: { q: 'A model has 0.02 empirical risk on its training data and 0.30 on new data. What is the most likely explanation?', options: ['The loss function is wrong, so the two numbers measure different things', 'Overfitting: it fits the training sample far better than new data', 'Empirical risk is always larger than true risk, so this is expected', 'The new data has no labels, so its risk estimate is not meaningful'], answer: 1, why: 'Low training error with much higher error on fresh data is the signature of overfitting. Empirical risk is only an estimate of true risk.' } },

      { h: 'Narrow AI, general AI and where LLMs sit', md: `Every AI system in production today is **narrow**: it performs well within a defined task and input distribution, and unreliably outside it. A model that detects pneumonia on chest X-rays from one hospital's scanners can degrade on another hospital's scanners, and it cannot read a bank statement at all.

**Artificial general intelligence (AGI)** refers to a system that could match people across most cognitive tasks, learning new ones with little instruction. Whether, when and how that might arrive is an open and heavily argued question. You do not need a position on it to build good systems, and you should be suspicious of product claims that lean on it.

Large language models complicate the picture. They are **foundation models**: trained once on very broad data, then adapted to many tasks through prompting or fine-tuning. That makes them much *broader* than earlier systems — the same model drafts emails, summarises papers and writes SQL. They still behave like narrow tools in the ways that matter for engineering:

- They can state false things fluently (often called hallucination), because they are trained to produce plausible text, not verified text.
- Their reliability varies sharply between tasks that look similar to a person.
- Their knowledge stops at a training cut-off unless you supply fresh information, for example with retrieval.

The practical stance is the same for an LLM as for a gradient-boosted model: define the task, measure performance on data that looks like real use, and design what happens when it is wrong. Breadth is not the same as reliability.` },

      { h: 'Seeing the difference in code', md: `Here is the worked example in Python. The hand-written rule is two lines; the learned rule uses a depth-1 decision tree (a "stump"), which searches for the single best threshold.

~~~python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

links = np.array([0, 1, 2, 5, 3, 4, 6, 1]).reshape(-1, 1)
spam  = np.array([0, 0, 0, 1, 1, 0, 1, 1])

# 1. Written rule: an expert says "3 or more links is spam"
rule_pred = (links[:, 0] >= 3).astype(int)
print("hand rule accuracy:", (rule_pred == spam).mean())      # 0.75

# 2. Learned rule: let the algorithm search for the threshold
stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(links, spam)
print("learned split:", stump.tree_.threshold[0])             # 4.5
print("stump accuracy:", stump.score(links, spam))            # 0.75
~~~

The stump splits at 4.5, which is the same rule as "links ≥ 5", one of the two thresholds that tied in the hand calculation. It prefers 4.5 over 2.5 because a decision tree scores splits by Gini impurity rather than raw accuracy, a detail you will meet in the machine learning course. Both rules make two mistakes on these eight emails.

The point of the comparison is not that learning wins. On eight examples it cannot: there is too little data to beat an expert. Learning starts to win when there are thousands of examples and dozens of features, because no person can hold all those interactions in their head. Rules keep winning when the logic is known, stable and must be guaranteed, such as "never approve a payment to a sanctioned account".`,
        check: { q: 'Why did the learned stump not beat the expert rule on this data?', options: ['Decision trees cannot use thresholds on counts such as links', 'Eight examples and one weak feature: there is no better rule', 'The expert rule was itself learned from the same eight emails', 'scikit-learn needs at least 100 rows before trees will split'], answer: 1, why: 'Learning can only find patterns that the data supports. Here no threshold on link count gets more than 6 of 8 right.' } },

      { h: 'Pitfalls, and where AI shows up in medicine and business', md: `A short habit will protect you on every project. For any AI system, ask four questions:

1. **What is the input?** Exactly which fields, from which system, at what moment? A churn model that uses "number of complaints in the last 30 days" must have that number available at prediction time, not only in a later warehouse table.
2. **What is the output?** A score, a class, a ranked list, a generated paragraph? Who sees it, and what do they do with it?
3. **How is success measured?** Offline (AUC, error rate) and, more importantly, in the business or clinical outcome it is meant to move.
4. **What happens when it is wrong?** Who notices, how fast, and what is the fallback?

The fourth question separates demos from products. A recommendation that is wrong costs a click; a dosing suggestion that is wrong can harm a patient, so the second needs human review, hard limits and monitoring.

Where you will meet each ring in practice:

- **Medicine.** Rule-based alerts for drug–drug interactions and dose limits are long established in hospital systems. ML models predict deterioration, readmission or no-shows from health records. Deep learning reads images such as retinal photographs, pathology slides and radiographs. LLMs draft clinical notes and patient letters under clinician review.
- **Business.** Rules encode regulation and policy (credit eligibility, sanctions screening). Classical ML forecasts demand, scores churn and detects fraud on tabular data, where gradient-boosted trees are often the strongest choice. Deep learning handles product images, speech in call centres and recommendation at scale. LLMs answer customer questions over company documents.

Notice that most real products contain several of these at once. That observation is the seed of composite AI, which you will study two lessons from now.`,
        check: { q: 'A churn model is trained using a "complaints in the last 30 days" field that is only filled in a month after the prediction date. What is the main problem?', options: ['The model will be too slow, because the field takes a month to compute', 'The input is not there at prediction time, so offline scores flatter it', 'Churn cannot be predicted from complaints, because they come too late', 'Complaints are counts, not numbers on a scale, so the model cannot use them'], answer: 1, why: 'Training on information that will not exist when the model is used is leakage. Always check what is known at the moment of prediction.' } },
    ],
    caseStudy: {
      title: 'Rules, ML or an LLM? Triage of incoming insurance claims',
      domain: 'business',
      md: `A mid-sized motor insurer (a composite scenario, figures illustrative) receives about 12,000 new claims a month. Every claim is read by a handler who decides whether it can be paid quickly, needs an assessor, or should go to the fraud team. Handlers spend on average 9 minutes on first reading, so first reading alone takes 12,000 × 9 = 108,000 minutes, or 1,800 handler hours a month.

The operations director asks for "an AI to do first reading". The data science lead starts with the four questions instead of a model.

**Input**: the claim form (structured fields such as policy, date, vehicle, estimated repair cost), free-text descriptions, and photographs. **Output**: one of three routes, plus a reason a handler can read. **Success**: hours saved, with no increase in fraud losses and no rise in complaints about wrongly delayed payments. **When wrong**: a fast-tracked fraudulent claim loses money; a genuine claim sent to fraud review delays an honest customer by about ten days.

Splitting the task shows that no single ring of the AI diagram fits all of it.

- About 30% of claims fail hard policy checks (policy lapsed, vehicle not on the policy, claim outside cover dates). These need **rules**, not prediction: the logic is written in the policy wording and must be applied every time. That is 3,600 claims a month routed with no model at all.
- For the rest, a **gradient-boosted model** on the structured fields estimates the probability that an assessor will change the payout. In a back-test on 50,000 historical claims, routing the lowest-risk 40% straight to fast payment would have sent 1.5% of them to fast-track wrongly.
- A small **LLM step** summarises the free text into a three-line note for the handler, with the original text always one click away. It does not make the routing decision.

The team agrees on a pilot: rules plus the model fast-track 40% of the 8,400 claims that pass policy checks, which is 3,360 claims. At 1.5% that is about 50 wrongly fast-tracked claims a month, which the fraud team samples weekly. Handler time on those 3,360 claims falls from 9 minutes to about 2 for a spot check, saving 3,360 × 7 = 23,520 minutes, roughly 390 hours a month.

The lesson for you: "use AI" turned into one rule set, one classical model and one generative helper, each chosen for the sub-task it fits, with a measured failure rate agreed before launch.` },
    mistakes: [
      'Equating AI with neural networks. Start from the task and pick the simplest method in the hierarchy that solves it; rules or classical ML are often enough.',
      'Using accuracy as the performance measure when errors have unequal costs. Write the cost of each kind of mistake down before choosing a metric.',
      'Trusting low training error. Empirical risk on training data is an optimistic estimate; always evaluate on held-out data that resembles real use.',
      'Training with inputs that will not exist at prediction time. For every feature, ask when its value becomes known.',
      'Treating an LLM\'s breadth as reliability. Measure it on your task and design for confident wrong answers.',
      'Skipping the "what happens when it is wrong" question. Decide on monitoring, fallbacks and human review before launch, not after the first incident.',
    ],
    interview: [
      { q: 'Explain the difference between AI, machine learning and deep learning to a product manager.', a: 'AI is the goal: systems that do tasks we consider intelligent. Machine learning is one way to get there, where the system learns its rules from examples instead of us writing them. Deep learning is a kind of machine learning that uses many-layered neural networks and is especially good with raw data such as images, audio and text. A route planner is AI without learning; a credit scorecard is ML without deep networks; an image classifier is deep learning.' },
      { q: 'When would you choose a rule-based system over a machine learning model?', a: 'When the logic is known, stable and must hold every time, for example regulation or eligibility policy; when there is little or no labelled data; and when every decision must be traceable to a written reason. I would choose ML when the pattern is fuzzy, there is plenty of representative labelled data, and some error rate is acceptable and measurable. Often the answer is both: rules for hard constraints, ML for the judgement calls.' },
      { q: 'What is empirical risk minimisation and what is its main limitation?', a: 'It means choosing, from a set of candidate models, the one with the lowest average loss on the training examples. Its limitation is that we care about loss on future data, not the training sample. A flexible enough model can drive training loss near zero by memorising noise, so we control complexity and measure on held-out data.' },
      { q: 'Is a large language model general AI?', a: 'No. It is a foundation model that is broad: one model handles many language tasks. But its reliability varies by task, it can produce fluent false statements, and its knowledge is fixed at training time unless we supply context. In engineering terms I treat it like any other model: define the task, evaluate on realistic data and design for failure.' },
      { q: 'A stakeholder asks you to "add AI" to a process. What do you do first?', a: 'I describe the process as an agent problem: what inputs exist at decision time, what output or action is needed, how success will be measured in business terms, and what a wrong decision costs. Then I split it into sub-tasks and pick the cheapest technique for each, which may be rules, a classical model or an LLM. I agree a baseline and a pilot metric before building anything large.' },
    ],
    keyPoints: [
      'AI is defined by the task a system performs, not by the method it uses.',
      'The sets are nested: generative AI ⊂ deep learning ⊂ machine learning ⊂ AI.',
      'Describe any system as an agent: performance measure, environment, actuators, sensors.',
      'Learning is a search over candidate rules, scored by average loss on data (empirical risk).',
      'Low training error does not imply good behaviour on new data; hold out test data.',
      'All deployed AI is narrow, including broad foundation models; design for failure.',
      'Ask four questions of every system: input, output, metric, what happens when it is wrong.',
    ],
    quiz: [
      { q: 'A bank uses 40 hand-written rules to block payments to sanctioned entities. This system is…', options: ['Not AI, because it does not learn', 'AI but not machine learning', 'Machine learning but not deep learning', 'Generative AI'], answer: 1, why: 'Applying expert rules to make decisions is symbolic AI. Nothing is learned from data, so it is not ML.' },
      { q: 'Which statement about the nested sets is true?', options: ['Every ML model is a deep learning model', 'Every deep learning model is an ML model', 'Generative AI is outside machine learning', 'Search algorithms are a kind of deep learning'], answer: 1, why: 'Deep learning is a subset of ML; the reverse does not hold.' },
      { q: 'In the formula R̂(f) = (1/n) Σ L(f(xᵢ), yᵢ), what does L measure?', options: ['The number of examples used to estimate the risk', 'How bad the prediction f(xᵢ) is against the truth yᵢ', 'The learning rate used when the model is trained', 'The size of the hypothesis class the model is chosen from'], answer: 1, why: 'L is the loss for one example. Summing and dividing by n gives the average loss, the empirical risk.' },
      { q: 'A chess engine and an emergency triage assistant differ mainly because the chess environment is…', options: ['Larger, with far more possible positions than patient states', 'Fully observable and deterministic; triage is neither', 'Less important, so errors in chess have no cost at all', 'Not an environment, because a chess board never changes'], answer: 1, why: 'Observability and determinism shape which methods work: search for chess, probabilistic models for triage.' },
      { q: 'With the eight-email data, no link threshold gets more than 6 of 8 right. The best next step is…', options: ['Try a deeper neural network on the same single link-count feature', 'Add more informative features, such as sender reputation', 'Lower the threshold to 1 so that every email with a link is flagged', 'Report 100% accuracy on the training emails and move to deployment'], answer: 1, why: 'When a single feature cannot separate the classes, a more complex model on it will mostly overfit. Better features add real information.' },
      { q: 'Which is the strongest reason a team should define what happens when the model is wrong before launch?', options: ['Regulators require a diagram of every model before it can be launched', 'Every model errs, and the cost depends on detection, fallback and review', 'Planning for errors improves the training accuracy of the final model', 'Writing it down early reduces the compute cost of serving the model later'], answer: 1, why: 'Errors are certain; their harm depends on how the surrounding process catches and handles them.' },
      { q: 'Why are LLMs called foundation models?', options: ['They are trained on building codes and architecture texts', 'Trained once on broad data, then adapted to many tasks', 'They cannot be fine-tuned, so they stay a fixed foundation', 'They were first built for the foundations of mathematics'], answer: 1, why: 'A single broad pre-training run serves as the base for many tasks via prompting or fine-tuning.' },
    ],
    practice: {
      type: 'written',
      prompt: `Pick one AI-powered system you use or have worked with (a recommendation feed, a fraud alert, a hospital early-warning score, a chat assistant).

1. Describe it as an agent: performance measure, environment, actuators, sensors.
2. Place each of its parts in the AI / ML / deep learning / generative AI hierarchy, and justify each placement.
3. Answer the four production questions: input (available at what moment?), output, how success is measured, and what happens when it is wrong.
4. Name one part you would build with rules rather than learning, and explain why.`,
      rubric: [
        'All four PEAS elements are specific to the chosen system, not generic',
        'Each component is placed in the correct ring with a reason tied to how its rule is obtained (written, searched or learned)',
        'The input answer considers what is actually known at prediction time',
        'The performance measure reflects unequal error costs where they exist',
        'The failure answer names a detection mechanism and a fallback',
        'The rules-versus-learning choice is justified by stability, data availability or the need for guarantees',
      ],
    },
    reading: [
      { title: 'Artificial Intelligence: A Modern Approach (4th ed.)', by: 'Stuart Russell and Peter Norvig', note: 'Chapters 1–2 cover definitions of AI, rational agents and environment types in depth.' },
      { title: 'Computing Machinery and Intelligence', by: 'Alan Turing (Mind, 1950)', note: 'The original proposal of the imitation game; short and still readable.' },
      { title: 'Machine Learning', by: 'Tom M. Mitchell (1997)', note: 'Chapter 1 gives the task / experience / performance definition of learning.' },
      { title: 'Deep Learning', by: 'Ian Goodfellow, Yoshua Bengio and Aaron Courville (2016)', note: 'Chapter 1 explains how deep learning relates to ML and AI.' },
    ],
  },
  'ai-1-2': {
    minutes: 50,
    objectives: [
      'Formulate a problem as a state space with states, actions, costs, a start and a goal test',
      'Trace breadth-first, depth-first and A* search by hand and predict which path each returns',
      'Explain admissible and consistent heuristics and why they make A* optimal',
      'Implement A* with a priority queue in Python',
      'Run forward and backward chaining over a small rule base and say where rule engines still win',
    ],
    prerequisites: ['ai-1-1'],
    visual: 'search', visualAt: 2,
    sections: [
      { h: 'Problems as state spaces', md: `Before machine learning dominated the headlines, most of AI was **symbolic**: the system manipulates explicit symbols (places, facts, rules) and reasons over them. Two ideas carry most of that tradition, and both are still in production everywhere: **search** and **rule-based inference**. This lesson covers both.

Search starts by turning a problem into a **state space**. You need five ingredients:

- **States**: the possible situations. For route planning, a state is "the van is at intersection 4117".
- **Initial state**: where you start.
- **Actions**: what you can do in each state, and which state results. Driving down a road moves you to the next intersection.
- **Action cost** c(s, a, s′): the price of moving from state s to state s′ with action a. Distance, minutes or money.
- **Goal test**: a check that tells you whether a state solves the problem.

A **solution** is a sequence of actions from the initial state to a goal state, and an **optimal** solution is one with the lowest total cost.

The power of this framing is how much fits into it. A sliding-tile puzzle (states are tile arrangements), a warehouse robot (states are positions plus what it is carrying), a nurse rota (states are partial schedules), and theorem proving (states are sets of proven statements) are all search problems. The states are usually not stored anywhere in advance. They are generated on demand by applying actions, which is why the number of states can be astronomically large while the program stays small.

Search algorithms differ in one thing only: **which unexplored state they look at next**. They keep a **frontier**, the set of states discovered but not yet expanded, and repeatedly take one out, check the goal test, and add its successors. Change the rule for choosing from the frontier and you get a different algorithm.` },

      { h: 'Blind search: breadth-first and depth-first', md: `**Breadth-first search (BFS)** takes from the frontier the state that was discovered *earliest*, so it uses a first-in, first-out queue. It explores every state one step away, then every state two steps away, and so on. **Depth-first search (DFS)** takes the state discovered *most recently*, using a last-in, first-out stack, so it follows one branch as far as it goes before backing up.

Worked example. The graph is A → B, A → C, B → D, D → E, E → F, C → F. Start at A, goal F, every step costs 1. Neighbours are listed in alphabetical order.

**BFS.** Queue: [A]. Take A, add B and C: [B, C]. Take B, add D: [C, D]. Take C, add F: [D, F]. When F is reached it came via C, so BFS returns **A → C → F**, two steps.

**DFS.** Stack: [A]. Take A, push its neighbours so that B is on top. Take B, then D, then E, then F. DFS returns **A → B → D → E → F**, four steps. It never looked at C.

BFS is guaranteed to find the path with the fewest steps. DFS is not, but it needs memory only for the current branch, while BFS must hold an entire layer of the tree.

That memory difference matters. If each state has **b** successors (the **branching factor**) and the shallowest goal is **d** steps away, BFS may generate about b^d states. With b = 10 and d = 6 that is 10⁶, a million states held at once. DFS on the same tree holds roughly b × d = 60. Neither is "blind" by accident: neither uses any information about where the goal is. The next algorithms do.`,
        check: { q: 'In the worked example, why does DFS return a four-step path when a two-step path exists?', options: ['DFS has a bug: it should check every neighbour before going deeper', 'DFS goes to the end of the newest branch first, and B came first', 'DFS always returns the longest path, because it explores deepest first', 'The two-step path is not valid, because it revisits a state on the way'], answer: 1, why: 'DFS commits to the first branch (B) and keeps going until it reaches the goal or a dead end. It returns the first path found, not the shortest.' } },

      { h: 'Costs, uniform-cost search and A*', md: `When steps have different costs, the fewest steps is no longer the cheapest route. **Uniform-cost search** (Dijkstra's algorithm applied to search) fixes this by always expanding the frontier state with the lowest **path cost so far**, written **g(n)**. It finds the cheapest path, but it still spreads out in every direction, like ripples on a pond.

**A\\* search**, published by Hart, Nilsson and Raphael in 1968, adds a **heuristic** h(n): an estimate of the cheapest cost from n to the goal. It expands the frontier state with the smallest

f(n) = g(n) + h(n)

Symbol by symbol: **g(n)** is the known cost of the best path found so far from the start to n; **h(n)** is the estimated remaining cost from n to the goal; **f(n)** is therefore an estimate of the total cost of the cheapest solution that passes through n. A\\* goes where the total looks cheapest, which pulls the search towards the goal.

Worked example (see the figure). Costs are on the edges and h is shown under each node.

1. Frontier: S (g 0, f 0 + 6 = 6). Expand **S**. Add A (g 1, f 1 + 5 = 6) and B (g 4, f 4 + 3 = 7).
2. Smallest f is A at 6. Expand **A**. Via A, B costs 1 + 2 = 3, better than 4, so update B to g 3, f 6. Add C (g 6, f 8).
3. Smallest f is B at 6. Expand **B**. C via B costs 3 + 1 = 4, better than 6: C becomes g 4, f 6. Add D (g 7, f 9).
4. Smallest f is C at 6. Expand **C**. Add G (g 7, f 7 + 0 = 7).
5. Smallest f is G at 7. G passes the goal test. Return **S → A → B → C → G**, cost 1 + 2 + 1 + 3 = **7**.

Check against the alternatives: S → B → C → G costs 8, S → A → C → G costs 9, S → A → B → D → G costs 9. A\\* found the optimum and never expanded D. On a graph this small the saving is modest; on a road network with hundreds of thousands of intersections, a good heuristic means exploring a narrow corridor towards the goal instead of a disc around the start.`,
        figure: {
          svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><g stroke="currentColor" stroke-width="1.5" marker-end="url(#ar)"><line x1="79" y1="161" x2="191" y2="229"/><line x1="230" y1="70" x2="370" y2="140"/><line x1="232" y1="243" x2="368" y2="262"/><line x1="409" y1="253" x2="551" y2="162"/></g><g stroke="var(--fig-accent)" stroke-width="3" marker-end="url(#ar)"><line x1="79" y1="139" x2="191" y2="71"/><line x1="210" y1="82" x2="210" y2="218"/><line x1="230" y1="230" x2="370" y2="160"/><line x1="412" y1="150" x2="548" y2="150"/></g><g fill="currentColor"><text x="122" y="96">1</text><text x="122" y="214">4</text><text x="196" y="155">2</text><text x="300" y="96">5</text><text x="300" y="186">1</text><text x="300" y="268">4</text><text x="476" y="142">3</text><text x="484" y="222">2</text></g><g fill="var(--fig-soft)" stroke="currentColor"><circle cx="60" cy="150" r="20"/><circle cx="210" cy="60" r="20"/><circle cx="210" cy="240" r="20"/><circle cx="390" cy="150" r="20"/><circle cx="390" cy="265" r="20"/><circle cx="570" cy="150" r="20" stroke="var(--fig-accent-2)" stroke-width="2"/></g><g fill="currentColor" font-weight="bold" text-anchor="middle"><text x="60" y="155">S</text><text x="210" y="65">A</text><text x="210" y="245">B</text><text x="390" y="155">C</text><text x="390" y="270">D</text><text x="570" y="155">G</text></g><g fill="currentColor" text-anchor="middle"><text x="60" y="190">h=6</text><text x="210" y="28">h=5</text><text x="160" y="262">h=3</text><text x="390" y="118">h=2</text><text x="440" y="290">h=2</text><text x="570" y="190">h=0</text></g><text x="20" y="290" fill="currentColor">highlighted: optimal path, cost 7</text></svg>',
          caption: 'A small weighted, directed graph. Numbers on arrows are action costs; h under each node is the heuristic estimate of remaining cost to G. A* expands S, A, B and C, then reaches G by the highlighted path with cost 7, without ever expanding D.' } },

      { h: 'What makes a heuristic good: admissibility and consistency', md: `A\\* is only as good as its heuristic. Two properties matter.

A heuristic is **admissible** if it never overestimates: for every state n, h(n) ≤ h\\*(n), where **h\\*(n)** is the true cheapest cost from n to the goal. In the figure, the true remaining costs are S 7, A 6, B 4, C 3, D 2, G 0, and every h is less than or equal to its true value, so h is admissible. With an admissible heuristic, A\\* (in its tree-search form) is guaranteed to return an optimal path. The intuition: an optimistic estimate can never make a good path look worse than a bad one that has already been completed.

A heuristic is **consistent** (or monotone) if for every edge from n to n′ with cost c(n, n′):

h(n) ≤ c(n, n′) + h(n′)

In words, the estimate at n is never more than the cost of one step plus the estimate after the step. It is the triangle inequality for estimates. Check one edge from the figure: A → B costs 2, h(A) = 5, h(B) = 3, and 5 ≤ 2 + 3. Every edge in the figure satisfies it. Consistency implies admissibility, and it means that the first time A\\* expands a state it has already found the cheapest path to it, so a "closed set" of expanded states never needs reopening.

Where heuristics come from:

- **Geometry.** For road distance, the straight-line distance is admissible because no road can be shorter than a straight line. For travel *time*, divide straight-line distance by the **maximum** speed, not the average, or the estimate can exceed the truth.
- **Relaxed problems.** Remove a rule and solve the easier problem exactly. In a grid where you move one cell at a time, ignoring walls gives the Manhattan distance |Δrow| + |Δcol|, which is admissible.
- **h = 0.** Always admissible, and turns A\\* into uniform-cost search. Safe, but you lose all guidance.

The trade-off is between accuracy and cost: the closer h is to h\\* without exceeding it, the fewer states A\\* expands. An **inadmissible** heuristic, such as multiplying a good one by 1.5, is sometimes used on purpose ("weighted A\\*") to find a good-enough path faster, accepting that it may not be optimal.`,
        check: { q: 'A van routing system measures cost in minutes. Which heuristic is admissible?', options: ['Straight-line distance divided by the average speed across the city', 'Straight-line distance divided by the fastest speed on any road', 'Straight-line distance in kilometres, used directly as minutes', 'Twice the straight-line travel time at the usual speed limit'], answer: 1, why: 'Dividing by the fastest possible speed gives a time that no real route can beat, so it never overestimates. Using the average speed can overestimate when fast roads exist.' } },

      { h: 'A* in Python', md: `A priority queue does the bookkeeping. Python's heapq module keeps a list ordered so that the smallest item is popped first, in O(log n) time per push or pop.

~~~python
import heapq

def astar(graph, h, start, goal):
    """graph: {node: [(neighbour, cost), ...]}; h: function node -> estimate."""
    frontier = [(h(start), 0, start, [start])]   # (f, g, node, path)
    best_g = {start: 0}
    while frontier:
        f, g, node, path = heapq.heappop(frontier)
        if node == goal:
            return path, g
        if g > best_g.get(node, float("inf")):
            continue                              # stale entry, skip it
        for nbr, cost in graph.get(node, []):
            new_g = g + cost
            if new_g < best_g.get(nbr, float("inf")):
                best_g[nbr] = new_g
                heapq.heappush(frontier, (new_g + h(nbr), new_g, nbr, path + [nbr]))
    return None, float("inf")

G = {"S": [("A", 1), ("B", 4)], "A": [("B", 2), ("C", 5)],
     "B": [("C", 1), ("D", 4)], "C": [("G", 3)], "D": [("G", 2)], "G": []}
H = {"S": 6, "A": 5, "B": 3, "C": 2, "D": 2, "G": 0}
print(astar(G, H.get, "S", "G"))    # (['S', 'A', 'B', 'C', 'G'], 7)
~~~

Three details deserve attention.

1. **The goal test happens when a node is popped, not when it is pushed.** A cheaper route to the goal might still be waiting in the frontier when the goal is first discovered. Testing at push time is a classic bug that returns suboptimal paths.
2. **Stale entries.** heapq has no "decrease priority" operation, so when a cheaper route to a node is found we simply push a new entry. The old, more expensive entry is skipped when it surfaces, which is what the "stale entry" check does.
3. **Storing the full path in every entry** is simple and fine for teaching. For large graphs, store a parent pointer per node instead and rebuild the path at the end, which saves memory.

Set h to a function that always returns 0 and the same code becomes uniform-cost search, which is a useful way to test it: both must return the same cost.` },

      { h: 'Rules and logic: forward and backward chaining', md: `The second pillar of symbolic AI is **knowledge representation and inference**. You store **facts** ("the patient has a cough") and **rules** of the form IF conditions THEN conclusion, and an **inference engine** derives new facts.

Here is a toy rule base for a clinic's infection-control workflow. It is for illustration only, not clinical guidance.

- R1: IF temperature ≥ 38.0 °C THEN fever
- R2: IF fever AND cough THEN respiratory_symptoms
- R3: IF respiratory_symptoms AND recent_travel THEN order_travel_panel
- R4: IF order_travel_panel THEN notify_infection_control
- R5: IF fever AND rash THEN dermatology_review

Known facts: temperature = 39.2 °C, cough, recent_travel.

**Forward chaining** is data-driven. Repeatedly scan the rules, fire any rule whose conditions are all known facts, and add its conclusion, until a full pass adds nothing new.

- Pass 1: R1 fires (39.2 ≥ 38.0) → add fever. R2 now fires → add respiratory_symptoms. R3 fires → add order_travel_panel. R4 fires → add notify_infection_control. R5 cannot fire: no rash.
- Pass 2: nothing new. Stop.

Four new facts were derived, and each one has a trace: notify_infection_control because of R4, because of R3, because of R2 and the cough, because of R1 and the measured temperature. That chain of reasons is the main selling point of rule systems.

**Backward chaining** is goal-driven. Start from a question, "should we notify infection control?", and work backwards: R4 needs order_travel_panel; R3 needs respiratory_symptoms and recent_travel; recent_travel is a known fact; R2 needs fever and cough; R1 proves fever. Backward chaining only looks at rules relevant to the question, which is efficient when there are thousands of rules and you care about one conclusion. Logic programming languages such as Prolog work this way.

Formally, a rule IF p₁ ∧ p₂ THEN q is the logical implication (p₁ ∧ p₂) → q, and both procedures apply the inference rule **modus ponens**: from p and p → q, conclude q. For rule bases of this simple form (Horn clauses), forward chaining is guaranteed to derive every fact that logically follows, and it terminates because each pass either adds a fact or stops.`,
        check: { q: 'A rule base has 5,000 rules and a user asks one yes/no question. Which strategy usually does less work?', options: ['Forward chaining, because it fires each rule once and then it is done', 'Backward chaining: it only looks at rules that bear on the question', 'Breadth-first search over all facts, which finds the shortest proof', 'Both always do the same amount of work, because the rules are the same'], answer: 1, why: 'Backward chaining starts from the goal and follows only the relevant rules. Forward chaining derives everything it can, whether or not it is needed.' } },

      { h: 'Pitfalls of search and rules', md: `**Search pitfalls.**

- **Exponential growth.** The b^d estimate is not academic. A puzzle with branching factor 3 and solution depth 30 has about 3³⁰ ≈ 2 × 10¹⁴ paths. Good heuristics, pruning repeated states and smarter formulations matter more than faster hardware.
- **Repeated states.** Many problems reach the same state by different routes. Without a record of visited states (or the best g per state, as in the code above), search wastes time re-exploring, and DFS can loop forever on cyclic graphs.
- **Overestimating heuristics.** A heuristic in the wrong units or built from averages silently breaks optimality. Test it: on a sample of states, compute the true cost with uniform-cost search and check h never exceeds it.
- **Wrong cost model.** A* optimises exactly the cost you give it. If the business cares about lateness but costs are in kilometres, you will get short routes that miss delivery windows.

**Rule pitfalls.**

- **Brittleness.** Rules cover only the cases their authors thought of. A new product, a new drug or a new fraud pattern falls through.
- **Conflicts.** Two rules can fire with contradictory conclusions. Engines need an explicit **conflict-resolution strategy**: priority order, most-specific rule wins, or a human decides. Leaving it to "whichever fires first" makes behaviour depend on file order.
- **Rule explosion.** Rule bases grow by accretion. After a few years, nobody can say what a change to rule 412 will do. Version rules like code, test them against a suite of cases, and retire unused ones.
- **Knowledge-acquisition bottleneck.** Experts find it hard to state what they do in explicit rules. This bottleneck limited the expert systems of the 1980s and is one reason machine learning took over tasks where examples are easier to collect than rules.` },

      { h: 'Where symbolic AI is used today', md: `Symbolic methods did not disappear when machine learning arrived. They moved into places where guarantees, transparency or exact optimisation matter.

- **Routing and navigation.** Map and logistics services run shortest-path search over road graphs, with A\\* variants and heavy preprocessing so queries over continental networks return quickly. Warehouse robots plan paths on grids with the same ideas.
- **Games.** Chess engines combine deep search with evaluation functions; since AlphaZero, those evaluations are often learned, which makes them composite systems.
- **Planning and scheduling.** Airline crew rostering, factory scheduling and operating-theatre timetables are search and constraint-satisfaction problems, solved with dedicated solvers.
- **Business rules.** Credit eligibility, insurance underwriting rules, tax calculation, and sanctions screening run on rule engines because regulators and auditors need to see the exact logic applied to each case.
- **Medicine.** Expert systems have a long history here: MYCIN, built at Stanford in the 1970s, recommended antibiotics using a few hundred rules with certainty factors. Today, clinical decision support in hospital record systems uses rules for drug–drug interactions, allergy checks and dose limits, and clinical guidelines are often encoded as decision logic.
- **Software tooling.** Type checkers, query planners in databases and configuration validators all use search and logic.

The pattern to remember: symbolic AI is strongest where the world is well specified and correctness matters, and weakest where inputs are raw and fuzzy (images, free text, sensor noise). The next lesson shows how real systems combine the two.`,
        check: { q: 'Why do banks keep credit eligibility rules in a rule engine even when they also have ML risk models?', options: ['Rule engines are faster to train than models and they need no labelled data at all', 'Auditors need the exact logic applied to each applicant to be visible and fixed', 'ML models cannot handle numeric thresholds such as income or age limits well', 'Rule engines are always more accurate than ML models at predicting defaults'], answer: 1, why: 'Eligibility policy is known, stable and must be applied identically and transparently, which is what rules provide. The ML model handles the probabilistic risk estimate.' } },
    ],
    caseStudy: {
      title: 'The heuristic that quietly cost a courier 3% more driving',
      domain: 'business',
      md: `A regional courier (a composite scenario, figures illustrative) plans routes between pickup and delivery points on a road graph of its operating area. Costs are travel times in minutes, taken from speed profiles per road segment. The planning service runs A\\* many thousands of times a day as dispatchers re-plan around traffic.

An engineer speeds up the planner by changing the heuristic. The old heuristic was straight-line distance divided by 110 km/h, the fastest speed limit on any road in the area. The new one divides by 40 km/h, the fleet's average speed, "because it is more realistic". Queries get faster: the planner expands fewer nodes because h is now larger and pulls the search harder towards the goal.

Here is what went wrong, in numbers. Take a point 12 km in straight line from the depot.

- Old heuristic: 12 / 110 × 60 = 6.5 minutes. The true fastest route uses the ring motorway and takes 14 minutes. 6.5 ≤ 14, so h is admissible.
- New heuristic: 12 / 40 × 60 = 18 minutes. That is more than the true 14 minutes. h now **overestimates**, so A\\* is no longer guaranteed to find the fastest route. In practice it tends to prefer routes that head directly towards the goal on slower roads, because those look closer, and stops before discovering that the motorway detour is quicker.

The analytics team noticed when weekly fuel use rose while delivery counts were flat. They re-ran one week of 18,000 historical route queries with h = 0 (uniform-cost search, guaranteed optimal) and compared. With the new heuristic, 22% of routes were suboptimal, and total planned driving time was 3% higher. On a fleet driving 9,000 hours a week, 3% is 270 extra van hours a week.

The fix had three parts:

1. Restore an admissible heuristic: distance divided by the maximum speed.
2. Get speed from preprocessing instead of an inadmissible shortcut: the team precomputed exact travel times from every node to a few dozen landmark nodes, which allows a much tighter heuristic that is still admissible (this "landmark" technique is a standard approach in route planning).
3. Add a regression test: every night, 500 random queries are solved with both A\\* and uniform-cost search and must return identical costs.

The lesson: admissibility is not a theoretical nicety. It is the property that turns "fast" into "fast and correct", and it can be tested automatically.` },
    mistakes: [
      'Testing for the goal when a node is pushed onto the frontier. Test when it is popped, or A* may return a more expensive path found first.',
      'Building a heuristic from averages or in the wrong units, which can overestimate. Use a lower bound, such as distance divided by maximum speed, and test it against exact costs.',
      'Forgetting to track visited states or best costs, so search revisits states endlessly or loops on cycles.',
      'Assuming BFS finds the cheapest path when steps have different costs. BFS minimises the number of steps; use uniform-cost search or A* for weighted graphs.',
      'Letting rule conflicts be resolved by file order. Define an explicit priority or specificity strategy and test it.',
      'Treating a growing rule base as configuration rather than code. Version it, review changes, and keep a regression suite of cases.',
    ],
    interview: [
      { q: 'What is the difference between BFS, uniform-cost search and A*?', a: 'All three keep a frontier and differ in what they expand next. BFS expands the shallowest node, so it finds the fewest-steps path and assumes equal costs. Uniform-cost search expands the node with the lowest path cost g(n), so it finds the cheapest path with any non-negative costs. A* expands the node with the lowest g(n) + h(n), adding an estimate of remaining cost; with an admissible heuristic it is still optimal but usually expands far fewer nodes.' },
      { q: 'Why does an admissible heuristic guarantee that A* is optimal?', a: 'Suppose A* is about to return a suboptimal goal with cost C. Some node n on the optimal path, with true optimal cost C* < C, is still on the frontier. Because h never overestimates, f(n) = g(n) + h(n) ≤ C*. So f(n) < C, and A* would have expanded n before the suboptimal goal. Repeating the argument, it reaches the optimal goal first.' },
      { q: 'How would you design a heuristic for a grid robot that can move in four directions with unit cost?', a: 'Relax the problem by ignoring obstacles; the exact cost of the relaxed problem is the Manhattan distance, the sum of the absolute row and column differences. It never overestimates, because obstacles can only make paths longer, and it is consistent, because one move changes it by at most one. If diagonal moves were allowed I would switch to the octile or Chebyshev distance accordingly.' },
      { q: 'Explain forward chaining versus backward chaining with an example.', a: 'Forward chaining starts from known facts and fires rules until nothing new can be derived, like a monitoring system that derives every alert implied by incoming data. Backward chaining starts from a goal and looks for rules that conclude it, recursively proving their conditions, like answering "is this customer eligible for product X?". Forward suits continuous data and many conclusions; backward suits specific questions over large rule bases.' },
      { q: 'A business stakeholder wants to replace a 2,000-rule fraud engine with an ML model. What do you advise?', a: 'I would not replace it wholesale. First I would analyse which rules encode hard policy or regulation (keep those as rules), which ones are approximations of risk judgements (candidates for a model), and which rarely fire (retire them). Then introduce a model that scores risk alongside the remaining rules, compare on historical data and in a shadow period, and keep the rules as guardrails that override the model. That keeps auditability while gaining adaptability.' },
    ],
    keyPoints: [
      'A search problem needs states, an initial state, actions, action costs and a goal test.',
      'Search algorithms differ only in which frontier node they expand next.',
      'BFS finds the fewest-steps path but uses memory around b^d; DFS uses little memory but is not optimal.',
      'A* expands the lowest f(n) = g(n) + h(n); an admissible h (never overestimating) makes it optimal.',
      'Consistent heuristics satisfy h(n) ≤ c(n, n′) + h(n′) and are also admissible.',
      'Forward chaining derives everything from facts; backward chaining proves a specific goal.',
      'Rules give traceable, guaranteed logic but are brittle and must be maintained like code.',
    ],
    quiz: [
      { q: 'On a weighted graph, which algorithm is guaranteed to return the cheapest path without any heuristic?', options: ['Depth-first search', 'Breadth-first search', 'Uniform-cost search', 'Hill climbing'], answer: 2, why: 'Uniform-cost search expands by lowest path cost g(n). BFS minimises steps, not cost; DFS and hill climbing give no guarantee.' },
      { q: 'In the A* worked example, why was D never expanded?', options: ['D has no outgoing edges, so expanding it would lead nowhere', 'Its f = 9 was above the goal\'s f = 7 when the goal was popped', 'D was never discovered, because no edge from S leads to it', 'h(D) is zero, which tells A* that D can never reach the goal'], answer: 1, why: 'D entered the frontier with f = 7 + 2 = 9. The goal was popped at f = 7 first, so D never needed expanding.' },
      { q: 'h(n) = 0 for every n. What does A* become?', options: ['Depth-first search', 'Uniform-cost search', 'Breadth-first search, always', 'It stops working at all'], answer: 1, why: 'With h = 0, f = g, so A* expands by path cost alone: uniform-cost search.' },
      { q: 'Edge n → m costs 2, h(n) = 7, h(m) = 4. Is h consistent on this edge?', options: ['Yes, because 7 ≤ 2 + 4', 'No, because 7 > 2 + 4 = 6', 'Yes, because h(m) < h(n)', 'Consistency cannot be checked edge by edge'], answer: 1, why: 'Consistency requires h(n) ≤ c(n, m) + h(m). Here 7 > 6, so the condition fails on this edge.' },
      { q: 'A search problem has branching factor 4 and the goal is 10 steps deep. Roughly how many states might BFS generate?', options: ['40, which is 4 × 10', 'About 10,000, or 10⁴', 'About a million (4¹⁰)', 'About 10⁴⁰, far too many'], answer: 2, why: 'BFS may generate on the order of b^d = 4¹⁰ ≈ 1.05 million states.' },
      { q: 'Facts: A, B. Rules: A ∧ B → C; C → D; D ∧ E → F. After forward chaining, which facts are known?', options: ['A, B', 'A, B, C', 'A, B, C, D', 'A, B, C, D, F'], answer: 2, why: 'The first rule gives C, the second gives D. The third needs E, which is not known, so F is not derived.' },
      { q: 'Which is the best reason to keep a rule engine alongside an ML model in an insurance system?', options: ['Rules generalise better than models to cases they have never seen', 'Rules encode fixed policy that must be applied exactly and audited', 'Rules need no maintenance once they are written and tested at launch', 'ML models cannot output probabilities, so they need rules to decide'], answer: 1, why: 'Policy and regulation are known logic that must hold every time and be explainable; that is what rules are for.' },
    ],
    practice: {
      type: 'code',
      prompt: `Implement **astar(graph, h, start, goal)**.

- graph is a dict mapping each node to a list of (neighbour, cost) pairs, with non-negative costs. A node may be missing from the dict, meaning it has no outgoing edges.
- h is a **function** that takes a node and returns its heuristic estimate (assume it is admissible).
- Return a tuple (path, cost): the cheapest path as a list of nodes from start to goal, and its total cost.
- If start equals goal, return ([start], 0). If the goal is unreachable, return (None, float('inf')).

Use heapq. Remember to test for the goal when a node is popped, not when it is pushed. The tests check the worked example from the lesson and compare your answer with Dijkstra's algorithm on a random 15 × 15 grid with walls and the Manhattan-distance heuristic.`,
      starter: `import heapq

def astar(graph, h, start, goal):
    # frontier holds (f, g, node, path) tuples
    # your code here
    return None, float('inf')
`,
      tests: `import heapq
import numpy as np

G = {'S': [('A', 1), ('B', 4)], 'A': [('B', 2), ('C', 5)], 'B': [('C', 1), ('D', 4)],
     'C': [('G', 3)], 'D': [('G', 2)], 'G': []}
H = {'S': 6, 'A': 5, 'B': 3, 'C': 2, 'D': 2, 'G': 0}
path, cost = astar(G, lambda n: H[n], 'S', 'G')
assert path == ['S', 'A', 'B', 'C', 'G'], path
assert cost == 7, cost
assert astar(G, lambda n: H[n], 'S', 'S') == (['S'], 0)
p, c = astar({'X': [], 'Y': []}, lambda n: 0, 'X', 'Y')
assert p is None and c == float('inf')

# Random grid with walls: compare against Dijkstra
rng = np.random.default_rng(7)
N = 15
wall = rng.random((N, N)) < 0.25
wall[0, 0] = wall[N - 1, N - 1] = False
grid = {}
for r in range(N):
    for col in range(N):
        if wall[r, col]:
            continue
        nb = []
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, col + dc
            if 0 <= rr < N and 0 <= cc < N and not wall[rr, cc]:
                nb.append(((rr, cc), 1 + int(rng.integers(0, 3))))
        grid[(r, col)] = nb

def dijkstra(g, s, t):
    dist = {s: 0}
    pq = [(0, s)]
    while pq:
        d, n = heapq.heappop(pq)
        if n == t:
            return d
        if d > dist[n]:
            continue
        for m, w in g.get(n, []):
            if d + w < dist.get(m, float('inf')):
                dist[m] = d + w
                heapq.heappush(pq, (d + w, m))
    return float('inf')

goal = (N - 1, N - 1)
manhattan = lambda n: abs(n[0] - goal[0]) + abs(n[1] - goal[1])
p, c = astar(grid, manhattan, (0, 0), goal)
assert c == dijkstra(grid, (0, 0), goal), (c, dijkstra(grid, (0, 0), goal))
if p is not None:
    assert p[0] == (0, 0) and p[-1] == goal
    assert sum(dict(grid[a])[b] for a, b in zip(p, p[1:])) == c, 'path cost does not match returned cost'
print('All tests passed!')
`,
    },
    reading: [
      { title: 'A Formal Basis for the Heuristic Determination of Minimum Cost Paths', by: 'Peter Hart, Nils Nilsson and Bertram Raphael (IEEE Transactions on Systems Science and Cybernetics, 1968)', note: 'The original A* paper, including the optimality argument.' },
      { title: 'Artificial Intelligence: A Modern Approach (4th ed.)', by: 'Stuart Russell and Peter Norvig', note: 'Chapter 3 covers uninformed and informed search; the logic chapters cover forward and backward chaining.' },
      { title: 'Rule-Based Expert Systems: The MYCIN Experiments of the Stanford Heuristic Programming Project', by: 'Bruce Buchanan and Edward Shortliffe (eds.), 1984', note: 'A first-hand account of building and evaluating a medical expert system.' },
    ],
  },
  'ai-1-3': {
    minutes: 50,
    objectives: [
      'Explain why production AI systems usually combine several techniques, and what each one contributes',
      'Choose between learned models, rules, knowledge graphs, optimisation and LLMs for a given sub-task',
      'Sketch a composite architecture with clear interfaces and an explicit order of authority',
      'Turn a model probability into an action by minimising expected cost, with rules as overrides',
      'Evaluate a composite system end to end and anticipate how component errors compound',
    ],
    prerequisites: ['ai-1-1', 'ai-1-2'],
    visual: 'composite', visualAt: 2,
    sections: [
      { h: 'Why one technique is rarely enough', md: `The last two lessons gave you two families of AI. Learned models find fuzzy patterns in data but give no guarantees and can be hard to explain. Symbolic methods give guarantees and traces but break on cases nobody wrote down. Real problems almost always need both, plus a few other tools.

**Composite AI** is the practice of building one system out of several AI techniques, each assigned to the part of the problem it handles best. The term became popular in industry analyst reports around 2020, but the practice is older than the name: spam filters combined block-lists with learned classifiers, and chess engines combined search with evaluation functions, long before anyone called it composite.

Consider a single card payment. To decide what to do with it, a bank needs to:

1. **Estimate** how likely it is to be fraud from dozens of signals. Fuzzy, data-rich: a learned model.
2. **Enforce** sanctions law and internal policy. Exact and non-negotiable: rules.
3. **Relate** the card, device, merchant and account to known fraud rings. Relationships: a graph.
4. **Allocate** a limited team of analysts to the most valuable cases. Choice under constraints: optimisation.
5. **Explain** the decision to an analyst or customer in plain language. Language generation: an LLM, grounded in the facts above.

No single technique does all five well. A deep network could in principle learn to approximate the sanctions list, but "approximately obeys the law" is not acceptable. A rule engine could encode risk heuristics, but it would need thousands of rules and still miss new fraud patterns. The composite answer gives each job to the right tool and defines how they talk to each other.

The mindset shift is from "which model should I train?" to "which components solve this end to end, and who has the final say when they disagree?"` },

      { h: 'The toolbox: what each component is good and bad at', md: `Here are the usual ingredients, with the question each one answers best and its typical failure.

| Component | Best at | Typical failure |
|---|---|---|
| Classical ML (trees, linear models) | Probabilities and predictions from tabular data | Silent degradation when data drifts |
| Deep learning | Perception from raw images, audio, text | Opaque; needs much data; overconfident outside training data |
| Rules and logic | Known policy, regulation, hard limits | Brittle; rule bases grow unmanageable |
| Knowledge graphs | Entities and relationships, multi-hop facts | Incomplete or stale facts |
| Search and optimisation | Best choice under constraints (routes, schedules, allocations) | Optimises exactly the objective you wrote, even a wrong one |
| LLMs | Understanding and producing language, flexible extraction | Fluent but unsupported statements |

A **knowledge graph** deserves a sentence of definition because it is the least familiar. It stores facts as **triples** (subject, relation, object): (warfarin, interacts_with, aspirin), (card_123, used_on, device_9), (device_9, linked_to, account_77). Queries follow edges: "which accounts share a device with an account confirmed as fraud?" is a two-hop question that is slow in tables and natural in a graph. Graphs supply context that models and rules can use as features or conditions.

A rule of thumb for assignment:

- If the logic is **known and must always hold**, use rules.
- If the pattern is **fuzzy and you have representative labelled data**, learn it.
- If you are **choosing among many options under constraints**, optimise.
- If the knowledge is **relational**, store it in a graph.
- If the input or output is **natural language**, consider an LLM, and keep its output checkable.

Notice that the table is also a risk register: every component you add brings its typical failure with it, so you need a check for each.`,
        check: { q: 'A hospital must never let a prescription exceed a published maximum daily dose. Which component should enforce this?', options: ['A neural network trained on past prescriptions', 'A rule with the published limit', 'An LLM asked to check the dose', 'A clustering model'], answer: 1, why: 'The limit is known and must always hold, so it belongs in an explicit, testable rule. Learned or generated checks can miss it.' } },

      { h: 'Architecture patterns and order of authority', md: `Composite systems tend to follow a few recurring patterns.

- **Pipeline.** Components run in sequence, each consuming the previous output: perceive, predict, constrain, decide, explain. Simple to reason about; errors flow downstream.
- **Guardrail (override).** A rule or validator sits after a model and can veto or alter its output. "If the model approves but the payee is sanctioned, block."
- **Arbitration.** Several components propose answers and a policy picks: highest confidence, priority order, or escalate to a person when they disagree.
- **Human in the loop.** Uncertain or high-stakes cases go to a person; their decisions become new labels.
- **Orchestrator with tools.** An LLM decides which tools to call (a database query, a calculator, a rule engine, a search) and composes the result. This is how most "AI agents" are built, and it is composite by construction.

Whatever the pattern, write down the **order of authority** explicitly. The usual order, from strongest to weakest:

1. Legal and safety rules
2. Business policy rules
3. Optimisation under capacity constraints
4. Model-based expected-cost decision
5. Defaults

Then design **interfaces**: what each component receives and returns, in what units, with what range. A model that returns a probability in [0, 1] and a rule layer that expects a 0–1000 score is a production incident waiting to happen. Interfaces are where composite systems break, so they deserve schemas, validation and tests just like an API.

The figure shows the architecture used in the rest of this lesson.`,
        figure: {
          svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13"><defs><marker id="cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><g fill="var(--fig-soft)" stroke="currentColor"><rect x="8" y="115" width="82" height="56" rx="6"/><rect x="112" y="115" width="92" height="56" rx="6"/><rect x="226" y="115" width="100" height="56" rx="6" fill="var(--fig-accent)" fill-opacity="0.25"/><rect x="348" y="115" width="100" height="56" rx="6" stroke="var(--fig-accent-2)" stroke-width="2"/><rect x="470" y="115" width="100" height="56" rx="6"/><rect x="588" y="122" width="46" height="42" rx="6"/><rect x="230" y="16" width="220" height="50" rx="6"/><rect x="470" y="226" width="150" height="50" rx="6"/><rect x="250" y="226" width="150" height="50" rx="6"/></g><g fill="currentColor" text-anchor="middle"><text x="49" y="139">Payment</text><text x="49" y="156">event</text><text x="158" y="139">Feature</text><text x="158" y="156">builder</text><text x="276" y="139">ML model</text><text x="276" y="156">p(fraud)</text><text x="398" y="139">Rules and</text><text x="398" y="156">guardrails</text><text x="520" y="139">Optimiser</text><text x="520" y="156">review capacity</text><text x="611" y="147">Act</text><text x="340" y="37">Knowledge graph</text><text x="340" y="54">cards, devices, merchants</text><text x="545" y="247">LLM: reason note</text><text x="545" y="264">for the analyst</text><text x="325" y="247">Analyst review</text><text x="325" y="264">final label</text></g><g stroke="currentColor" stroke-width="1.5" marker-end="url(#cm)" fill="none"><line x1="90" y1="143" x2="110" y2="143"/><line x1="204" y1="143" x2="224" y2="143"/><line x1="326" y1="143" x2="346" y2="143"/><line x1="448" y1="143" x2="468" y2="143"/><line x1="570" y1="143" x2="586" y2="143"/><line x1="270" y1="66" x2="175" y2="113"/><line x1="380" y1="66" x2="395" y2="113"/><line x1="530" y1="171" x2="530" y2="224"/><line x1="470" y1="251" x2="402" y2="251"/><path d="M250 260 C 120 260, 60 230, 260 175" stroke-dasharray="5 4"/></g><text x="40" y="292" fill="currentColor">dashed: reviewed outcomes become training labels</text></svg>',
          caption: 'A composite fraud pipeline. A learned model estimates p(fraud) from features enriched by a knowledge graph; rules override the model; an optimiser allocates scarce analyst reviews; an LLM writes a reason note from structured facts; analyst decisions flow back as labels.' } },

      { h: 'Worked example: six payments through the pipeline', md: `Use these numbers throughout. Reviewing a payment costs the bank **R = £5** of analyst time and is assumed to catch fraud without upsetting a genuine customer. Wrongly blocking a genuine payment costs **F = £20** (support calls, lost goodwill, the customer using another card). Approving a fraudulent payment loses its full amount.

For a payment of amount A with fraud probability p from the model, the expected cost of each action is:

- approve: p × A
- review: R = 5
- block: (1 − p) × F = (1 − p) × 20

| | Amount | p | Approve | Review | Block | Model choice |
|---|---|---|---|---|---|---|
| T1 | £40 | 0.02 | 0.80 | 5 | 19.60 | approve |
| T2 | £900 | 0.30 | 270.00 | 5 | 14.00 | review |
| T3 | £2,500 | 0.90 | 2,250.00 | 5 | 2.00 | block |
| T4 | £15,000 | 0.0002 | 3.00 | 5 | 20.00 | approve |
| T5 | £60 | 0.01 | 0.60 | 5 | 19.80 | approve |
| T6 | £300 | 0.50 | 150.00 | 5 | 10.00 | review |

Now apply the **rules**, which outrank the model:

- T5 is to a country on the sanctions list, so it is **blocked**, regardless of its tiny fraud probability. Sanctions are law, not risk.
- T4 is over £10,000 from an unverified customer. Policy says such payments are **reviewed**. The model would have approved it, and on expected cost alone it would have been right; the rule exists because the cost of being wrong on a rare large payment is not well captured by an average.

Finally the **optimiser**. Suppose only **two** analyst reviews are available in this batch. T4's review is mandated by policy, so it takes one slot. One slot is left for T2 and T6. Each review is worth its **saving**: the cost of the best non-review action minus the review cost. For T2 that is min(270, 14) − 5 = 9; for T6 it is min(150, 10) − 5 = 5. T2 gets the slot. T6 falls back to its cheaper non-review action, **block** at £10, rather than approve at £150.

Final actions: T1 approve, T2 review, T3 block, T4 review, T5 block, T6 block. Every one of them can be explained by pointing at a number or a rule, which is exactly what an auditor will ask for.`,
        check: { q: 'If review capacity rose from two to three in the worked example, what would change?', options: ['Nothing would change in the decisions', 'T6 would be reviewed instead of blocked', 'T5 would be reviewed instead of blocked', 'T1 would be reviewed instead of approved'], answer: 1, why: 'With a third slot, T6 (saving £5) gets a review. T5 stays blocked by the sanctions rule and T1 never needed a review.' } },

      { h: 'The decision layer, formally', md: `The step from "the model says 0.30" to "send it for review" is where many ML projects go wrong, so it is worth stating precisely.

A model gives you **P(y | x)**: the probability of each outcome y (fraud or genuine) given the inputs x. You have a set of **actions** a (approve, review, block) and a **cost function C(a, y)**: what action a costs if the truth turns out to be y. The **expected cost** of an action is

E[C | a, x] = Σ_y P(y | x) · C(a, y)

Symbol by symbol: for each possible truth y, multiply the probability of that truth by what the action would cost in that case, and add the results. The **Bayes-optimal decision** is the action with the smallest expected cost.

For our bank, with p = P(fraud | x), amount A, block friction F and review cost R:

- approve: p · A + (1 − p) · 0 = p · A
- block: p · 0 + (1 − p) · F = (1 − p) · F
- review: R in both cases (by assumption)

Two consequences follow.

First, **the right threshold depends on the amount.** Approve beats review exactly when p · A < R, that is when p < R / A. For a £40 payment that threshold is 5 / 40 = 0.125; for a £900 payment it is 5 / 900 ≈ 0.0056. A single global threshold such as "flag if p > 0.5" ignores this and throws money away on both ends.

Second, **the probabilities must be calibrated.** Expected cost only works if, among payments where the model says 0.30, roughly 30% really are fraud. Many models, including boosted trees and neural networks, produce scores that rank well but are not calibrated. Check with a reliability curve and recalibrate (for example with isotonic or Platt scaling) before feeding scores into a cost-based decision.

Rules and optimisation then modify this baseline: rules remove actions that are not allowed, and capacity constraints turn independent per-payment choices into an allocation problem, solved here by ranking on saving.`,
        check: { q: 'With review cost £5, above what fraud probability should a £200 payment stop being approved (ignoring blocking)?', options: ['0.5', '0.025', '0.25', '0.005'], answer: 1, why: 'Approve beats review while p × 200 < 5, so the threshold is 5 / 200 = 0.025.' } },

      { h: 'A composite pipeline in code', md: `Here is a compact version of the architecture on synthetic data: a logistic regression provides p, an expected-cost layer chooses actions, and rules override. In a real system each layer would be a separate, tested component.

~~~python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 5000
df = pd.DataFrame({
    "amount": rng.lognormal(4, 1.2, n).round(2),
    "night": rng.random(n) < 0.2,
    "new_device": rng.random(n) < 0.1,
    "country": rng.choice(["GB", "FR", "XA"], n, p=[0.7, 0.29, 0.01]),
    "verified": rng.random(n) < 0.8,
})
# synthetic truth: fraud is likelier at night, on new devices, for larger amounts
logit = -5 + 1.2 * df.night + 2.0 * df.new_device + 0.4 * np.log(df.amount)
df["fraud"] = rng.random(n) < 1 / (1 + np.exp(-logit))

# 1. Learned component: probability of fraud
X = np.column_stack([np.log(df.amount), df.night, df.new_device])
model = LogisticRegression().fit(X[:4000], df.fraud[:4000])
test = df.iloc[4000:].copy()
test["p"] = model.predict_proba(X[4000:])[:, 1]

# 2. Decision layer: expected cost of approve, review, block
costs = np.column_stack([test.p * test.amount,
                         np.full(len(test), 5.0),
                         (1 - test.p) * 20.0])
test["action"] = np.array(["approve", "review", "block"])[costs.argmin(axis=1)]

# 3. Rules override the model (applied last, so they win)
test.loc[(test.amount > 10000) & ~test.verified, "action"] = "review"
test.loc[test.country == "XA", "action"] = "block"   # XA: placeholder sanctioned code
print(test.action.value_counts())
~~~

Read the order of the last three steps carefully: it *is* the order of authority. The sanctions rule runs last, so nothing can undo it. If someone later adds a "VIP customers are always approved" line after it, they have silently put a business preference above the law. In production, make this ordering explicit and tested rather than relying on line order, which is what the practice exercise asks you to do.

What is missing here, deliberately: the capacity optimiser, the knowledge-graph features, the LLM note, monitoring, and calibration of p. Each is a separate component with its own tests.` },

      { h: 'Pitfalls: compounding errors, authority and feedback', md: `**Errors compound.** If a pipeline has four components that must all be right and each is right 95% of the time independently, the whole is right 0.95⁴ ≈ 0.81 of the time: about one case in five goes wrong somewhere. Errors are rarely independent in practice, but the lesson stands: **evaluate end to end**, on realistic cases, not just each component on its own benchmark.

**Unclear authority.** When the model and a rule disagree and nobody decided in advance who wins, the answer ends up being whatever the code happens to do. Write the order of authority down, encode it in one place, and log which component made each final decision.

**Interface drift.** One team rescales the model output from probabilities to a 0–1000 score; the rule layer still compares it with 0.8. Nothing crashes, and every payment is flagged. Validate ranges and units at every interface and alert on sudden shifts in the distribution of each component's output.

**Feedback loops.** Analysts only see the payments the system sent them. If reviewed outcomes become training labels, the model learns from a biased sample: it never sees what happened to payments it approved without review. Keep a small random sample of decisions for review or follow-up regardless of score, so you can estimate performance honestly.

**LLMs as decision makers.** An LLM is good at writing the reason note from structured facts. It should not be the component that decides whether to block a payment or which dose is safe, unless its output is checked by something deterministic. Feed it facts, constrain its output format, and validate what it produces.

**Hidden coupling.** Composite systems accumulate glue code, configuration and implicit dependencies between components. Sculley and colleagues described this as hidden technical debt in machine learning systems: the model is a small box in the middle of a large amount of surrounding machinery. Budget engineering time for that machinery.`,
        check: { q: 'Five components must all be correct, each independently correct 98% of the time. Roughly how often is the whole pipeline correct?', options: ['98%', 'About 90%', 'About 50%', '100%'], answer: 1, why: '0.98⁵ ≈ 0.904. Small per-component error rates multiply into a noticeably larger system error rate.' } },

      { h: 'Where composite AI is used, and where it is heading', md: `Once you look for it, almost every serious AI product is composite.

- **Banking and payments.** Fraud and anti-money-laundering systems combine learned risk scores, graph analysis of linked accounts, sanctions rules and case-management queues, as in this lesson.
- **Insurance.** Claims triage combines policy rules, ML for complexity and fraud risk, image models for damage photos and LLMs for summarising free text.
- **Retail and supply chain.** Demand is forecast with ML, and the forecasts feed an optimiser that sets orders and stock levels under warehouse, budget and supplier constraints. A forecast alone does nothing until something decides.
- **Medicine.** Clinical decision support combines risk models (deterioration, readmission) with rule-based checks (interactions, allergies, dose limits), drug and condition knowledge bases, scheduling and, increasingly, LLM drafting of documentation under clinician review.
- **LLM applications.** Retrieval-augmented generation is composite: a search component retrieves documents, an LLM writes the answer, and validators check citations and policy. Agent frameworks add tool use: the LLM calls calculators, databases and APIs instead of guessing.

Research uses the term **neuro-symbolic AI** for systems that integrate neural learning with symbolic reasoning more tightly than a pipeline does, for example networks whose training is constrained by logical rules, or reasoning engines that use learned components. The engineering version in this lesson is looser, but the motivation is the same: learning for perception and pattern, symbols for structure, constraints and explanation.

For your career, composite thinking is a practical advantage. Interviewers and stakeholders rarely want "the best model"; they want a system that makes good decisions, obeys the rules, explains itself and keeps working next quarter.`,
      },
    ],
    caseStudy: {
      title: 'Discharge planning at a 600-bed hospital',
      domain: 'medicine',
      md: `A 600-bed teaching hospital (a composite scenario, figures illustrative) discharges about 400 adult medical patients a week. Its quality team wants fewer avoidable readmissions within 30 days. A transitional-care nurse team can phone and follow up 45 patients a week, and the follow-up clinic has 30 appointment slots a week. Before the project, slots were allocated first come, first served.

The team designed a composite system, one component per sub-task.

1. **Readmission model (classical ML).** A gradient-boosted model on structured record data (diagnoses, prior admissions, length of stay, medication count, lab trends) estimates 30-day readmission risk. On a year of historical discharges it ranks well, with an AUC of 0.74, and after isotonic calibration its predicted risks match observed rates within a few percentage points in each risk decile.
2. **Medication knowledge base (knowledge graph).** Drug–drug and drug–condition interaction facts from the pharmacy's licensed database flag discharges with high-risk combinations.
3. **Policy rules.** The hospital's own policies, written by the clinical leads: for example, patients discharged on a new anticoagulant get a pharmacist call within 3 days; patients flagged by the knowledge base get a pharmacist review before discharge. Rules outrank the model.
4. **Optimiser.** Each week it allocates nurse calls and clinic slots to maximise total expected readmissions prevented, assuming a call reduces a patient's risk by a fixed relative amount agreed with clinicians, subject to the capacity limits and to the rules' mandatory allocations.
5. **LLM drafting.** An LLM drafts a plain-language discharge letter from the structured discharge summary. A nurse edits and signs every letter; the LLM never sees free-form questions from patients.

The numbers in a typical week: 400 discharges; rules mandate pharmacist contact for 38 of them; the optimiser assigns the 45 nurse calls mostly to patients with predicted risk above 25%, of whom there are about 70; the 30 clinic slots go to the highest-risk patients who cannot be managed by phone.

The team evaluated end to end, not per component. In a 12-week pilot on two wards, the share of high-risk patients (predicted risk above 25%) who received any follow-up before day 7 rose from 41% to 78%. Readmission itself was tracked as the primary outcome for a longer period, because 12 weeks of two wards is too few patients to detect a modest change reliably.

They also found an interface bug in week 2: the record system exported medication doses in mixed units (mg and micrograms), so one rule fired on several patients it should not have. A unit check at the interface fixed it. Composite systems fail at the joins.` },
    mistakes: [
      'Searching for one model to do everything. Split the problem into sub-tasks and give each to the technique that fits it.',
      'Leaving the order of authority implicit. Write down which component wins on conflict (law and safety rules first) and encode it in one tested place.',
      'Thresholding probabilities at 0.5 by habit. Choose actions by expected cost, which makes thresholds depend on what is at stake.',
      'Feeding uncalibrated scores into cost calculations. Check calibration and recalibrate before using probabilities as probabilities.',
      'Evaluating components only in isolation. Errors compound and interfaces break; measure the whole system on realistic cases.',
      'Training only on reviewed cases. Keep a random audit sample so the feedback loop does not hide errors on cases the system never sent for review.',
    ],
    interview: [
      { q: 'What is composite AI and why would you use it?', a: 'It is building one system from several AI techniques, each handling the sub-task it suits: learned models for fuzzy prediction, rules for known policy, graphs for relationships, optimisation for constrained choices, LLMs for language. You use it because real problems contain all of these sub-tasks, and combining them gives better reliability, explainability and data efficiency than forcing one technique to do everything.' },
      { q: 'How do you turn a fraud probability into a decision?', a: 'Define the actions and the cost of each action under each outcome, then choose the action with the lowest expected cost: for approve that is p times the amount, for block it is one minus p times the friction cost, for review it is the review cost. That gives amount-dependent thresholds. Then apply hard rules that remove disallowed actions, and if review capacity is limited, allocate reviews to the cases with the largest saving. All of it requires calibrated probabilities.' },
      { q: 'Your model approves a payment and a compliance rule blocks it. What should happen, and how do you make sure it does?', a: 'The compliance rule wins. I would define an explicit order of authority, with legal and safety rules on top, implement the final decision in one place that applies it, log which component determined each outcome, and have tests that assert the rule overrides any model output. I would also monitor how often rules override the model, because a sudden change signals drift in one of them.' },
      { q: 'How would you evaluate a composite system?', a: 'End to end on realistic historical cases or a shadow deployment, using the business or clinical outcome as the main metric, for example net fraud loss plus friction cost, or follow-up rates for high-risk patients. Then per component, to localise problems: calibration of the model, coverage and conflicts of the rules, constraint satisfaction of the optimiser, faithfulness of LLM output. I would also test interfaces with schema and range checks.' },
      { q: 'Where would you put an LLM in a clinical discharge system, and where would you not?', a: 'I would use it to draft patient letters or summaries from structured facts, with a clinician editing and signing, because that is a language task with a human check. I would not let it decide doses, interactions or who gets follow-up, because those need guaranteed logic or calibrated risk estimates. Those belong to rules, knowledge bases and validated models.' },
    ],
    keyPoints: [
      'Composite AI assigns each sub-task to the technique that fits it: learn, rule, graph, optimise or generate.',
      'Rules for known logic that must hold; learning for fuzzy patterns with representative data; optimisation for constrained choices.',
      'Write down and encode the order of authority: legal and safety rules override models.',
      'Choose actions by expected cost, E[C | a, x] = Σ P(y | x) C(a, y); thresholds then depend on the stakes.',
      'Expected-cost decisions need calibrated probabilities.',
      'Component errors compound and interfaces are where systems break: evaluate end to end and validate every join.',
      'Most real AI products, including RAG and LLM agents, are composite.',
    ],
    quiz: [
      { q: 'In the worked example, why is T5 blocked even though its fraud probability is only 0.01?', options: ['The model was wrong, and its true fraud probability was far higher than 0.01', 'The sanctions rule outranks the model: the payment is not allowed at all', 'Blocking is always the cheapest action when review capacity has run out', 'The optimiser ran out of review capacity, so the remaining payment was blocked'], answer: 1, why: 'Sanctions are a legal constraint, not a risk estimate. Rules at the top of the order of authority remove the approve action.' },
      { q: 'A £1,000 payment has p = 0.004 with review cost £5. On expected cost, which action is best (block friction £20)?', options: ['Approve: expected cost £4', 'Review: expected cost £5', 'Block: expected cost £19.92', 'All three cost the same here'], answer: 0, why: 'Approve costs 0.004 × 1000 = £4, less than review at £5 or block at 0.996 × 20 = £19.92.' },
      { q: 'Which task is the best fit for an optimiser in a composite system?', options: ['Estimating the fraud probability of each card payment as it arrives', 'Allocating 30 clinic slots among 70 patients to maximise benefit', 'Drafting a discharge letter for a patient from the ward notes', 'Storing known drug interactions so the system can look them up'], answer: 1, why: 'Choosing an allocation under a capacity constraint is an optimisation problem.' },
      { q: 'A model outputs well-ranked but uncalibrated scores. What breaks first in an expected-cost decision layer?', options: ['Nothing breaks, because a good ranking is all that the layer needs', 'Expected costs, because they treat the scores as true probabilities', 'The rules, because they read the scores as thresholds on probability', 'The knowledge graph, because it stores the scores as edge weights'], answer: 1, why: 'Expected cost multiplies probabilities by costs. If 0.3 does not mean 30%, the computed costs and chosen actions are wrong.' },
      { q: 'Analysts only review flagged payments, and reviewed outcomes become training labels. What is the risk?', options: ['Too much data: the labels pile up faster than the team can use them', 'A biased sample: it never sees outcomes of payments approved unreviewed', 'Labels become more accurate over time, so the model slowly overfits them', 'The rules stop working, because the model starts to override them often'], answer: 1, why: 'This is a feedback loop. A random audit sample of unflagged cases is needed to measure and correct it.' },
      { q: 'What does a knowledge graph contribute that a flat table handles poorly?', options: ['Pixel-level features from scanned documents such as cheques and IDs', 'Multi-hop links, such as accounts sharing a device with a fraudster', 'Faster training for the fraud model, because the graph is pre-indexed', 'Calibrated probabilities, because each edge stores a learned weight'], answer: 1, why: 'Graphs store entities and relations as edges, so questions that follow several relationships are natural queries.' },
      { q: 'Why is a RAG chatbot with a citation checker an example of composite AI?', options: ['It runs in the cloud, on several servers at once for each question', 'It combines retrieval, a generative model and a fixed validator', 'It is written in Python, which links many libraries together', 'It uses a large model with billions of parameters inside it'], answer: 1, why: 'Distinct techniques (search, generation, rule-based checking) each handle part of the task.' },
    ],
    practice: {
      type: 'code',
      prompt: `Build the decision layer of the fraud pipeline from the lesson. The constants SANCTIONED, LARGE_AMOUNT (10000), REVIEW_COST (5) and FRICTION_COST (20) are already defined.

**1. decide(txn, p)** — txn is a dict with keys 'amount', 'country', 'verified'; p is the model's fraud probability. Return a tuple (action, reason):

- If p is not between 0 and 1 inclusive, raise ValueError (never trust an interface).
- If txn['country'] is in SANCTIONED: ('block', 'sanctioned_country'). This rule outranks everything.
- Else if the amount is greater than LARGE_AMOUNT and the customer is not verified: ('review', 'large_unverified').
- Otherwise choose the action with the lowest expected cost: approve = p × amount, review = REVIEW_COST, block = (1 − p) × FRICTION_COST. Break ties in the order approve, review, block. Reason: 'expected_cost'.

**2. run_batch(txns, probs, capacity)** — return the list of final actions, one per payment, when at most capacity reviews are available:

- Rule-forced reviews (reason other than 'expected_cost') always happen, and use up capacity first.
- Remaining capacity goes to model-chosen reviews with the largest saving, where saving = min(approve cost, block cost) − REVIEW_COST.
- Model-chosen reviews that do not get a slot fall back to the cheaper of approve and block (approve on a tie).

The tests use the six payments from the worked example.`,
      setup: `SANCTIONED = {'XA', 'XB'}   # placeholder country codes
LARGE_AMOUNT = 10000.0
REVIEW_COST = 5.0
FRICTION_COST = 20.0
`,
      starter: `def decide(txn, p):
    # 1. validate p   2. hard rules   3. expected cost
    return ('approve', 'expected_cost')


def run_batch(txns, probs, capacity):
    # your code here
    return []
`,
      tests: `T = [
    {'amount': 40.0, 'country': 'GB', 'verified': True},
    {'amount': 900.0, 'country': 'GB', 'verified': True},
    {'amount': 2500.0, 'country': 'FR', 'verified': True},
    {'amount': 15000.0, 'country': 'GB', 'verified': False},
    {'amount': 60.0, 'country': 'XA', 'verified': True},
    {'amount': 300.0, 'country': 'DE', 'verified': True},
]
P = [0.02, 0.30, 0.90, 0.0002, 0.01, 0.50]
assert decide(T[0], P[0]) == ('approve', 'expected_cost')
assert decide(T[1], P[1]) == ('review', 'expected_cost')
assert decide(T[2], P[2]) == ('block', 'expected_cost')
assert decide(T[3], P[3]) == ('review', 'large_unverified'), 'the large-unverified rule must override the model'
assert decide(T[4], P[4]) == ('block', 'sanctioned_country'), 'the sanctions rule must override the model'
assert decide(T[5], P[5]) == ('review', 'expected_cost')
# sanctions beat the large-amount rule
assert decide({'amount': 20000.0, 'country': 'XB', 'verified': False}, 0.5) == ('block', 'sanctioned_country')
# verified large payments go to the cost comparison
assert decide({'amount': 20000.0, 'country': 'GB', 'verified': True}, 0.0001) == ('approve', 'expected_cost')
for bad in (-0.1, 1.5):
    try:
        decide(T[0], bad)
        raise AssertionError('invalid probability must raise ValueError')
    except ValueError:
        pass

assert run_batch(T, P, capacity=10) == ['approve', 'review', 'block', 'review', 'block', 'review']
assert run_batch(T, P, capacity=2) == ['approve', 'review', 'block', 'review', 'block', 'block']
assert run_batch(T, P, capacity=1) == ['approve', 'block', 'block', 'review', 'block', 'block']
assert run_batch(T, P, capacity=0) == ['approve', 'block', 'block', 'review', 'block', 'block'], 'rule-forced reviews always happen'
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Hidden Technical Debt in Machine Learning Systems', by: 'D. Sculley et al. (NeurIPS 2015)', note: 'Why the model is a small part of a production ML system, and where the surrounding complexity comes from.' },
      { title: 'Knowledge Graphs', by: 'Aidan Hogan et al. (ACM Computing Surveys, 2021)', note: 'A thorough survey of how knowledge graphs are represented, queried and built.' },
      { title: 'Neurosymbolic AI: The 3rd Wave', by: 'Artur d\'Avila Garcez and Luís Lamb', note: 'The research view of integrating neural learning with symbolic reasoning.' },
      { title: 'Artificial Intelligence: A Modern Approach (4th ed.)', by: 'Stuart Russell and Peter Norvig', note: 'The chapters on making simple decisions explain expected utility, the basis of the decision layer.' },
    ],
  },
  'ai-1-4': {
    minutes: 50,
    objectives: [
      'Trace how bias enters an AI system at each stage, from data collection to deployment',
      'Compute selection rate, true and false positive rates and precision per group, and the fairness gaps between groups',
      'Explain demographic parity, equal opportunity, equalised odds and predictive parity, and why they cannot all hold at once',
      'Apply basic privacy practice: data minimisation, the limits of de-identification, and what differential privacy offers',
      'Describe the accountability artefacts a responsible AI project produces: documentation, oversight, monitoring',
    ],
    prerequisites: ['ai-1-1'],
    sections: [
      { h: 'Why ethics is an engineering topic', md: `A model that scores loan applicants, flags patients for extra care or ranks job candidates is not just a statistical object. It is a **decision policy applied to people**, often thousands of times a day, with nobody looking at each decision. Small systematic errors become large, repeated harms, and they tend to land on the people with the least power to notice or object.

Responsible AI is the set of practices that keep those harms visible and under control. For a data scientist it comes down to four questions you can actually work on:

1. **Fairness.** Does the system's error, or its benefit, fall unevenly across groups of people?
2. **Privacy.** Are we collecting, keeping and exposing only the personal data we need?
3. **Transparency.** Can the people affected, and the people accountable, understand what the system does and why?
4. **Accountability.** Who is responsible for outcomes, how are problems detected, and how are they fixed?

None of these is solved by good intentions. They need measurements, documentation and processes, the same way reliability does. And there is no purely technical answer to the hardest part: choosing which notion of fairness matters for a particular decision is a value judgement that involves the business, legal advisers and, ideally, the people affected. Your job is to make the trade-offs explicit and measurable so that decision can be made well.

This lesson gives you the vocabulary, the core metrics (with a worked example you can compute by hand), the main privacy pitfalls, and the artefacts responsible teams produce.` },

      { h: 'Where bias comes from', md: `"Bias" in this context means systematic differences in how a system treats groups of people that are not justified by the task. It can enter at every stage of the lifecycle. A useful taxonomy, following Suresh and Guttag:

- **Historical bias.** The world the data records is itself unequal. A hiring model trained on past hires learns past preferences, even with perfectly accurate data.
- **Representation bias.** Some groups are under-sampled. A skin-lesion classifier trained mostly on lighter skin will be less reliable on darker skin.
- **Measurement bias.** The features or labels are proxies that mean different things for different groups. "Arrests" is a proxy for "crime" that also reflects where police patrol.
- **Aggregation bias.** One model is fitted to groups whose relationships genuinely differ, for example a clinical marker whose normal range differs by sex or ancestry.
- **Evaluation bias.** The benchmark does not represent the population of use, so good test scores hide poor performance for some groups.
- **Deployment bias.** The system is used for a purpose or in a context it was not designed for.

Measurement bias in the label is the most dangerous, because it is invisible to standard metrics. The best-known example comes from Obermeyer and colleagues, writing in *Science* in 2019. A widely used commercial algorithm identified patients for a care-management programme by predicting their future **healthcare costs**, used as a proxy for health **need**. Because less money had historically been spent on Black patients with the same level of illness, the model, which was accurate at predicting cost, systematically underestimated how sick Black patients were. At the same risk score, Black patients were considerably sicker than white patients. When the authors reformulated the label to measure health more directly, much of the disparity was removed.

Note that removing the race column would not have helped: the model never used race. The bias lived in the choice of label. Likewise, dropping a protected attribute rarely removes bias from features, because **proxies** such as postcode, school, name or purchase history can encode it.`,
        check: { q: 'In the Obermeyer et al. study, what was the root cause of the disparity?', options: ['The model used race directly as one of its input features', 'The label, healthcare cost, was a biased proxy for need', 'The model was not accurate at predicting healthcare cost', 'The training set was too small for the minority patients'], answer: 1, why: 'The model predicted cost well. Cost reflected unequal historical spending, so using it as a proxy for need built that inequality into the scores.' } },

      { h: 'Measuring fairness: a worked example', md: `A lender's model approves or declines applicants. Afterwards we learn who would have repaid. Call "would repay" the positive class and "approved" a positive prediction. Here are the results for two groups of 100 applicants each:

| | Group A | Group B |
|---|---|---|
| Would repay (actual positives) | 60 | 40 |
| Would not repay (actual negatives) | 40 | 60 |
| Approved and would repay (TP) | 45 | 26 |
| Declined but would repay (FN) | 15 | 14 |
| Approved but would not repay (FP) | 5 | 4 |
| Declined and would not repay (TN) | 35 | 56 |

From these counts, four rates per group:

- **Selection rate** = approved / all = (TP + FP) / n. A: 50 / 100 = **0.50**. B: 30 / 100 = **0.30**.
- **True positive rate (TPR)** = TP / (TP + FN), the share of good applicants who are approved. A: 45 / 60 = **0.75**. B: 26 / 40 = **0.65**.
- **False positive rate (FPR)** = FP / (FP + TN), the share of bad risks who are approved. A: 5 / 40 = **0.125**. B: 4 / 60 ≈ **0.067**.
- **Precision (PPV)** = TP / (TP + FP), the share of approvals that repay. A: 45 / 50 = **0.90**. B: 26 / 30 ≈ **0.867**.

Now compare groups:

- **Demographic parity difference** = 0.50 − 0.30 = **0.20**. The **disparate impact ratio** is 0.30 / 0.50 = **0.60**. In US employment practice, the "four-fifths rule" treats a ratio below 0.8 as evidence of adverse impact worth investigating, so this would be flagged.
- **Equal opportunity difference** = 0.75 − 0.65 = **0.10**. Among people who would repay, those in group B are approved less often.
- FPR difference ≈ 0.058; precision difference ≈ 0.033.

Interpretation matters. The groups have different base rates of repayment (0.60 versus 0.40), so even a perfect model would have selection rates of 0.60 and 0.40, a demographic parity difference of 0.20. Part of the gap reflects the base rates; part, shown by the TPR gap, is the model treating good applicants in group B worse. Whether the base rates themselves reflect historical unfairness is a question the numbers cannot answer.`,
        figure: {
          svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13"><g stroke="currentColor"><line x1="80" y1="250" x2="610" y2="250"/><line x1="80" y1="40" x2="80" y2="250"/><line x1="75" y1="197.5" x2="80" y2="197.5"/><line x1="75" y1="145" x2="80" y2="145"/><line x1="75" y1="92.5" x2="80" y2="92.5"/><line x1="75" y1="40" x2="80" y2="40"/></g><g fill="currentColor" text-anchor="end"><text x="70" y="254">0</text><text x="70" y="201">0.25</text><text x="70" y="149">0.50</text><text x="70" y="96">0.75</text><text x="70" y="44">1.00</text></g><text x="22" y="150" fill="currentColor" transform="rotate(-90 22 150)" text-anchor="middle">rate</text><g fill="var(--fig-accent)"><rect x="108" y="145" width="40" height="105"/><rect x="238" y="92.5" width="40" height="157.5"/><rect x="368" y="223.75" width="40" height="26.25"/><rect x="498" y="61" width="40" height="189"/></g><g fill="var(--fig-accent-2)"><rect x="152" y="187" width="40" height="63"/><rect x="282" y="113.5" width="40" height="136.5"/><rect x="412" y="236" width="40" height="14"/><rect x="542" y="68" width="40" height="182"/></g><g fill="currentColor" text-anchor="middle"><text x="128" y="140">0.50</text><text x="172" y="182">0.30</text><text x="258" y="87">0.75</text><text x="302" y="108">0.65</text><text x="388" y="218">0.125</text><text x="432" y="231">0.067</text><text x="518" y="56">0.90</text><text x="562" y="63">0.867</text><text x="150" y="270">Selection rate</text><text x="280" y="270">TPR</text><text x="410" y="270">FPR</text><text x="540" y="270">Precision</text></g><rect x="440" y="282" width="12" height="12" fill="var(--fig-accent)"/><text x="458" y="292" fill="currentColor">Group A</text><rect x="530" y="282" width="12" height="12" fill="var(--fig-accent-2)"/><text x="548" y="292" fill="currentColor">Group B</text></svg>',
          caption: 'Per-group rates for the lending example. The largest gap is in selection rate (0.50 vs 0.30), partly driven by different base rates; the TPR gap (0.75 vs 0.65) shows creditworthy applicants in group B are approved less often.' },
        check: { q: 'Group C has 80 actual repayers, of whom the model approves 60, and 20 non-repayers, of whom it approves 2. What is its true positive rate?', options: ['0.62', '0.75', '0.10', '0.97'], answer: 1, why: 'TPR = TP / (TP + FN) = 60 / 80 = 0.75. The 2 approvals of non-repayers affect the FPR (2 / 20 = 0.10), not the TPR.' } },

      { h: 'Fairness definitions, formally', md: `Write **Ŷ** for the model's decision (1 = approved), **Y** for the true outcome (1 = would repay) and **A** for group membership. Each fairness criterion is a statement about conditional probabilities being equal across groups a and b.

- **Demographic parity**: P(Ŷ = 1 | A = a) = P(Ŷ = 1 | A = b). The approval rate is the same regardless of group. It ignores Y entirely.
- **Equal opportunity** (Hardt, Price and Srebro, 2016): P(Ŷ = 1 | Y = 1, A = a) = P(Ŷ = 1 | Y = 1, A = b). Among people who truly qualify, the approval rate is the same: equal TPR.
- **Equalised odds**: equal TPR **and** equal FPR across groups. Errors in both directions are balanced.
- **Predictive parity**: P(Y = 1 | Ŷ = 1, A = a) = P(Y = 1 | Ŷ = 1, A = b). An approval means the same thing in every group: equal precision. Its close relative for scores is **calibration within groups**: among people given a risk score of 0.3, about 30% have the outcome, in every group.

Read the vertical bar as "given". P(Ŷ = 1 | Y = 1, A = a) is "the probability of being approved, given that you would repay and you are in group a".

These definitions conflict. A short identity shows why. For any group with base rate p = P(Y = 1):

FPR = (p / (1 − p)) × ((1 − PPV) / PPV) × TPR

Check it on group A: (0.6 / 0.4) × (0.1 / 0.9) × 0.75 = 1.5 × 0.111 × 0.75 = 0.125, which matches. Now suppose two groups have different base rates p. If you force equal PPV and equal TPR, the factor p / (1 − p) differs, so FPR must differ. You cannot have predictive parity and equalised odds at the same time, except for a perfect classifier or equal base rates. Chouldechova (2017) and Kleinberg, Mullainathan and Raghavan (2016) proved results of this kind, which arose from the debate over the COMPAS recidivism tool.

So "make the model fair" is not a well-defined instruction. You must choose which criterion matches the harm you care about. If the harm is denying deserving people an opportunity, equal opportunity is natural. If decision-makers act on scores and need them to mean the same thing for everyone, calibration matters. If the decision allocates a scarce benefit and historical data is distrusted, demographic parity may be argued for. Write the choice down, with the reason.`,
        check: { q: 'Two groups have different base rates. A model has equal precision and equal TPR across them. What must be true?', options: ['Their FPRs are also equal', 'Their FPRs differ', 'Their selection rates are equal', 'The model is perfect'], answer: 1, why: 'From FPR = (p / (1 − p)) × ((1 − PPV) / PPV) × TPR, equal PPV and TPR with different p force different FPRs (unless the model is perfect).' } },

      { h: 'Measuring fairness in code', md: `In practice you compute these rates with a group-by. Here is a synthetic lending example in which the score is equally informative on average but noisier for group B, as happens when one group has thinner credit histories.

~~~python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 10_000
df = pd.DataFrame({"group": rng.choice(["A", "B"], n)})
df["repays"] = rng.random(n) < np.where(df.group == "A", 0.6, 0.4)
# informative score, but noisier for group B (e.g. thinner credit files)
noise = np.where(df.group == "A", 0.15, 0.25)
df["score"] = 0.5 + 0.2 * (df.repays - 0.5) + rng.normal(0, noise)
df["approved"] = df.score > 0.55

def summary(d):
    pos, neg = d[d.repays], d[~d.repays]
    return pd.Series({
        "selection_rate": d.approved.mean(),
        "tpr": pos.approved.mean(),
        "fpr": neg.approved.mean(),
        "ppv": d[d.approved].repays.mean(),
    })

table = df.groupby("group")[["repays", "approved"]].apply(summary).round(3)
print(table)
~~~

On this run the output is:

| group | selection_rate | tpr | fpr | ppv |
|---|---|---|---|---|
| A | 0.456 | 0.645 | 0.174 | 0.847 |
| B | 0.412 | 0.612 | 0.280 | 0.590 |

The selection rates look close (difference 0.044), and a demographic-parity check alone would pass it. The other columns tell a different story. Because the score is noisier for group B, many more of group B's non-repayers clear the threshold (FPR 0.280 against 0.174), so an approval in group B is much less reliable (precision 0.590 against 0.847). Those approved but unable to repay end up in arrears, which is a real harm to them, not only to the lender.

Two lessons. First, **always report the full set of per-group rates**, not one summary gap. Second, **the cause here is data quality, not the threshold**: the fix is better information for group B (more data, alternative data sources), not just moving a cut-off. Libraries such as Fairlearn and AIF360 provide these metrics and mitigation methods, but a group-by like this is enough to start, and you will write the core functions in the practice exercise.` },

      { h: 'Mitigation: what you can change, and what it costs', md: `Once you have measured a gap and decided it matters, there are three places to intervene.

**Before training (pre-processing).**
- Fix the label: if it is a biased proxy, as in the healthcare-cost case, measure the real target. This is often the most effective change.
- Collect more representative data for under-served groups.
- Reweight or resample so groups are represented proportionally in training.

**During training (in-processing).**
- Add a fairness constraint or penalty to the objective, so the optimiser trades a little accuracy for a smaller gap. Methods exist for most fairness definitions.

**After training (post-processing).**
- Choose group-specific thresholds to equalise TPR or FPR. Hardt, Price and Srebro showed how to do this for equal opportunity and equalised odds.
- Change the **action** attached to the score. A high no-show risk can trigger a reminder call instead of overbooking; a high dropout risk can trigger tutoring instead of exclusion. This is frequently the cheapest and least controversial fix.

Every option has costs to state honestly. Fairness constraints usually reduce overall accuracy somewhat; how much depends on the data, and should be measured, not assumed. Group-specific thresholds require using the protected attribute at decision time, which may be restricted by law in some sectors and jurisdictions, such as consumer lending; involve legal advice before doing it. And improving one metric can worsen another, as the impossibility identity guarantees.

A responsible process looks like this: define the harm, choose the criterion that reflects it, measure before and after, compare a few mitigation options on both fairness and performance, document the decision and who made it, and monitor after deployment, because gaps can reappear as populations shift.` },

      { h: 'Privacy: collect less, assume re-identification', md: `Most AI systems in medicine and business train on personal data. Three principles cover most of what you need day to day.

**Data minimisation and purpose limitation.** Collect and keep only what the stated purpose needs, and do not quietly reuse it for something else. The EU's General Data Protection Regulation (GDPR) makes both legal principles, and it gives people rights concerning decisions based solely on automated processing that significantly affect them. Practically: drop columns you do not need before they reach the feature store, set retention periods, and restrict access by role.

**De-identification is weaker than it looks.** Removing names and ID numbers ("pseudonymisation") does not make data anonymous. Latanya Sweeney showed in the 1990s that ZIP code, date of birth and sex together uniquely identify most people in the United States, and she re-identified the medical record of the then Governor of Massachusetts in a supposedly anonymised hospital dataset by linking it to a public voter list. Rich data such as location traces, purchase histories or genomes is even easier to link. Treat pseudonymised data as personal data, which is also how the GDPR treats it.

**Models can leak their training data.** Overfitted models can reveal whether a person was in the training set (membership inference), and large generative models can sometimes reproduce memorised training text. Regularisation, deduplication and access controls help.

**Differential privacy** is the main formal tool. A computation is differentially private if its output distribution changes by at most a factor of e^ε when any one person's data is added or removed. **ε** (epsilon) is the privacy budget: smaller ε means stronger privacy and, usually, noisier results. It is achieved by adding carefully calibrated random noise to counts, gradients or statistics. The US Census Bureau used it for the 2020 census, and it is available in libraries for training models. It is not free: with small datasets the noise can swamp the signal.

In healthcare, add sector rules on top, such as HIPAA in the United States, which defines specific de-identification standards. When in doubt, ask your data protection officer before the data moves, not after.`,
        check: { q: 'A team removes names and patient numbers from a dataset but keeps full postcode, date of birth, sex and admission dates. Which statement is right?', options: ['The data is now anonymous, because no direct identifier remains in any row', 'It can likely be re-identified by linkage, so it is still personal data', 'Only names identify people, so removing them is enough for anonymity', 'Dates on their own cannot identify anyone, so the release is safe'], answer: 1, why: 'Combinations of quasi-identifiers such as postcode, birth date and sex can single out most individuals. This is pseudonymised, not anonymous, data.' } },

      { h: 'Accountability: documentation, oversight and monitoring', md: `Accountability means that for every deployed system someone can answer: what is it for, how well does it work and for whom, who decided to deploy it, and how will we know if it goes wrong.

**Documentation.** Two widely used templates:
- **Datasheets for datasets** (Gebru and colleagues): why the data was collected, how, from whom, with what consent, known gaps and recommended uses.
- **Model cards** (Mitchell and colleagues, 2019): intended use and out-of-scope uses, training and evaluation data, performance broken down by relevant groups, ethical considerations and caveats.

Writing them is useful even if nobody else reads them, because it forces the questions in this lesson to be answered before launch.

**Human oversight that is real.** "A human reviews every decision" means little if the reviewer sees 400 cases an hour and overrides none. Give reviewers the information and time to disagree, track override rates, and treat a near-zero override rate as a warning sign of automation bias rather than proof of a good model.

**Contestability.** People affected by a decision should be able to find out that a system was involved, get a meaningful reason, and ask for a human review. Design the reason codes and appeal path as part of the product.

**Monitoring.** Fairness and performance gaps drift as populations, products and data pipelines change. Log decisions with the inputs and model version, compute per-group metrics on a schedule, and alert on changes. Where outcomes arrive late (repayment, readmission), monitor input distributions and score distributions in the meantime.

**Regulation.** Rules are tightening. The EU AI Act, which entered into force in 2024, takes a risk-based approach: some practices are banned, and "high-risk" uses, which include creditworthiness assessment of individuals and AI in medical devices, carry obligations for risk management, data governance, documentation, human oversight and accuracy. Sector regulators in finance and health apply their own requirements. You do not need to be a lawyer, but you should know which regime applies to your system and build the documentation it will need from day one.`,
        check: { q: 'Reviewers override a loan model on 0.1% of cases after it launches. What is the most responsible interpretation?', options: ['The model is nearly perfect, so reviewers rarely find anything to correct', 'Possible automation bias: check reviewers have time and reason to disagree', 'Reviewers are no longer needed, so the review step can safely be removed', 'The override rate does not matter, as long as the overall accuracy stays high'], answer: 1, why: 'A near-zero override rate can mean reviewers are rubber-stamping. Oversight only works if disagreement is realistically possible.' } },
    ],
    caseStudy: {
      title: 'A no-show model that pushed waiting time onto deprived patients',
      domain: 'medicine',
      md: `An outpatient department (a composite scenario, figures illustrative) runs 2,400 appointments a month. About 12% of patients do not attend, wasting clinic time. The operations team builds a model that predicts no-shows and **double-books** the flagged slots: if the flagged patient does not come, the second patient is seen; if both come, one waits, often for an hour or more.

The model is reasonably accurate overall. Then an analyst splits the results by area deprivation, comparing the most deprived fifth of postcodes (group D, 600 appointments) with everyone else (group O, 1,800 appointments).

| | Group D | Group O |
|---|---|---|
| Appointments | 600 | 1,800 |
| Actual no-shows | 132 (22%) | 162 (9%) |
| Flagged and double-booked | 180 | 180 |
| Flagged and did not attend (TP) | 99 | 117 |
| Flagged but attended (FP) | 81 | 63 |

The rates: selection rate 180 / 600 = **0.30** for D against 180 / 1,800 = **0.10** for O. TPR is similar, 99 / 132 = **0.75** against 117 / 162 ≈ **0.72**, so by equal opportunity the model looks fair. But FPR is 81 / 468 ≈ **0.173** for D against 63 / 1,638 ≈ **0.038** for O.

Each false positive is a patient who came on time and found their slot double-booked. Group D holds 600 / 2,400 = **25%** of appointments but suffers 81 of the 144 collisions, **56%**. Patients from deprived areas, who already face more barriers to attending, are the ones made to wait. Some of them, after a long wait, may not come back, which would feed future no-show labels and make the model flag them even more: a feedback loop.

The team considered several options:

1. **Group thresholds to equalise FPR.** Technically possible, but it uses an area attribute at decision time and still leaves the double-booking harm in place.
2. **Change the action.** Use the same score to trigger help instead of overbooking: a reminder call, a text with transport information, an offer to switch to a telephone appointment.
3. **Fix the cause in the data.** Check whether past "no-shows" include cancellations the system failed to record, which were more common for patients without online access.

They chose 2 and 3. In a pilot, flagged patients received a reminder call and an easier rebooking route. Double-booking was kept only for clinics with surplus capacity. The team documented the choice, the per-group rates before and after, and a monthly check of FPR and waiting times by deprivation group in the model card.

The point is not that the model was wrong. It was accurate, and it still distributed harm unequally, because of what it was used for.` },
    mistakes: [
      'Dropping the protected attribute and declaring the model fair. Proxies carry the same information; measure outcomes by group instead (which needs the attribute for auditing).',
      'Reporting one fairness number. Show selection rate, TPR, FPR and precision for every group, because a model can pass one criterion and fail badly on another.',
      'Ignoring the label. If the target is a biased proxy for what you care about, no amount of tuning fixes it; change the label.',
      'Treating pseudonymised data as anonymous. Combinations of quasi-identifiers re-identify people; apply personal-data controls.',
      'Fixing the model when the harm comes from the action. Ask what the score triggers and whether a supportive action would remove the harm.',
      'Checking fairness once before launch. Populations and pipelines drift; schedule per-group monitoring and assign an owner.',
    ],
    interview: [
      { q: 'What is the difference between demographic parity and equal opportunity, and when would you prefer each?', a: 'Demographic parity asks for equal positive-decision rates across groups regardless of the true outcome. Equal opportunity asks for equal true positive rates: among people who truly qualify, each group is approved at the same rate. I prefer equal opportunity when labels are trustworthy and the harm is wrongly denying qualified people. Demographic parity can be argued for when the labels themselves reflect historical discrimination or when the decision allocates a benefit that should be shared proportionally.' },
      { q: 'Why can a model not satisfy all fairness definitions at once?', a: 'Because the rates are linked through the base rate. For a group, FPR equals p over one minus p, times one minus precision over precision, times TPR. If two groups have different base rates and you equalise precision and TPR, the FPRs must differ. Only a perfect classifier or equal base rates escapes this. So you have to choose the criterion that reflects the harm in your context and document why.' },
      { q: 'A colleague says "we removed gender, so the model cannot discriminate by gender". How do you respond?', a: 'Removing the attribute does not remove the information: other features such as job title, purchase history or name can act as proxies. Discrimination is about outcomes, so I would measure the per-group rates on a held-out set that includes gender for auditing only, and investigate any gaps. Without the attribute we cannot even check.' },
      { q: 'How would you handle privacy when building a readmission model from hospital records?', a: 'Work with the data protection and information governance teams from the start. Agree the purpose, extract only the fields needed, pseudonymise identifiers and keep the linkage key separately, restrict access by role, set retention periods, and train in a secure environment. Treat the pseudonymised data as personal data, check that published outputs cannot be used to re-identify individuals, and document all of it in the datasheet and model card.' },
      { q: 'What goes into a model card?', a: 'Intended use and out-of-scope uses; the model type and version; the training and evaluation data and how representative they are; performance metrics broken down by relevant groups and conditions; known limitations, ethical considerations and caveats; and who owns the model and how to report problems. It should be updated when the model or its use changes.' },
    ],
    keyPoints: [
      'A deployed model is a decision policy applied to people at scale; small systematic errors become repeated harms.',
      'Bias enters through history, representation, measurement, aggregation, evaluation and deployment; biased labels are the most hidden.',
      'Compute selection rate, TPR, FPR and precision for every group, and report the gaps between groups.',
      'Demographic parity, equal opportunity, equalised odds and predictive parity conflict when base rates differ; choose one deliberately and document why.',
      'Removing a protected attribute does not remove bias, and pseudonymised data is still personal data.',
      'Mitigate at the label and data first, then the objective or thresholds, and consider changing the action the score triggers.',
      'Accountability needs documentation (datasheets, model cards), real human oversight, contestability and ongoing per-group monitoring.',
    ],
    quiz: [
      { q: 'A model approves 40% of group X and 32% of group Y. What is the disparate impact ratio, and does it pass the four-fifths rule?', options: ['0.08, the gap, so it fails', '0.80: exactly at the 0.8 line', '1.25, which is above 1, so it passes', '0.32, the lower rate, so it fails'], answer: 1, why: '0.32 / 0.40 = 0.80. The four-fifths rule flags ratios below 0.8, so this is right on the boundary.' },
      { q: 'Which metric directly measures whether qualified people in each group are treated alike?', options: ['Selection rate in each group', 'True positive rate per group', 'Overall accuracy in each group', 'Precision of approvals per group'], answer: 1, why: 'TPR is the approval rate among people whose true outcome is positive, so equal TPR means qualified people are approved at the same rate.' },
      { q: 'In the code example, selection rates were close but group B had much lower precision. What was the main cause?', options: ['A biased threshold that was set lower for group B than for group A', 'The score was noisier for B, so more non-repayers cleared the bar', 'Group B had a higher base rate of repayment, which lowers precision', 'The model used the group column directly, which shifted B\'s scores'], answer: 1, why: 'Higher noise for group B raised its FPR. The issue is information quality, not the cut-off value.' },
      { q: 'A hospital uses predicted healthcare spending to select patients for extra care. What is the main fairness risk?', options: ['Spending is hard to predict, so the model will be inaccurate for everyone', 'Spending is a proxy for need that reflects unequal access to care', 'Care programmes are expensive, so the hospital will select too few people', 'The model will overfit to the patients with the very highest spending'], answer: 1, why: 'This is the label-bias mechanism found by Obermeyer et al.: groups with less historical spending at the same level of need get lower scores.' },
      { q: 'Smaller ε in differential privacy means…', options: ['Weaker privacy and less added noise', 'Stronger privacy and more noise', 'Faster training with the same accuracy', 'No effect at all on model accuracy'], answer: 1, why: 'ε bounds how much one person can change the output. A smaller bound needs more noise, giving stronger privacy and typically lower accuracy.' },
      { q: 'In the no-show case, which change addressed the harm most directly?', options: ['Retraining the model with more trees and a better-tuned depth', 'Using the score for reminder calls instead of double-booking', 'Removing the postcode feature so the model cannot see the area', 'Raising the threshold for everyone so fewer patients are flagged'], answer: 1, why: 'The harm came from the action (double-booking) falling on false positives. A supportive action removes that harm while keeping the benefit of the prediction.' },
      { q: 'Why is a near-zero human override rate a warning sign?', options: ['It proves the model is perfect, so the review step is wasted effort', 'Reviewers may be rubber-stamping, so the oversight is not real', 'It means the model is too slow, so reviewers accept it to save time', 'Regulators require a high override rate before a model can be used'], answer: 1, why: 'Oversight works only if reviewers can and do disagree; a near-zero rate needs investigation.' },
    ],
    practice: {
      type: 'code',
      prompt: `Write the core functions of a fairness audit. Inputs can be Python lists or numpy arrays: y_true (1 = positive outcome), y_pred (1 = positive decision) and group (any hashable labels).

1. **group_metrics(y_true, y_pred, group)** returns a dict mapping each group label to a dict with keys 'n', 'selection_rate', 'tpr', 'fpr' and 'ppv' (precision). When a denominator is zero (for example no positive predictions, so precision is undefined), return float('nan') rather than raising an error.
2. **demographic_parity_difference(y_pred, group)**: the largest selection rate minus the smallest.
3. **disparate_impact_ratio(y_pred, group)**: the smallest selection rate divided by the largest.
4. **equal_opportunity_difference(y_true, y_pred, group)**: the largest TPR minus the smallest.

The tests rebuild the lending example from the lesson (expect 0.20, 0.60 and 0.10 for the three gaps), check edge cases, and compare your functions with direct calculations on generated data.`,
      starter: `import numpy as np


def group_metrics(y_true, y_pred, group):
    # your code here
    return {}


def demographic_parity_difference(y_pred, group):
    return 0.0


def disparate_impact_ratio(y_pred, group):
    return 1.0


def equal_opportunity_difference(y_true, y_pred, group):
    return 0.0
`,
      tests: `import numpy as np

def block(tp, fn, fp, tn, name):
    y = [1] * tp + [1] * fn + [0] * fp + [0] * tn
    p = [1] * tp + [0] * fn + [1] * fp + [0] * tn
    return y, p, [name] * len(y)

ya, pa, ga = block(45, 15, 5, 35, 'A')
yb, pb, gb = block(26, 14, 4, 56, 'B')
y, p, g = ya + yb, pa + pb, ga + gb

m = group_metrics(y, p, g)
assert set(m) == {'A', 'B'}, 'one entry per group'
assert m['A']['n'] == 100 and m['B']['n'] == 100
assert abs(m['A']['selection_rate'] - 0.50) < 1e-9 and abs(m['B']['selection_rate'] - 0.30) < 1e-9
assert abs(m['A']['tpr'] - 0.75) < 1e-9 and abs(m['B']['tpr'] - 0.65) < 1e-9
assert abs(m['A']['fpr'] - 0.125) < 1e-9 and abs(m['B']['fpr'] - 4 / 60) < 1e-9
assert abs(m['A']['ppv'] - 0.90) < 1e-9 and abs(m['B']['ppv'] - 26 / 30) < 1e-9
assert abs(demographic_parity_difference(p, g) - 0.20) < 1e-9
assert abs(disparate_impact_ratio(p, g) - 0.60) < 1e-9
assert abs(equal_opportunity_difference(y, p, g) - 0.10) < 1e-9

# numpy arrays and a group with no positive predictions
yy = np.array([1, 0, 1, 0, 1, 1])
pp = np.array([0, 0, 0, 0, 1, 1])
gg = np.array(['x', 'x', 'x', 'x', 'y', 'y'])
mm = group_metrics(yy, pp, gg)
assert mm['x']['selection_rate'] == 0.0 and mm['x']['tpr'] == 0.0
assert np.isnan(mm['x']['ppv']), 'ppv with no positive predictions must be nan, not an error'
assert np.isnan(mm['y']['fpr']), 'fpr with no actual negatives must be nan'
assert demographic_parity_difference(pp, gg) == 1.0

# generated data: a model that is harsher on group 1
rng = np.random.default_rng(3)
n = 4000
grp = rng.integers(0, 2, n)
truth = (rng.random(n) < np.where(grp == 0, 0.5, 0.4)).astype(int)
score = truth * 0.3 + rng.random(n) - 0.15 * grp
pred = (score > 0.6).astype(int)
mg = group_metrics(truth, pred, grp)
sr0, sr1 = pred[grp == 0].mean(), pred[grp == 1].mean()
t0, t1 = pred[(grp == 0) & (truth == 1)].mean(), pred[(grp == 1) & (truth == 1)].mean()
assert abs(mg[0]['selection_rate'] - sr0) < 1e-9 and abs(mg[1]['tpr'] - t1) < 1e-9
assert abs(demographic_parity_difference(pred, grp) - abs(sr0 - sr1)) < 1e-9
assert abs(equal_opportunity_difference(truth, pred, grp) - abs(t0 - t1)) < 1e-9
assert abs(disparate_impact_ratio(pred, grp) - min(sr0, sr1) / max(sr0, sr1)) < 1e-9
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Fairness and Machine Learning: Limitations and Opportunities', by: 'Solon Barocas, Moritz Hardt and Arvind Narayanan', note: 'The standard textbook on fairness criteria, their conflicts and their limits.' },
      { title: 'Dissecting racial bias in an algorithm used to manage the health of populations', by: 'Ziad Obermeyer, Brian Powers, Christine Vogeli and Sendhil Mullainathan (Science, 2019)', note: 'The label-bias case discussed in this lesson; short and clearly argued.' },
      { title: 'Equality of Opportunity in Supervised Learning', by: 'Moritz Hardt, Eric Price and Nathan Srebro (NeurIPS 2016)', note: 'Defines equal opportunity and equalised odds and shows how to achieve them with thresholds.' },
      { title: 'Model Cards for Model Reporting', by: 'Margaret Mitchell et al. (FAT* 2019)', note: 'The template for documenting a model\'s intended use and per-group performance.' },
    ],
  },
};
