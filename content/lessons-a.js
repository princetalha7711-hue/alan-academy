// Hand-written lessons: Artificial Intelligence + Machine Learning.
// Shape: { sections:[{h, md, check?:{q,options,answer,why}}], visual, keyPoints, quiz, practice }
// practice.type 'code' runs in the browser (Pyodide) against `tests`; 'written' is graded by Alan.

export const LESSONS_A = {
  'ai-1-1': {
    visual: 'aimap',
    sections: [
      { h: 'A working definition', md: `**Artificial intelligence** is the field of building systems that perform tasks we would call intelligent if a person did them: recognising speech, translating text, planning a route, diagnosing a fault, writing code.

That definition is about *behaviour*, not *method*. A chess engine that searches millions of positions and a language model that predicts the next word are both AI, even though they work in completely different ways. Keep that in mind: AI is a goal; there are many methods.`,
        check: { q: 'Which statement best matches the definition of AI used here?', options: ['AI means neural networks', 'AI is any system doing tasks we would call intelligent', 'AI is software that learns from data', 'AI is robots'], answer: 1, why: 'AI is defined by the task, not the technique. Neural networks and learning are methods inside AI.' } },
      { h: 'AI ⊃ ML ⊃ DL', md: `Picture three nested circles (try the visual above):

- **AI** – the whole field. Includes hand-written rules, search, logic and planning.
- **Machine learning (ML)** – AI systems that *learn patterns from data* instead of being told the rules. A spam filter trained on labelled emails is ML.
- **Deep learning (DL)** – ML using *neural networks with many layers*. It powers image recognition, speech and large language models.

Every DL system is ML, and every ML system is AI — but not the other way around. A route planner using the A* algorithm is AI without being ML.` },
      { h: 'Narrow AI vs general AI', md: `Every AI system deployed today is **narrow**: excellent at a set of tasks, unreliable outside them. A model that detects pneumonia on chest X-rays cannot read a bank statement.

**Artificial general intelligence (AGI)** – a system as flexible as a person across most tasks – is a research goal and a subject of active debate. Large language models are *broader* than earlier systems but still fail in ways a person would not (confident errors, weak at some kinds of reasoning). As a practitioner, design for narrow systems: clear task, clear metric, clear failure handling.` },
      { h: 'Where AI is used in data science', md: `- **Medicine** – reading scans, predicting patient deterioration, drug discovery.
- **Business** – churn prediction, demand forecasting, fraud detection, recommendation.
- **Science** – protein structure prediction, climate modelling.
- **Everyday software** – search, translation, assistants like Alan.

A useful habit: for any AI product, ask *what is the input, what is the output, how is success measured, and what happens when it is wrong?* That last question separates hobby projects from production systems.`,
        check: { q: 'A system that plans delivery routes with the A* search algorithm and no training data is…', options: ['AI but not ML', 'ML but not AI', 'Deep learning', 'Not AI'], answer: 0, why: 'It performs an intelligent task (planning) without learning from data, so it is AI but not ML.' } },
    ],
    keyPoints: ['AI is defined by the task, not the method.', 'DL ⊂ ML ⊂ AI.', 'All deployed AI today is narrow.', 'Always ask: input, output, metric, failure mode.'],
    quiz: [
      { q: 'Which is an example of machine learning?', options: ['A thermostat with a fixed rule', 'A spam filter trained on labelled emails', 'A calculator', 'A sorting algorithm'], answer: 1, why: 'It learns its decision rule from labelled data.' },
      { q: 'Deep learning is best described as…', options: ['Any AI', 'ML with many-layered neural networks', 'Symbolic logic', 'Database search'], answer: 1, why: 'DL is the subset of ML that uses deep neural networks.' },
      { q: 'Why is today\'s AI called "narrow"?', options: ['It uses little data', 'It works well only within specific tasks', 'It is slow', 'It cannot use GPUs'], answer: 1, why: 'Performance does not transfer reliably outside the trained task.' },
      { q: 'Which question most separates a hobby project from a production AI system?', options: ['Which framework?', 'What happens when it is wrong?', 'How many layers?', 'Which GPU?'], answer: 1, why: 'Production systems must plan for errors, monitoring and fallbacks.' },
    ],
    practice: { type: 'written', prompt: 'Pick one AI system you use (e.g. a recommendation feed). Describe its input, output, how its success is probably measured, and what happens when it is wrong. Is it ML, DL, or rule-based? Explain why.' },
  },

  'ai-1-2': {
    visual: 'search',
    sections: [
      { h: 'Problems as state spaces', md: `Symbolic AI solves problems by searching. You describe:

- **states** (e.g. positions on a map),
- **actions** that move between states (roads),
- a **start** and a **goal**, and often a **cost** per action.

Then an algorithm explores the states until it reaches the goal. Puzzles, route planning, game playing and scheduling all fit this mould.` },
      { h: 'Blind search: BFS and DFS', md: `**Breadth-first search (BFS)** expands states level by level, using a queue. It always finds the path with the fewest steps, but can use a lot of memory.

**Depth-first search (DFS)** follows one branch as far as possible, using a stack. It uses little memory but can wander down very long paths and does not guarantee the shortest answer.

Neither knows *where* the goal is — they are "blind".`,
        check: { q: 'Which search guarantees the fewest-steps path when all steps cost the same?', options: ['DFS', 'BFS', 'Random walk', 'Hill climbing'], answer: 1, why: 'BFS explores all paths of length k before any of length k+1.' } },
      { h: 'Informed search: A*', md: `**A\\*** adds knowledge: a **heuristic** h(n) that estimates the remaining cost from state n to the goal (e.g. straight-line distance). It always expands the state with the lowest

f(n) = g(n) + h(n)

where g(n) is the cost so far. If h never *overestimates* the true remaining cost (it is **admissible**), A\\* is guaranteed to find the cheapest path — and usually explores far fewer states than BFS. Watch the visual: A\\* heads toward the goal; BFS spreads in all directions.` },
      { h: 'Rules and logic', md: `The other half of symbolic AI is **knowledge + inference**: facts ("Ali is a patient", "fever > 39 °C") and rules ("IF fever AND cough THEN test for flu"). A rule engine fires rules until no new facts appear (forward chaining) or works backward from a goal (backward chaining).

Rules are transparent and easy to audit — which is why banks, insurers and hospitals still use them alongside ML. Their weakness: someone must write and maintain every rule, and they break on cases nobody anticipated. That trade-off is the reason **composite AI** (next lesson) combines both.`,
        check: { q: 'A heuristic for A* is admissible when it…', options: ['Is always zero', 'Never overestimates the true remaining cost', 'Always overestimates', 'Is learned from data'], answer: 1, why: 'Admissibility (never overestimating) is what guarantees A* returns an optimal path.' } },
    ],
    keyPoints: ['Search = states, actions, start, goal, cost.', 'BFS: shortest in steps, memory-hungry. DFS: low memory, not optimal.', 'A* uses f = g + h; admissible h ⇒ optimal.', 'Rules are auditable but brittle.'],
    quiz: [
      { q: 'DFS uses which data structure?', options: ['Queue', 'Stack', 'Heap', 'Hash map'], answer: 1, why: 'DFS goes deep first: last-in, first-out.' },
      { q: 'In A*, g(n) is…', options: ['Estimated remaining cost', 'Cost from the start to n', 'Number of neighbours', 'The goal'], answer: 1, why: 'g is the actual cost so far; h is the estimate to go.' },
      { q: 'Straight-line distance for road routing is admissible because…', options: ['Roads are straight', 'No road route can be shorter than the straight line', 'It is fast to compute', 'It is learned'], answer: 1, why: 'It is a lower bound on the true road distance.' },
      { q: 'A key weakness of rule-based systems is…', options: ['They cannot be audited', 'They break on cases nobody wrote rules for', 'They need GPUs', 'They are random'], answer: 1, why: 'Brittleness: coverage is limited to the rules written.' },
    ],
    practice: { type: 'code', prompt: 'Write `bfs(graph, start, goal)` that returns the shortest path (list of nodes) in an unweighted graph given as a dict of adjacency lists. Return None if no path exists.',
      starter: 'from collections import deque\n\ndef bfs(graph, start, goal):\n    # your code here\n    pass\n',
      tests: "g = {'A':['B','C'],'B':['D'],'C':['D','E'],'D':['F'],'E':['F'],'F':[]}\nassert bfs(g,'A','F') in (['A','B','D','F'],['A','C','D','F'],['A','C','E','F'])\nassert bfs(g,'A','A') == ['A']\nassert bfs({'A':[],'B':[]},'A','B') is None\nprint('All tests passed!')" },
  },

  'ai-1-3': {
    visual: 'composite',
    sections: [
      { h: 'What composite AI means', md: `**Composite AI** is the practice of combining several AI techniques in one system so each covers the others' weaknesses. Instead of asking "which single model?", you ask "which *combination* of components solves this end to end?"

Typical ingredients:
- **Machine learning / deep learning** – perception and prediction from data.
- **Rules and logic** – hard constraints, regulations, business policy.
- **Knowledge graphs** – structured facts and relationships.
- **Optimisation and search** – choosing the best action under constraints.
- **Generative AI / LLMs** – language understanding and generation.` },
      { h: 'A worked example: hospital discharge planning', md: `1. A **deep learning** model reads the patient's notes and labs and predicts 30-day readmission risk.
2. A **knowledge graph** of drugs and conditions flags interactions with the planned prescriptions.
3. **Rules** enforce clinical policy: "a patient on anticoagulants needs a follow-up within 7 days".
4. An **optimiser** schedules follow-up appointments given clinic capacity.
5. An **LLM** writes a plain-language discharge summary for the patient, grounded in the facts above.

No single technique could do all five well. Notice also that the rules and the graph make the decision **explainable** — you can point to the exact policy that fired.`,
        check: { q: 'In the example, why use rules for "follow-up within 7 days" instead of an ML model?', options: ['Rules are faster to train', 'It is a fixed policy that must always hold and be auditable', 'ML cannot read dates', 'Rules are more accurate at prediction'], answer: 1, why: 'Hard, known policies belong in rules: guaranteed, transparent, easy to audit.' } },
      { h: 'Why it matters now', md: `Pure ML systems are powerful but can be opaque, data-hungry and hard to constrain. Pure symbolic systems are transparent but brittle. Combining them gives:

- **Reliability** – rules catch impossible outputs from a model.
- **Explainability** – decisions trace back to facts and policies.
- **Data efficiency** – knowledge you already have does not need to be learned.

This is closely related to **neuro-symbolic AI** (see the Neurosymbolic AI paper in your library, level 3). Modern LLM apps are usually composite too: an LLM plus retrieval (RAG), tools, validators and business rules.` },
      { h: 'Designing a composite system', md: `A simple design checklist:
1. Split the problem into sub-tasks (perceive, know, decide, explain).
2. For each, choose the technique that fits: *learned* if patterns are fuzzy and data is plentiful; *rules* if the logic is known and must be guaranteed; *optimisation* if you are choosing among many options under constraints.
3. Define the interfaces between components (what data flows where).
4. Decide who wins on conflict (usually: rules and safety checks override model output).
5. Evaluate end to end, not just each part.`,
        check: { q: 'When a model output conflicts with a safety rule, the usual design is…', options: ['The model wins', 'The rule wins', 'Pick randomly', 'Average them'], answer: 1, why: 'Hard constraints and safety checks override probabilistic outputs.' } },
    ],
    keyPoints: ['Composite AI = combining ML, rules, knowledge graphs, optimisation and LLMs.', 'Each component covers others\' weaknesses.', 'Rules/graphs add explainability and guarantees.', 'Evaluate the whole system end to end.'],
    quiz: [
      { q: 'Which is NOT typically a composite-AI ingredient?', options: ['Knowledge graph', 'Optimiser', 'Rule engine', 'A spreadsheet font'], answer: 3, why: 'The others are AI techniques combined in composite systems.' },
      { q: 'A knowledge graph mainly provides…', options: ['Pixel features', 'Structured facts and relationships', 'Random noise', 'GPU speed'], answer: 1, why: 'Graphs store entities and relations that can be queried and reasoned over.' },
      { q: 'A RAG chatbot with a policy filter is composite because…', options: ['It uses Python', 'It combines retrieval, an LLM and rules', 'It is large', 'It is on the cloud'], answer: 1, why: 'Multiple distinct AI techniques work together.' },
      { q: 'Best technique for "schedule 200 appointments given room capacity"?', options: ['Image classifier', 'Optimisation', 'Sentiment model', 'Word2vec'], answer: 1, why: 'Choosing the best assignment under constraints is an optimisation problem.' },
    ],
    practice: { type: 'written', prompt: 'Design a composite AI system for detecting fraudulent card transactions at a bank. List at least four components (which technique each uses and why), how data flows between them, and which component overrides which on conflict.' },
  },

  'ai-2-3': {
    visual: 'rag',
    sections: [
      { h: 'The problem RAG solves', md: `A language model only knows what was in its training data, frozen at a cut-off date. Ask it about your company's policies or yesterday's paper and it will either refuse or — worse — **hallucinate** a confident, wrong answer.

**Retrieval-Augmented Generation (RAG)** fixes this by *looking things up first*: retrieve relevant passages from your own documents, put them in the prompt, and ask the model to answer **using those passages**. The idea was formalised by Lewis et al. (2020) — it's in your library.` },
      { h: 'The pipeline, step by step', md: `**Indexing (once, offline)**
1. **Load** documents (PDFs, pages, tickets).
2. **Chunk** them into passages of a few hundred tokens, often with overlap so sentences aren't cut in half.
3. **Embed** each chunk: an embedding model turns text into a vector whose direction captures meaning.
4. **Store** vectors in a vector database (pgvector, FAISS, Pinecone…).

**Answering (every question)**
5. Embed the user's question.
6. **Retrieve** the top-k chunks with the most similar vectors (cosine similarity).
7. **Augment**: build a prompt with the question + retrieved chunks + instructions ("answer only from the context; say if it's not there").
8. **Generate** the answer, ideally citing which chunks it used.`,
        check: { q: 'Why chunk documents instead of embedding whole books?', options: ['Embedding models are case-sensitive', 'Smaller passages give precise matches and fit in the prompt', 'Vectors cannot store numbers', 'It is required by law'], answer: 1, why: 'Retrieval works best on focused passages, and only a limited amount of text fits in the context window.' } },
      { h: 'Similarity search in one formula', md: `Cosine similarity between vectors a and b:

cos(a, b) = (a · b) / (‖a‖ ‖b‖)

It is 1 when the vectors point the same way, 0 when unrelated. Retrieval returns the chunks with the highest cosine to the question vector. Real systems often combine this with **keyword search (BM25)** — *hybrid search* — because exact terms like product codes or drug names are caught better by keywords.` },
      { h: 'What goes wrong (and fixes)', md: `- **Bad chunking** splits an answer across chunks → use overlap, or chunk by headings.
- **Retrieval misses** → hybrid search, query rewriting, a **re-ranker** model on the top 20.
- **Model ignores context / hallucinates** → stricter instructions, require citations, lower temperature, check that each claim is supported.
- **Stale index** → re-index on document change.

Evaluate the two halves separately: **retrieval quality** (did the right chunk appear in top-k? — precision@k, recall@k) and **answer faithfulness** (is every claim supported by the retrieved text?). Alan itself is a small RAG system: it grounds answers in the page or lesson you are reading.`,
        check: { q: 'The right chunk is in the top-k but the answer is still wrong. Which half failed?', options: ['Retrieval', 'Generation', 'Chunking', 'Embedding'], answer: 1, why: 'Retrieval succeeded; the model failed to use the context faithfully.' } },
    ],
    keyPoints: ['RAG = retrieve relevant passages, then generate grounded answers.', 'Pipeline: load → chunk → embed → store → retrieve → augment → generate.', 'Cosine similarity ranks chunks; hybrid search adds keywords.', 'Evaluate retrieval and faithfulness separately.'],
    quiz: [
      { q: 'What does the "R" in RAG do?', options: ['Re-trains the model', 'Retrieves relevant documents', 'Removes stop-words', 'Rates answers'], answer: 1, why: 'Retrieval fetches passages the model will ground on.' },
      { q: 'Cosine similarity of two identical-direction vectors is…', options: ['0', '1', '-1', 'Infinity'], answer: 1, why: 'Same direction means angle 0, cos 0 = 1.' },
      { q: 'A re-ranker is used to…', options: ['Compress vectors', 'Reorder retrieved candidates more accurately', 'Train the LLM', 'Split documents'], answer: 1, why: 'A cross-encoder re-scores top candidates for precision.' },
      { q: 'Main advantage of RAG over fine-tuning for company documents?', options: ['Cheaper to update when documents change', 'Always more accurate', 'No need for an LLM', 'Works offline only'], answer: 0, why: 'Update the index instead of re-training the model; answers can cite sources.' },
      { q: 'Faithfulness measures…', options: ['Speed', 'Whether claims are supported by retrieved context', 'Vector size', 'Number of chunks'], answer: 1, why: 'It checks the generation half against the evidence.' },
    ],
    practice: { type: 'code', prompt: 'Implement `cosine(a, b)` and `top_k(query, docs, k)` where docs is a dict {name: vector}. top_k returns the k names with highest cosine similarity to query, best first. Use only plain Python (math).',
      starter: 'import math\n\ndef cosine(a, b):\n    pass\n\ndef top_k(query, docs, k):\n    pass\n',
      tests: "assert abs(cosine([1,0],[1,0]) - 1) < 1e-9\nassert abs(cosine([1,0],[0,1])) < 1e-9\ndocs = {'relu':[0.9,0.1,0], 'spark':[0,0.2,0.9], 'trees':[0.1,0.9,0.1]}\nassert top_k([1,0.1,0], docs, 1) == ['relu']\nassert top_k([0,0.1,1], docs, 2)[0] == 'spark'\nprint('All tests passed!')" },
  },

  'ml-1-1': {
    visual: 'split',
    sections: [
      { h: 'Learning from examples', md: `Traditional programming: you write the rules, the computer applies them. **Machine learning** flips it: you give the computer *examples* (data) and it **learns the rules**.

Tom Mitchell's classic definition: a program learns from experience **E** with respect to task **T** and performance measure **P** if its performance on T, measured by P, improves with E. Name T, P and E in one sentence before you write any code — most failed projects failed at P (the wrong metric).` },
      { h: 'Three kinds of learning', md: `- **Supervised** – examples come with the right answer (a *label*). Predict house price (*regression*) or spam/not-spam (*classification*).
- **Unsupervised** – no labels. Find structure: customer segments (*clustering*), compress features (*dimensionality reduction*), spot anomalies.
- **Reinforcement** – an agent acts, receives rewards, and learns a policy (games, robotics, recommendation).

Most business and medical data science is supervised learning.`,
        check: { q: 'Grouping customers into segments without any labels is…', options: ['Supervised regression', 'Unsupervised clustering', 'Reinforcement learning', 'Classification'], answer: 1, why: 'No labels + finding groups = clustering, an unsupervised task.' } },
      { h: 'Features, labels and the dataset', md: `A dataset is a table: each **row** is an example, each **column** a **feature** (age, income, blood pressure), and in supervised learning one column is the **label** (churned? diagnosis?).

The model is a function f(features) → prediction. Learning means choosing f so predictions match labels on the data — and, crucially, on **new data it has never seen**. That second part is called **generalisation**, and it is the whole point.` },
      { h: 'The workflow and the train/test split', md: `1. Define T, P, E.  2. Collect and clean data.  3. **Split**: training set (e.g. 80%) and test set (20%).  4. Train on the training set.  5. Evaluate on the test set.  6. Iterate.  7. Deploy and monitor.

Why split? A model can memorise training data and look perfect while being useless on new cases (**overfitting**). The test set simulates the future. Never tune your model on the test set — use a separate **validation** set or cross-validation for that, and touch the test set once at the end.`,
        check: { q: 'Why must the test set stay untouched until the end?', options: ['It is smaller', 'Using it for tuning leaks information and makes the final score optimistic', 'It has no labels', 'Libraries forbid it'], answer: 1, why: 'Any decision based on the test set makes it part of training, so it no longer estimates real-world performance.' } },
    ],
    keyPoints: ['ML learns rules from examples.', 'State Task, Performance, Experience first.', 'Supervised / unsupervised / reinforcement.', 'Split data; the goal is generalisation, not memorisation.'],
    quiz: [
      { q: 'Predicting tomorrow\'s sales in dollars is…', options: ['Classification', 'Regression', 'Clustering', 'Reinforcement'], answer: 1, why: 'The target is a continuous number.' },
      { q: 'A "label" is…', options: ['A feature', 'The known correct answer for an example', 'A column name', 'A model'], answer: 1, why: 'Labels are the targets supervised models learn to predict.' },
      { q: 'Overfitting means…', options: ['Model too simple', 'Model memorises training data and fails on new data', 'Too little data storage', 'Training too fast'], answer: 1, why: 'Great training score, poor generalisation.' },
      { q: 'In Mitchell\'s definition, P stands for…', options: ['Parameters', 'Performance measure', 'Prediction', 'Python'], answer: 1, why: 'Task, Performance measure, Experience.' },
    ],
    practice: { type: 'code', prompt: 'Write `train_test_split(rows, test_ratio, seed)` that shuffles a copy of rows with random.Random(seed) and returns (train, test), where test has round(len(rows)*test_ratio) rows. Do not modify the input list.',
      starter: 'import random\n\ndef train_test_split(rows, test_ratio=0.2, seed=42):\n    pass\n',
      tests: "data = list(range(100))\ntr, te = train_test_split(data, 0.2, 1)\nassert len(te) == 20 and len(tr) == 80\nassert sorted(tr + te) == data\nassert data == list(range(100))\nassert train_test_split(data,0.2,1) == (tr, te)\nprint('All tests passed!')" },
  },

  'ml-1-2': {
    visual: 'gd',
    sections: [
      { h: 'Fitting a line', md: `Linear regression predicts a number with a straight line: ŷ = w·x + b, where **w** is the slope (weight) and **b** the intercept (bias). With many features: ŷ = w₁x₁ + w₂x₂ + … + b.

Example: predict a flat's rent from its size. If w = 12 and b = 100, a 50 m² flat is predicted at 12·50 + 100 = 700.` },
      { h: 'Measuring error: the loss', md: `To choose w and b we need a number that says how wrong we are. **Mean squared error (MSE)**:

MSE = (1/n) Σ (yᵢ − ŷᵢ)²

Squaring makes all errors positive and punishes big errors more. Learning = finding the w and b that make MSE as small as possible.

Quick check with numbers: true values [3, 5], predictions [2, 7] → errors [1, −2] → squared [1, 4] → MSE = 2.5.`,
        check: { q: 'True [1, 2], predicted [1, 4]. MSE = ?', options: ['1', '2', '4', '0.5'], answer: 1, why: 'Errors [0, −2], squared [0, 4], mean 2.' } },
      { h: 'Gradient descent', md: `Imagine the loss as a valley and you are standing somewhere on its slope, blindfolded. Feel which way is downhill (the **gradient**) and take a step. Repeat.

w ← w − η · ∂L/∂w

**η** (eta) is the **learning rate**, the step size. In the visual, drag the learning-rate slider:
- too small → painfully slow progress,
- just right → smooth convergence,
- too large → you overshoot and the loss explodes.

For MSE the gradients are ∂L/∂w = −(2/n) Σ xᵢ(yᵢ − ŷᵢ) and ∂L/∂b = −(2/n) Σ (yᵢ − ŷᵢ).` },
      { h: 'Variants you will meet', md: `- **Batch GD** uses all data per step (accurate, slow on big data).
- **Stochastic GD (SGD)** uses one example per step (noisy, fast).
- **Mini-batch GD** uses e.g. 32–256 examples — the default in practice, especially for deep learning.

Linear regression also has a closed-form solution (the normal equation), but gradient descent is the method that scales to millions of features and to neural networks — which is why we learn it here.`,
        check: { q: 'The loss grows bigger every step. Most likely cause?', options: ['Learning rate too small', 'Learning rate too large', 'Too much data', 'Wrong label names'], answer: 1, why: 'Too-large steps overshoot the minimum and diverge.' } },
    ],
    keyPoints: ['ŷ = w·x + b.', 'MSE measures average squared error.', 'Gradient descent: step against the gradient, size η.', 'Learning rate too big diverges, too small crawls.'],
    quiz: [
      { q: 'In ŷ = 3x + 2, the prediction for x = 4 is…', options: ['12', '14', '9', '20'], answer: 1, why: '3·4 + 2 = 14.' },
      { q: 'Why square the errors in MSE?', options: ['To make them smaller', 'To keep them positive and penalise big errors more', 'To speed up code', 'Tradition only'], answer: 1, why: 'Squaring removes sign and emphasises large errors.' },
      { q: 'Mini-batch gradient descent uses…', options: ['One example', 'All examples', 'A small group of examples per step', 'No examples'], answer: 2, why: 'A compromise between batch and stochastic GD.' },
      { q: 'The learning rate controls…', options: ['Number of features', 'Step size', 'Dataset size', 'Loss function'], answer: 1, why: 'η scales each update.' },
    ],
    practice: { type: 'code', prompt: 'Implement `mse(y, yhat)` and `gd_step(w, b, xs, ys, lr)` which performs ONE batch gradient-descent step for ŷ = w·x + b with MSE loss and returns the new (w, b).',
      starter: 'def mse(y, yhat):\n    pass\n\ndef gd_step(w, b, xs, ys, lr):\n    pass\n',
      tests: "assert abs(mse([3,5],[2,7]) - 2.5) < 1e-9\nw,b = 0.0,0.0\nxs,ys = [1,2,3,4],[3,5,7,9]\nfor _ in range(2000):\n    w,b = gd_step(w,b,xs,ys,0.05)\nassert abs(w-2) < 0.01 and abs(b-1) < 0.02, (w,b)\nprint('All tests passed!')" },
  },

  'ml-1-3': {
    visual: 'tree',
    sections: [
      { h: 'Twenty questions with data', md: `A **decision tree** predicts by asking a sequence of yes/no questions about the features: "Is age > 45?" → "Is blood pressure > 140?" → "High risk". Each internal node is a question (a **split**), each leaf is a prediction.

Trees are popular in medicine and business because you can *read* them: the path to a leaf is a human-readable explanation of the decision.` },
      { h: 'Choosing a split: Gini impurity', md: `At each node, the tree tries every feature and threshold and picks the split that makes the child groups **purest**.

**Gini impurity** of a group = 1 − Σ pₖ², where pₖ is the share of class k.
- All one class → Gini = 0 (pure).
- 50/50 of two classes → 1 − (0.25 + 0.25) = 0.5 (most mixed).

The split's score is the size-weighted average Gini of the children; the tree picks the split with the lowest. **Entropy** (−Σ pₖ log₂ pₖ) is an alternative that usually picks similar splits.`,
        check: { q: 'A node has 8 positives and 2 negatives. Gini = ?', options: ['0.32', '0.5', '0.2', '0.16'], answer: 0, why: '1 − (0.8² + 0.2²) = 1 − 0.68 = 0.32.' } },
      { h: 'Depth and overfitting', md: `Keep splitting and every leaf becomes pure — the tree has memorised the training data, including its noise. In the visual, raise the **max depth** slider and watch the decision regions become jagged islands around single points: that is **overfitting**.

Controls: **max_depth**, **min_samples_leaf**, **min_samples_split**, or **pruning** after growing. Choose them with cross-validation.` },
      { h: 'Strengths and weaknesses', md: `**Strengths**: interpretable, no feature scaling needed, handle numeric and categorical data, capture non-linear interactions.

**Weaknesses**: high **variance** — small changes in data can produce a very different tree; axis-aligned splits approximate diagonal boundaries with staircases; a single tree is rarely the most accurate model.

The fix for variance is to average many trees — **random forests**, next lesson — or to build them sequentially — **gradient boosting** (level 3).`,
        check: { q: 'A tree scores 100% on training and 70% on test. Best first fix?', options: ['Increase max depth', 'Limit depth / raise min_samples_leaf', 'Remove the test set', 'Scale features'], answer: 1, why: 'The gap shows overfitting; constrain the tree.' } },
    ],
    keyPoints: ['Trees split data with yes/no questions.', 'Gini = 1 − Σp²; pick the split with the lowest weighted Gini.', 'Deep trees overfit; limit depth/leaf size.', 'Interpretable but high-variance.'],
    quiz: [
      { q: 'Gini impurity of a pure node is…', options: ['1', '0.5', '0', 'Undefined'], answer: 2, why: 'Only one class: 1 − 1² = 0.' },
      { q: 'Which does NOT reduce tree overfitting?', options: ['max_depth', 'min_samples_leaf', 'Pruning', 'Growing until all leaves are pure'], answer: 3, why: 'Fully grown trees memorise the data.' },
      { q: 'Do decision trees need feature scaling?', options: ['Yes, always', 'No — splits depend only on ordering', 'Only for categories', 'Only with entropy'], answer: 1, why: 'A threshold split is unaffected by monotonic rescaling.' },
      { q: 'Main weakness of a single tree is…', options: ['Low variance', 'High variance (unstable)', 'Cannot do classification', 'Needs GPUs'], answer: 1, why: 'Small data changes can reshape the tree.' },
    ],
    practice: { type: 'code', prompt: 'Implement `gini(labels)` and `split_score(left, right)` (size-weighted average Gini of two label lists). Then `best_threshold(xs, ys)` returning the threshold t (from the values in xs) that minimises split_score for the split x <= t vs x > t.',
      starter: 'def gini(labels):\n    pass\n\ndef split_score(left, right):\n    pass\n\ndef best_threshold(xs, ys):\n    pass\n',
      tests: "assert gini([1,1,1]) == 0\nassert abs(gini([1,0]) - 0.5) < 1e-9\nassert abs(gini([1]*8+[0]*2) - 0.32) < 1e-9\nassert abs(split_score([0,0],[1,1])) < 1e-9\nassert best_threshold([1,2,3,10,11,12],[0,0,0,1,1,1]) == 3\nprint('All tests passed!')" },
  },

  'ml-1-4': {
    visual: 'forest',
    sections: [
      { h: 'The wisdom of crowds', md: `One decision tree is unstable. But if you train **many different trees** and let them **vote**, their individual mistakes tend to cancel out. That is a **random forest** (Breiman, 2001): an *ensemble* of decision trees.

For classification, the forest predicts the majority vote; for regression, the average.` },
      { h: 'Ingredient 1: bagging', md: `**Bootstrap aggregating (bagging)**: each tree is trained on a **bootstrap sample** — n rows drawn *with replacement* from the n training rows. Some rows appear twice, about 37% don't appear at all (they are "out-of-bag").

Each tree therefore sees a slightly different dataset and grows differently. The out-of-bag rows give a free validation estimate: the **OOB score**.`,
        check: { q: 'Roughly what fraction of rows is left out of a bootstrap sample?', options: ['0%', '~37%', '50%', '~63%'], answer: 1, why: '(1 − 1/n)ⁿ → 1/e ≈ 0.37 rows are never drawn.' } },
      { h: 'Ingredient 2: random features', md: `If one feature is very strong, every bagged tree would still split on it first and the trees would be too similar. So at **each split**, a random forest only considers a **random subset of features** (commonly √p for classification). This **decorrelates** the trees, and averaging decorrelated errors reduces variance far more than averaging correlated ones.

In the visual, add trees and watch the jagged single-tree boundary smooth out into a stable one.` },
      { h: 'Using random forests well', md: `Key hyperparameters: **n_estimators** (more trees = more stable, diminishing returns, e.g. 200–500), **max_features**, **max_depth / min_samples_leaf**.

**Feature importance**: forests report how much each feature reduces impurity on average — useful, but biased toward high-cardinality features; prefer **permutation importance** or **SHAP** (level 4) for decisions.

Forests are a superb baseline for tabular data in business and healthcare: robust, little tuning, handle non-linearity. Gradient boosting often edges them out after tuning.`,
        check: { q: 'Why consider only a random subset of features at each split?', options: ['To save memory only', 'To decorrelate the trees so averaging reduces variance more', 'Because trees can\'t handle many features', 'To increase bias deliberately to 100%'], answer: 1, why: 'Decorrelated errors cancel better when averaged.' } },
    ],
    keyPoints: ['Random forest = many trees voting.', 'Bagging: bootstrap samples; OOB rows give free validation.', 'Random feature subsets decorrelate trees.', 'Strong, low-tuning baseline for tabular data.'],
    quiz: [
      { q: 'A random forest for regression predicts…', options: ['The majority class', 'The average of tree predictions', 'The first tree\'s output', 'The median feature'], answer: 1, why: 'Regression forests average.' },
      { q: 'Bootstrap sampling draws rows…', options: ['Without replacement', 'With replacement', 'Only positives', 'Sorted by label'], answer: 1, why: 'With replacement, same size as the data.' },
      { q: 'Adding more trees to a forest mainly…', options: ['Causes heavy overfitting', 'Stabilises predictions with diminishing returns', 'Removes the need for data', 'Increases variance'], answer: 1, why: 'More trees reduce variance; they don\'t make the forest overfit more.' },
      { q: 'Impurity-based feature importance is biased toward…', options: ['Binary features', 'High-cardinality features', 'Labels', 'Missing values'], answer: 1, why: 'Features with many split points get more chances to reduce impurity.' },
    ],
    practice: { type: 'code', prompt: 'Implement `bootstrap(rows, rng)` returning len(rows) rows drawn with replacement using rng.choice, and `majority_vote(preds)` returning the most common prediction (ties → the smallest value).',
      starter: 'import random\nfrom collections import Counter\n\ndef bootstrap(rows, rng):\n    pass\n\ndef majority_vote(preds):\n    pass\n',
      tests: "rng = random.Random(0)\nrows = list(range(1000))\nb = bootstrap(rows, rng)\nassert len(b) == 1000 and set(b) <= set(rows)\nleft_out = 1 - len(set(b))/1000\nassert 0.32 < left_out < 0.42, left_out\nassert majority_vote([1,0,1,1,0]) == 1\nassert majority_vote([2,1,2,1]) == 1\nprint('All tests passed!')" },
  },

  'ml-1-5': {
    visual: 'threshold',
    sections: [
      { h: 'Accuracy is not enough', md: `Accuracy = correct predictions / all predictions. Sounds fine — until the classes are **imbalanced**. If 1% of patients have a disease, a model that always says "healthy" is 99% accurate and completely useless.

So we look at *which kinds* of mistakes a model makes, using the **confusion matrix**.` },
      { h: 'The confusion matrix', md: `For a positive class (e.g. "has disease"):
- **TP** true positive: sick, predicted sick
- **FP** false positive: healthy, predicted sick (false alarm)
- **FN** false negative: sick, predicted healthy (missed case)
- **TN** true negative: healthy, predicted healthy

From it:
- **Precision** = TP / (TP + FP) – of the alarms, how many were real?
- **Recall (sensitivity)** = TP / (TP + FN) – of the real cases, how many did we catch?
- **F1** = 2·P·R / (P + R) – the harmonic mean, high only if both are high.`,
        check: { q: 'TP=40, FP=10, FN=20. Precision and recall?', options: ['0.8 and 0.67', '0.67 and 0.8', '0.8 and 0.8', '0.5 and 0.67'], answer: 0, why: 'Precision 40/50 = 0.8; recall 40/60 ≈ 0.67.' } },
      { h: 'The threshold trade-off', md: `Most classifiers output a probability. You turn it into a yes/no with a **threshold** (default 0.5). Move the threshold in the visual:
- lower threshold → more positives → **recall up, precision down**;
- higher threshold → fewer, surer positives → **precision up, recall down**.

The right threshold depends on the **cost of each error**. Cancer screening: a missed case (FN) is far worse than a false alarm → favour recall. Spam filtering: losing a real email (FP) is worse → favour precision.` },
      { h: 'ROC and AUC', md: `The **ROC curve** plots recall (true-positive rate) against false-positive rate for every threshold. **AUC** (area under it) summarises ranking quality: 1.0 perfect, 0.5 random guessing. It is threshold-independent, so good for comparing models — but for heavily imbalanced data, the **precision-recall curve** is more informative.

For regression, use **MAE** (average absolute error, in the target's units), **RMSE** (punishes big errors) and **R²** (share of variance explained).`,
        check: { q: 'For cancer screening you should usually prioritise…', options: ['Precision', 'Recall', 'Accuracy', 'Training speed'], answer: 1, why: 'Missing a real case (FN) is the costliest error.' } },
    ],
    keyPoints: ['Accuracy misleads on imbalanced data.', 'Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 balances them.', 'Threshold trades precision vs recall — choose by error costs.', 'AUC for ranking quality; PR curve for rare positives.'],
    quiz: [
      { q: 'Recall answers…', options: ['Of predicted positives, how many are right?', 'Of actual positives, how many did we find?', 'How fast is the model?', 'How many features matter?'], answer: 1, why: 'Recall = TP / (TP + FN).' },
      { q: 'AUC of 0.5 means…', options: ['Perfect', 'No better than random ranking', 'Always wrong', 'Half the data'], answer: 1, why: 'Random scoring gives the diagonal ROC.' },
      { q: 'Raising the threshold usually…', options: ['Raises recall', 'Raises precision, lowers recall', 'Has no effect', 'Lowers both'], answer: 1, why: 'Fewer but more confident positives.' },
      { q: 'Which metric is in the target\'s units?', options: ['R²', 'MAE', 'AUC', 'F1'], answer: 1, why: 'MAE is the mean absolute error, same units as y.' },
    ],
    practice: { type: 'code', prompt: 'Implement `metrics(y_true, y_pred)` returning a dict with keys precision, recall, f1 for the positive class 1. Return 0.0 for any metric whose denominator is 0.',
      starter: 'def metrics(y_true, y_pred):\n    pass\n',
      tests: "m = metrics([1,1,1,0,0,0],[1,1,0,1,0,0])\nassert abs(m['precision']-2/3)<1e-9 and abs(m['recall']-2/3)<1e-9 and abs(m['f1']-2/3)<1e-9\nm = metrics([0,0],[0,0])\nassert m == {'precision':0.0,'recall':0.0,'f1':0.0}\nprint('All tests passed!')" },
  },
};
