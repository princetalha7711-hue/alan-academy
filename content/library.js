// Reading paths: open-access books and papers (arXiv), ordered beginner → master.
// The app downloads each PDF once into its own storage and students read it in-app.
// level: 1 Foundations … 5 Master. after: the module to finish first.
const P = (arxiv, title, authors, year, course, level, after, why, kind = 'paper', gentle = false) => ({ arxiv, title, authors, year, course, level, after, why, kind, gentle });
// G(): a gentle first paper: short, readable, written to introduce the field to newcomers.
const G = (arxiv, title, authors, year, course, after, why) => P(arxiv, title, authors, year, course, 1, after, why, 'paper', true);

export const LIBRARY = [
  // ---- Start here: gentle first papers (all verified on arXiv) ----
  G('2007.03606', 'Data Science: A Comprehensive Overview', 'Cao', 2017, 'ds', 'ds-1-1', 'A wide-angle tour of what data science is, where it came from and what the profession involves. Read the first sections for the big picture.'),
  G('1206.4656', 'Machine Learning that Matters', 'Wagstaff', 2012, 'ml', 'ml-1-1', 'A short, very readable essay on choosing problems and metrics that matter in the real world. Great for building motivation.'),
  G('1404.1100', 'A Tutorial on Principal Component Analysis', 'Shlens', 2014, 'ds', 'ds-2-3', 'The classic friendly explanation of PCA: starts with a toy physics example and builds the maths step by step.'),
  G('1801.05894', 'Deep Learning: An Introduction for Applied Mathematicians', 'Higham, Higham', 2018, 'dl', 'dl-1-1', 'Answers three questions plainly: what a neural network is, how it is trained, and what stochastic gradient descent does.'),
  G('1511.08458', 'An Introduction to Convolutional Neural Networks', "O'Shea, Nash", 2015, 'dl', 'dl-1-4', 'A short, gentle first read on CNNs before the heavier papers.'),
  G('1603.07285', 'A guide to convolution arithmetic for deep learning', 'Dumoulin, Visin', 2016, 'dl', 'dl-2-3', 'Pictures that make padding, stride and output sizes obvious. Keep it open while you do the CNN lesson.'),
  G('1810.05401', 'A Gentle Introduction to Deep Learning in Medical Image Processing', 'Maier, Syben, Lasser, Riess', 2018, 'dl', 'dl-2-3', 'From the perceptron to medical imaging applications, written for newcomers to the field.'),
  G('1810.03993', 'Model Cards for Model Reporting', 'Mitchell et al.', 2019, 'mle', 'mle-1-1', 'Short and practical: how responsible teams document a model before shipping it.'),
  G('1803.09010', 'Datasheets for Datasets', 'Gebru et al.', 2018, 'ds', 'ds-1-1', 'The questions every dataset should answer before you trust it. Easy to read, widely used in industry.'),
  G('1606.03490', 'The Mythos of Model Interpretability', 'Lipton', 2016, 'ml', 'ml-1-3', 'What people really mean when they say a model is interpretable. A thoughtful, non-mathematical read.'),
  G('1811.12560', 'An Introduction to Deep Reinforcement Learning', 'François-Lavet et al.', 2018, 'ai', 'ai-2-4', 'A book-length but approachable introduction to RL; the first chapters need only basic ML.'),

  // ---- Books (full open textbooks hosted on arXiv) ----
  P('2106.11342', 'Dive into Deep Learning', 'Zhang, Lipton, Li, Smola', 2021, 'dl', 1, 'dl-1-1', 'The main free deep-learning textbook, with runnable code for every chapter. Read chapters alongside the DL course.', 'book'),
  P('2102.05242', 'Patterns, Predictions, and Actions: A Story about Machine Learning', 'Hardt, Recht', 2021, 'ml', 3, 'ml-1-5', 'A graduate-level ML textbook: optimisation, generalisation, datasets, causality and decision making.', 'book'),
  P('2501.09223', 'Foundations of Large Language Models', 'Xiao, Zhu', 2025, 'ai', 3, 'ai-2-3', 'A book on pre-training, prompting, alignment and inference of LLMs.', 'book'),
  P('1811.12808', 'Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning', 'Raschka', 2018, 'ml', 2, 'ml-1-5', 'A long, practical guide to holdout, cross-validation, bootstrap and statistical tests for comparing models.', 'book'),

  // ---- Machine learning ----
  P('1609.04747', 'An overview of gradient descent optimization algorithms', 'Ruder', 2016, 'ml', 2, 'ml-1-2', 'The clearest tour of SGD, momentum, Adagrad, RMSprop and Adam.'),
  P('1603.02754', 'XGBoost: A Scalable Tree Boosting System', 'Chen, Guestrin', 2016, 'ml', 3, 'ml-1-4', 'How gradient-boosted trees became the default winner on tabular data.'),
  P('1602.04938', '"Why Should I Trust You?": Explaining the Predictions of Any Classifier (LIME)', 'Ribeiro, Singh, Guestrin', 2016, 'ml', 4, 'ml-1-4', 'Local, model-agnostic explanations.'),
  P('1705.07874', 'A Unified Approach to Interpreting Model Predictions (SHAP)', 'Lundberg, Lee', 2017, 'ml', 4, 'ml-1-4', 'Shapley values for feature attribution — the standard explainability tool.'),
  P('1711.05225', 'CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays', 'Rajpurkar et al.', 2017, 'dl', 4, 'dl-1-3', 'Deep learning in medicine: a landmark result and a lesson in how to validate clinical models.'),

  // ---- Deep learning ----
  P('1803.08375', 'Deep Learning using Rectified Linear Units (ReLU)', 'Agarap', 2018, 'dl', 1, 'dl-1-2', 'A short, readable paper on ReLU; the 2026 revision compares ReLU, tanh and sigmoid and traces ReLU\'s history.'),
  P('1207.0580', 'Improving neural networks by preventing co-adaptation of feature detectors (Dropout)', 'Hinton et al.', 2012, 'dl', 2, 'dl-1-3', 'The original dropout idea.'),
  P('1412.6980', 'Adam: A Method for Stochastic Optimization', 'Kingma, Ba', 2014, 'dl', 2, 'dl-1-3', 'The optimiser behind most deep-learning training.'),
  P('1502.03167', 'Batch Normalization', 'Ioffe, Szegedy', 2015, 'dl', 2, 'dl-1-3', 'Normalising activations to train deeper networks faster.'),
  P('1512.03385', 'Deep Residual Learning for Image Recognition (ResNet)', 'He, Zhang, Ren, Sun', 2015, 'dl', 3, 'dl-1-3', 'Skip connections — the idea that made very deep networks trainable.'),
  P('1406.2661', 'Generative Adversarial Networks', 'Goodfellow et al.', 2014, 'dl', 3, 'dl-1-3', 'Two networks in a game: the start of modern generative modelling.'),
  P('1706.03762', 'Attention Is All You Need', 'Vaswani et al.', 2017, 'dl', 3, 'dl-1-3', 'The Transformer — the architecture behind every modern LLM.'),
  P('1312.6114', 'Auto-Encoding Variational Bayes (VAE)', 'Kingma, Welling', 2013, 'dl', 4, 'dl-1-3', 'Probabilistic latent-variable models trained with backprop.'),
  P('1810.04805', 'BERT: Pre-training of Deep Bidirectional Transformers', 'Devlin et al.', 2018, 'dl', 4, 'dl-1-3', 'Pre-train, then fine-tune: the encoder side of the Transformer.'),
  P('2005.14165', 'Language Models are Few-Shot Learners (GPT-3)', 'Brown et al.', 2020, 'dl', 4, 'dl-1-3', 'Scale + prompting = in-context learning.'),
  P('2106.09685', 'LoRA: Low-Rank Adaptation of Large Language Models', 'Hu et al.', 2021, 'dl', 5, 'dl-1-3', 'Fine-tuning huge models cheaply.'),
  P('2001.08361', 'Scaling Laws for Neural Language Models', 'Kaplan et al.', 2020, 'dl', 5, 'dl-1-3', 'How loss falls predictably with data, parameters and compute.'),

  // ---- AI ----
  P('1301.3781', 'Efficient Estimation of Word Representations in Vector Space (word2vec)', 'Mikolov et al.', 2013, 'ai', 2, 'ai-1-1', 'Words as vectors — the root of embeddings used in RAG.'),
  P('1409.0473', 'Neural Machine Translation by Jointly Learning to Align and Translate', 'Bahdanau, Cho, Bengio', 2014, 'ai', 3, 'ai-2-3', 'The paper that introduced attention.'),
  P('2012.05876', 'Neurosymbolic AI: The 3rd Wave', "d'Avila Garcez, Lamb", 2020, 'ai', 3, 'ai-1-3', 'Why combining neural learning with symbolic reasoning matters — the research side of composite AI.'),
  P('2005.11401', 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks', 'Lewis et al.', 2020, 'ai', 3, 'ai-2-3', 'The original RAG paper.'),
  P('2312.10997', 'Retrieval-Augmented Generation for Large Language Models: A Survey', 'Gao et al.', 2023, 'ai', 4, 'ai-2-3', 'Naive, advanced and modular RAG; evaluation methods.'),
  P('2201.11903', 'Chain-of-Thought Prompting Elicits Reasoning in Large Language Models', 'Wei et al.', 2022, 'ai', 4, 'ai-2-3', 'Asking models to show their steps improves reasoning.'),
  P('2210.03629', 'ReAct: Synergizing Reasoning and Acting in Language Models', 'Yao et al.', 2022, 'ai', 4, 'ai-2-3', 'The pattern behind tool-using AI agents.'),
  P('2203.02155', 'Training language models to follow instructions with human feedback (InstructGPT)', 'Ouyang et al.', 2022, 'ai', 5, 'ai-2-3', 'RLHF — how chat models are aligned.'),

  // ---- ML engineering ----
  P('2011.09926', 'Challenges in Deploying Machine Learning: a Survey of Case Studies', 'Paleyes, Urma, Lawrence', 2020, 'mle', 2, 'mle-1-1', 'Real deployment problems at every stage of the workflow.'),
  P('2205.02302', 'Machine Learning Operations (MLOps): Overview, Definition, and Architecture', 'Kreuzberger, Kühl, Hirschl', 2022, 'mle', 2, 'mle-1-1', 'Principles, components, roles and a reference architecture for MLOps.'),

  // ---- Spark ----
  P('1505.06807', 'MLlib: Machine Learning in Apache Spark', 'Meng et al.', 2015, 'spark', 3, 'sp-1-3', 'How Spark\'s distributed ML library is designed.'),

  // ---- Follow-up papers: each answers a question a researcher noticed in an earlier paper (see content/research.js) ----
  P('1607.06450', 'Layer Normalization', 'Ba, Kiros, Hinton', 2016, 'dl', 2, 'dl-1-3', 'Normalise across the features of each example instead of across the batch: the norm used in every Transformer.'),
  P('1603.05027', 'Identity Mappings in Deep Residual Networks', 'He, Zhang, Ren, Sun', 2016, 'dl', 3, 'dl-1-3', 'The ResNet authors ask what should sit on the shortcut path, and train 1,000-layer networks.'),
  P('1805.11604', 'How Does Batch Normalization Help Optimization?', 'Santurkar, Tsipras, Ilyas, Madry', 2018, 'dl', 3, 'dl-1-3', 'Tests the original explanation of BatchNorm and finds a different one: a smoother loss landscape.'),
  P('1904.09237', 'On the Convergence of Adam and Beyond (AMSGrad)', 'Reddi, Kale, Kumar', 2018, 'dl', 3, 'dl-1-3', 'A simple problem where Adam fails to converge, and a fix.'),
  P('1711.05101', 'Decoupled Weight Decay Regularization (AdamW)', 'Loshchilov, Hutter', 2017, 'dl', 3, 'dl-1-3', 'Shows that L2 regularisation and weight decay are not the same under Adam; AdamW is now the default.'),
  P('1511.06434', 'Unsupervised Representation Learning with Deep Convolutional GANs (DCGAN)', 'Radford, Metz, Chintala', 2015, 'dl', 3, 'dl-1-3', 'The architecture rules that made GAN training stable enough to use.'),
  P('1701.07875', 'Wasserstein GAN', 'Arjovsky, Chintala, Bottou', 2017, 'dl', 4, 'dl-1-3', 'A better distance between distributions, and a training signal that does not vanish.'),
  P('1506.02142', 'Dropout as a Bayesian Approximation', 'Gal, Ghahramani', 2015, 'dl', 4, 'dl-1-3', 'Keep dropout on at test time and you get an estimate of how unsure the network is.'),
  P('1711.00937', 'Neural Discrete Representation Learning (VQ-VAE)', 'van den Oord, Vinyals, Kavukcuoglu', 2017, 'dl', 4, 'dl-1-3', 'A VAE with a discrete codebook: sharper samples and the basis of many image and audio tokenizers.'),
  P('1907.11692', 'RoBERTa: A Robustly Optimized BERT Pretraining Approach', 'Liu et al.', 2019, 'dl', 4, 'dl-1-3', 'Asks whether BERT was undertrained, and beats it with the same architecture.'),
  P('1901.07031', 'CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels', 'Irvin et al.', 2019, 'dl', 4, 'dl-1-3', 'Medical labels are often uncertain; this dataset and paper study how to train with that uncertainty.'),
  P('2203.15556', 'Training Compute-Optimal Large Language Models (Chinchilla)', 'Hoffmann et al.', 2022, 'dl', 5, 'dl-1-3', 'For a fixed compute budget, grow data and model together: most LLMs were too big for their data.'),
  P('2305.14314', 'QLoRA: Efficient Finetuning of Quantized LLMs', 'Dettmers, Pagnoni, Holtzman, Zettlemoyer', 2023, 'dl', 5, 'dl-1-3', 'LoRA on top of a 4-bit frozen model: fine-tune very large models on one GPU.'),
  P('1310.4546', 'Distributed Representations of Words and Phrases and their Compositionality', 'Mikolov et al.', 2013, 'ai', 2, 'ai-1-1', 'The word2vec follow-up: negative sampling, faster training and phrases like "New York".'),
  P('1607.06520', 'Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings', 'Bolukbasi et al.', 2016, 'ai', 3, 'ai-2-3', 'Word vectors learn human stereotypes from text; this paper measures it and tries to remove it.'),
  P('1508.04025', 'Effective Approaches to Attention-based Neural Machine Translation', 'Luong, Pham, Manning', 2015, 'ai', 3, 'ai-2-3', 'Simpler global and local attention, compared side by side.'),
  P('1312.5602', 'Playing Atari with Deep Reinforcement Learning (DQN)', 'Mnih et al.', 2013, 'ai', 3, 'ai-1-3', 'One network learns to play Atari games from pixels: the start of deep RL.'),
  P('2307.03172', 'Lost in the Middle: How Language Models Use Long Contexts', 'Liu et al.', 2023, 'ai', 4, 'ai-2-3', 'Models use information at the start and end of a long prompt far better than the middle; matters for RAG.'),
  P('2203.11171', 'Self-Consistency Improves Chain of Thought Reasoning in Language Models', 'Wang et al.', 2022, 'ai', 4, 'ai-2-3', 'Sample several reasoning chains and take a vote.'),
  P('2205.11916', 'Large Language Models are Zero-Shot Reasoners', 'Kojima et al.', 2022, 'ai', 4, 'ai-2-3', '"Let\'s think step by step", with no worked examples at all.'),
  P('2302.04761', 'Toolformer: Language Models Can Teach Themselves to Use Tools', 'Schick et al.', 2023, 'ai', 4, 'ai-2-3', 'A model learns when to call a calculator, search or calendar API.'),
  P('2303.11366', 'Reflexion: Language Agents with Verbal Reinforcement Learning', 'Shinn et al.', 2023, 'ai', 4, 'ai-2-3', 'An agent writes notes on its own failures and uses them on the next try.'),
  P('2305.18290', 'Direct Preference Optimization (DPO)', 'Rafailov et al.', 2023, 'ai', 5, 'ai-2-3', 'Learn from human preferences without a separate reward model or RL loop.'),
  P('1706.09516', 'CatBoost: unbiased boosting with categorical features', 'Prokhorenkova et al.', 2017, 'ml', 3, 'ml-1-4', 'How to use categorical features in boosting without leaking the target.'),
  P('1702.08608', 'Towards A Rigorous Science of Interpretable Machine Learning', 'Doshi-Velez, Kim', 2017, 'ml', 3, 'ml-1-4', 'How should we test whether an explanation is actually good?'),
  P('1911.02508', 'Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods', 'Slack et al.', 2019, 'ml', 4, 'ml-1-4', 'A biased model can be built so that LIME and SHAP explanations look innocent.'),
  P('1802.03426', 'UMAP: Uniform Manifold Approximation and Projection', 'McInnes, Healy, Melville', 2018, 'ds', 3, 'ds-2-3', 'Seeing curved, non-linear structure in high-dimensional data, where PCA only finds straight lines.'),
];

// Essential books. Free editions open on the authors' official sites; for paid books, upload your own copy
// (Library → Upload) to read it here with Alan. Copyrighted PDFs are never stored for everyone.
// access: 'free' = official free online edition, 'paid' = buy from the publisher or borrow from a library.
const B = (title, by, year, course, level, access, why, url = '') => ({ title, by, year, course, level, access, why, url });
export const BOOKS = [
  B('Hands-On Machine Learning with Scikit-Learn and PyTorch', 'Aurélien Géron', 2025, 'ml', 1, 'paid', 'The most popular practical introduction to ML and deep learning: an end-to-end project in chapter 2, then trees, ensembles, dimensionality reduction, neural nets, transformers and LLM fine-tuning. The companion notebooks are free.', 'https://ageron.github.io'),
  B('Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd edition)', 'Aurélien Géron', 2022, 'ml', 1, 'paid', 'The previous edition, built on TensorFlow and Keras. Still excellent if your team uses TensorFlow.', 'https://ageron.github.io'),
  B('An Introduction to Statistical Learning with Applications in Python (ISLP)', 'James, Witten, Hastie, Tibshirani, Taylor', 2023, 'ml', 1, 'free', 'The gentlest rigorous introduction to statistical learning, with Python labs. Free PDF from the authors.', 'https://www.statlearning.com'),
  B('Python for Data Analysis (3rd edition)', 'Wes McKinney', 2022, 'ds', 1, 'free', 'Written by the creator of pandas: NumPy, pandas, cleaning, groupby and time series. The open-access edition is on the author\'s site.', 'https://wesmckinney.com/book/'),
  B('Python Data Science Handbook', 'Jake VanderPlas', 2016, 'ds', 1, 'free', 'IPython, NumPy, pandas, Matplotlib and scikit-learn in one friendly book. Full text free online.', 'https://jakevdp.github.io/PythonDataScienceHandbook/'),
  B('Think Stats (3rd edition)', 'Allen B. Downey', 2025, 'ds', 1, 'free', 'Statistics for programmers: explore real data with Python instead of formulas. Free online version.', 'https://allendowney.github.io/ThinkStats/'),
  B('Understanding Deep Learning', 'Simon J. D. Prince', 2023, 'dl', 2, 'free', 'A modern, beautifully illustrated deep learning textbook up to transformers and diffusion. Free PDF from the author.', 'https://udlbook.github.io/udlbook/'),
  B('Mathematics for Machine Learning', 'Deisenroth, Faisal, Ong', 2020, 'ml', 2, 'free', 'The linear algebra, calculus and probability behind ML, explained for practitioners. Free PDF from the authors.', 'https://mml-book.github.io'),
  B('Neural Networks and Deep Learning', 'Michael Nielsen', 2015, 'dl', 1, 'free', 'A free online book that builds a neural network from scratch, with very clear intuition.', 'http://neuralnetworksanddeeplearning.com'),
  B('Deep Learning', 'Goodfellow, Bengio, Courville', 2016, 'dl', 3, 'free', 'The classic reference. Free to read on the authors\' site; the PDF may not be redistributed.', 'https://www.deeplearningbook.org/'),
  B('Practical Statistics for Data Scientists (2nd edition)', 'Bruce, Bruce, Gedeck', 2020, 'ds', 1, 'paid', 'The 50 statistical ideas data scientists use daily, with Python and R. Ideal after Think Stats.'),
  B('Storytelling with Data', 'Cole Nussbaumer Knaflic', 2015, 'ds', 1, 'paid', 'How to choose and clean up charts so a business audience acts on them. A favourite of analyst teams.'),
  B('Designing Machine Learning Systems', 'Chip Huyen', 2022, 'mle', 2, 'paid', 'How ML systems are built and run in production: data, features, deployment, monitoring. Read alongside ML Engineering level 2.'),
  B('AI Engineering', 'Chip Huyen', 2024, 'ai', 2, 'paid', 'Building applications on foundation models: evaluation, RAG, agents, fine-tuning and inference optimisation.'),
  B('Build a Large Language Model (From Scratch)', 'Sebastian Raschka', 2024, 'dl', 3, 'paid', 'Code a GPT-style model step by step in PyTorch, then pre-train and fine-tune it.'),
  B('Speech and Language Processing (3rd edition draft)', 'Jurafsky, Martin', null, 'ai', 2, 'free', 'The standard NLP textbook, kept free online by the authors as drafts are updated.', 'https://web.stanford.edu/~jurafsky/slp3/'),
];

// Copyrighted references worth reading online (not stored in the app).
export const READ_ONLINE = [
  { title: 'Deep Learning (Goodfellow, Bengio, Courville)', url: 'https://www.deeplearningbook.org/', note: 'Free to read on the authors\' site; the PDF may not be redistributed.' },
  { title: 'Spark documentation', url: 'https://spark.apache.org/docs/latest/', note: 'The official reference for every Spark API.' },
];
