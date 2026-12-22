// Reading paths: open-access books and papers (arXiv), ordered beginner → master.
// The app downloads each PDF once into its own storage and students read it in-app.
// level: 1 Foundations … 5 Master. after: the module to finish first.
const P = (arxiv, title, authors, year, course, level, after, why, kind = 'paper') => ({ arxiv, title, authors, year, course, level, after, why, kind });

export const LIBRARY = [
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
];

// Copyrighted books worth reading online (not stored in the app).
export const READ_ONLINE = [
  { title: 'Deep Learning (Goodfellow, Bengio, Courville)', url: 'https://www.deeplearningbook.org/', note: 'Free to read on the authors\' site; the PDF may not be redistributed.' },
  { title: 'Spark documentation', url: 'https://spark.apache.org/docs/latest/', note: 'The official reference for every Spark API.' },
];
