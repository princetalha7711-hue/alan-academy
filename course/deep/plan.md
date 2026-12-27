# Deep Learning: course plan

10 modules, 54 topics, 188 subtopics. `plan.json` holds the same list for the checker and the app.

## Who it is for

A complete beginner who has met basic Python (variables, lists, loops, functions). No maths beyond school arithmetic is assumed: every other idea is taught before it is used.

## Boundaries with other courses

- **Neural Networks course:** goes deeper into the mathematics and history of network types. This course teaches enough theory to build, test and explain working systems.
- **Machine Learning course:** owns trees, regression, clustering and general model testing. This course repeats only what a deep learning student cannot do without.
- **ML Engineering course:** owns pipelines, cloud systems and team practice. Module 9 here covers only what is special to deep networks.

## Progress

Marks: [x] finished and checked by the checker, [ ] not written yet.

### Section 1: Foundations

**Module 1: How a network turns numbers into an answer**

- [x] Topic 1: What deep learning is (no code) — AI, machine learning and deep learning; Why it is called deep; How a network learns, step by step; What deep learning is good and bad at
- [x] Topic 2: The numbers a network reads — Scalars, vectors, matrices and tensors; Turning the real world into numbers; Shapes and axes; Reshaping; The dot product and matrix multiplication; Broadcasting
- [ ] Topic 3: The artificial neuron — Weights and bias; The weighted sum; What a neuron can and cannot separate; Many neurons at once
- [ ] Topic 4: Activation functions — Why a straight line is not enough; Sigmoid and tanh; ReLU and its variants; Softmax; Choosing an activation
- [ ] Topic 5: Layers and the forward pass — Input, hidden and output layers; Counting parameters; The forward pass in code; What depth and width change. *Small project: a hand-set network that sorts recycling items by weight and size*
- [ ] Three module projects, module test (60 questions), reviewer check

**Module 2: How a network learns**

- [ ] Topic 1: Measuring the error: loss functions — What a loss is; Mean squared error; Cross-entropy; Choosing a loss
- [ ] Topic 2: Slopes and gradients — Slope of a curve; Partial derivatives; The gradient; The chain rule
- [ ] Topic 3: Gradient descent — Walking downhill; The learning rate; Batch, mini-batch and stochastic; When it goes wrong
- [ ] Topic 4: Backpropagation — Sending the error backwards; A worked example by hand; Backpropagation in code; Checking gradients
- [ ] Topic 5: A network from scratch — The training loop; Reading a loss curve; Training on real data; Saving and using the model. *Small project: a from-scratch classifier on a small real dataset*
- [ ] Three module projects, module test (60 questions), reviewer check

### Section 2: Intermediate

**Module 3: Building networks with PyTorch**

- [ ] Topic 1: PyTorch tensors and autograd — Tensors and devices; Automatic gradients; When gradients build up
- [ ] Topic 2: Datasets and data loaders — Dataset and DataLoader; Batching and shuffling; Training, validation and test sets; Normalising inputs
- [ ] Topic 3: Models and the training loop — nn.Module; The five steps of training; Training and evaluation mode; Saving and loading. *Small project: a reusable training script*
- [ ] Topic 4: Optimisers — Momentum; RMSProp and Adam; AdamW; Choosing an optimiser
- [ ] Topic 5: Learning rate schedules — Why the rate should change; Step and cosine schedules; Warm-up; Finding a good starting rate
- [ ] Topic 6: Measuring results properly — Accuracy and its limits; Precision, recall and F1; ROC and AUC; Errors that matter more than others
- [ ] Three module projects, module test (60 questions), reviewer check

**Module 4: Making networks work on new data**

- [ ] Topic 1: Overfitting and underfitting — Memorising instead of learning; Reading the two curves; Data leakage
- [ ] Topic 2: Regularisation — Weight decay; Dropout; Early stopping; Label smoothing
- [ ] Topic 3: Starting weights — Vanishing and exploding signals; Xavier initialisation; He initialisation
- [ ] Topic 4: Normalisation layers — Batch normalisation; Layer normalisation; Choosing between them
- [ ] Topic 5: Data augmentation — Making more from what you have; Safe and unsafe changes; Mixup
- [ ] Topic 6: Tuning a network — What to tune first; Random and guided search; Keeping records; Fair comparisons. *Small project: a tuning report with a fair baseline*
- [ ] Three module projects, module test (60 questions), reviewer check

### Section 3: Practitioner

**Module 5: Networks that see**

- [ ] Topic 1: Convolution — Sliding a filter; Padding and stride; Channels; Receptive field
- [ ] Topic 2: Pooling and classic designs — Pooling; From LeNet to VGG; Counting cost
- [ ] Topic 3: Residual networks — Why deeper got worse; Skip connections; Modern convolutional networks
- [ ] Topic 4: Transfer learning — Reusing a trained network; Freezing and fine-tuning; When transfer fails. *Small project: a classifier for a local problem with few images*
- [ ] Topic 5: Finding objects — Boxes and overlap; One-stage and two-stage detectors; Mean average precision
- [ ] Topic 6: Segmentation — Labelling every pixel; U-Net; Dice and IoU
- [ ] Three module projects, module test (60 questions), reviewer check

**Module 6: Networks for sequences**

- [ ] Topic 1: Text as numbers — Tokens; Embeddings; Similar words, similar vectors
- [ ] Topic 2: Recurrent networks — Memory from step to step; Training through time; Why long memory fails
- [ ] Topic 3: LSTM and GRU — Gates; LSTM cell; GRU cell
- [ ] Topic 4: Time series forecasting — Windows and horizons; Honest testing over time; Strong simple baselines. *Small project: a forecast that must beat a naive baseline*
- [ ] Topic 5: Encoder, decoder and attention — Encoder and decoder; The bottleneck; Attention; Decoding choices
- [ ] Three module projects, module test (60 questions), reviewer check

### Section 4: Advanced

**Module 7: Transformers and language models**

- [ ] Topic 1: Self-attention — Queries, keys and values; Scaled dot-product attention; Masks
- [ ] Topic 2: The transformer block — Multi-head attention; Position information; Feed-forward layers and residuals; Encoder and decoder types
- [ ] Topic 3: Pretraining language models — Masked and next-token training; Tokenisers; Data quality
- [ ] Topic 4: Adapting large models — Full fine-tuning; LoRA; Instruction and preference tuning
- [ ] Topic 5: Using language models in products — Prompts and context; Retrieval; Evaluation and false statements
- [ ] Topic 6: Transformers beyond text — Vision transformers; Speech; Comparing with convolution
- [ ] Three module projects, module test (60 questions), reviewer check

**Module 8: Networks that create**

- [ ] Topic 1: Autoencoders — Compress and rebuild; Denoising; Finding unusual cases
- [ ] Topic 2: Variational autoencoders — A space you can sample; The ELBO; The reparameterisation trick
- [ ] Topic 3: Generative adversarial networks — Two networks in a contest; Training trouble; Conditional generation
- [ ] Topic 4: Diffusion models — Adding and removing noise; The training goal; Guidance; Faster sampling
- [ ] Topic 5: Judging generated results — FID and its limits; Human judgement; Consent, copyright and misuse
- [ ] Three module projects, module test (60 questions), reviewer check

### Section 5: Mastery

**Module 9: Deep learning in the real world**

- [ ] Topic 1: Training faster and larger — Mixed precision; Gradient accumulation and checkpointing; Many devices
- [ ] Topic 2: Smaller and quicker models — Quantisation; Pruning; Distillation
- [ ] Topic 3: Serving and watching a model — Export and serving; Speed and cost; Drift and alarms
- [ ] Topic 4: Knowing when a model is unsure — Calibration; Ensembles and Monte Carlo dropout; Conformal prediction
- [ ] Topic 5: Explaining, fairness and safety — Saliency and attribution; Measuring fairness; Attacks and defences; Rules and documentation
- [ ] Three module projects, module test (60 questions), reviewer check

**Module 10: Working at research level**

- [ ] Topic 1: Self-supervised and contrastive learning — Learning without labels; Contrastive losses; Joining images and text
- [ ] Topic 2: Graph neural networks — Data as a graph; Message passing; Over-smoothing
- [ ] Topic 3: Scaling and efficient architectures — Scaling laws; Mixture of experts; State space models
- [ ] Topic 4: Why deep networks generalise — The classical view; Double descent; Open questions
- [ ] Topic 5: Reading, repeating and writing research (no code) — Finding the claim; Repeating a result; Ablations and honest tables; Writing a paper
- [ ] Three module projects, module test (60 questions), reviewer check

### Still to write for the whole course

- [ ] Five section tests (60 questions each) and paper lists
- [ ] Placement test (80 questions)
- [ ] Council reading of Module 1, then of the whole course

## Plan changes

None so far.
