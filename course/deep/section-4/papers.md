# Section 4: two papers that you read as if you had to rebuild them

Modules 7 and 8 are over. You can write attention from scratch, build a transformer block, pretrain a small language model, adapt one, put a search in front of it, and train four kinds of generator. The two papers here are the originals of two ideas that you used all month: **LoRA** for Module 7 and **DDPM** for Module 8. Both are free to read, and both are still the paper that people cite today.

In Section 1 you learned the three passes of reading. In Section 2 you read as a critic. In Section 3 you listed what you would need to repeat the work. Now add one more habit.

:::key What is new in this section
Keep the list from Section 3, but make it short: the **smallest** set of numbers that would let you repeat the main experiment. Then add the new part: **find the edge of the claim**. Write down one condition under which you expect it to fail, and check whether the paper names that condition itself. A claim with a stated edge is a strong claim; a claim with no edge is usually an advertisement.
:::

Both papers are preprints on arXiv that were later presented at conferences. Their arXiv pages give the authors and the version history, and no licence beyond arXiv's own distribution licence, so read them online or download them from arXiv and do not republish them [S789] [S790].

---

## Paper 1: a change that is thinner than the model

**Title:** LoRA: Low-Rank Adaptation of Large Language Models

**Authors:** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen

**Year:** 2021. Version 1 was submitted on 17 June 2021, and version 2, the one you should read, on 16 October 2021. Its note says that it adds better baselines, experiments on GLUE and more on the waiting time of adapters [S789].

**Free and legal link:** https://arxiv.org/abs/2106.09685 [S789]

**Why we chose it.** You built LoRA by hand in Module 7, Topic 4, with the formula, the zero start for **B** and the scale α/r. The paper explains where the idea came from, how much it saves, and, in its last part, what the learned change actually looks like. It is also a good model of a careful claim: the authors say what LoRA does **not** solve, and they measure the one thing that a reader would doubt, namely whether a thin change can be enough.

**Words to know first**

| Word | Meaning here |
|---|---|
| Downstream task | The job you adapt the model to, after pretraining |
| Adapter | A small extra layer inserted into a frozen model; the older rival of LoRA |
| Prefix tuning | Another rival: a few learned vectors are put in front of the input |
| Rank of a matrix | The number of independent directions it contains |
| Intrinsic rank, intrinsic dimension | The claim that the useful change needs only a few directions |
| Trainable parameters | The numbers that receive a gradient, not the numbers in the model |
| Inference latency | The extra waiting time a method adds when the model answers |
| GLUE, WikiSQL, MNLI, SAMSum | Public collections of language tasks used for the comparisons |
| Wq, Wk, Wv, Wo | The four matrices of an attention layer, as in Module 7, Topic 1 |
| Subspace similarity | How much two sets of directions overlap; used to compare ranks |
| Amplification factor | How much the learned change strengthens directions that were weak in the frozen weights |

**Reading guide**

*First pass.* Read the abstract, the introduction and the conclusion, then look at Figure 1, the picture of the frozen matrix with the two thin ones beside it. Write down the three claims of the abstract as three sentences: fewer trained numbers, less memory, no extra waiting time. Note which of them is a measurement and which is a property of the design.

*Second pass.* Read these parts, in this order:

1. **The problem statement and the argument against the older methods.** Adapters add layers, so they add waiting time; prefix tuning takes away part of the context window. Both points matter for a product, and both are the reason LoRA exists. Decide for yourself whether the waiting time argument depends on how the model is served.
2. **The method.** Follow **h = W₀x + BAx** and the scaling. Find the two sentences about the start values and about α, and compare them with Module 7, Topic 4. The paper says that α is set to the first rank tried and then left alone. Ask what that means for anyone who later changes the rank.
3. **The experiments on the smaller models.** Look at how the baselines are listed: full fine-tuning, several adapters, prefix methods, and the number of trained parameters beside each score. This table is the shape that your own project reports should have.
4. **The GPT-3 part.** This is where the saving becomes dramatic: a stored change of about **35 MB** in place of **350 GB**, and training memory of about **350 GB** in place of **1.2 TB** [S751]. Note what is *not* reduced: the frozen weights still have to be in memory, which is where QLoRA came in two years later.
5. **The study of the learned change.** Three questions are asked and answered by experiment: which of the attention matrices should get an adapter under a fixed budget, what rank is enough, and how the directions of the change relate to the frozen weights. The answer to the second question is the surprising one: very small ranks already reach almost the same score [S751], and the paper gives the subspace-similarity measurement to explain why. Work out what the "amplification factor" is measuring before you accept the sentence that explains it.

*You may skip* the related-work section on first reading, the appendices on other baselines, and the details of the hyperparameters, unless you are rebuilding an experiment.

**Questions to think about**

1. The paper argues that the *change* has a low rank, not the weights. Which of its experiments supports that, and which only shows that a low-rank change is *enough* for these tasks?
2. A later study, which you met in Module 7, Topic 4, found that LoRA at usual ranks learns clearly less than full tuning on code and mathematics, while forgetting less. Is that a contradiction of this paper, or a measurement of something the paper did not test?
3. "No extra waiting time" holds after the change is merged. Name a way of serving models for which this advantage disappears.
4. The authors tune α once and keep it. Design the experiment that would show whether this is harmless.
5. If you had to repeat the rank study with your own small model, which five numbers from the paper would you need, and which of them does the paper not give?

---

## Paper 2: destroy a picture, then learn the way back

**Title:** Denoising Diffusion Probabilistic Models

**Authors:** Jonathan Ho, Ajay Jain and Pieter Abbeel

**Year:** 2020. Submitted on 19 June 2020 and revised on 16 December 2020 [S790]. The work was presented at NeurIPS 2020 [S851].

**Free and legal link:** https://arxiv.org/abs/2006.11239 [S790]

**Why we chose it.** Module 8, Topic 4 is built on this paper: the forward process, the jump formula, the bound, the step that drops the weight, and the sampler. Reading the original after the lesson is the right order. You already know where the derivation is going, so you can spend your attention on *how* a long derivation is organised, which is the skill this paper teaches best. It also contains the rare sentence of a paper admitting a trade: the simplified loss gives better pictures and a worse likelihood.

:::warning Two letters that will trip you up
This paper writes αₜ = 1 − βₜ and ᾱₜ for the product. The later DDIM paper writes α for what is ᾱ here, as Module 8, Topic 4 warned. Write the convention on the first page before you start, and check it again whenever you copy a formula.
:::

**Words to know first**

| Word | Meaning here |
|---|---|
| Forward (diffusion) process | The fixed chain that adds noise, written q |
| Reverse process | The learned chain that removes it, written p_θ |
| Variational bound | The same lower bound as in Module 8, Topic 2, now with T hidden variables |
| Isotropic Gaussian | A normal distribution with the same variance in every direction and no correlation |
| Parameterization | Which quantity the network predicts: the noise, the mean, or the clean example |
| ε-prediction | Guessing the noise, which is what the lesson's loss does |
| Simplified objective | The bound with its per-step weight dropped, the loss you trained with |
| Langevin dynamics, score matching | An older family of methods that this one turns out to resemble |
| NLL, bits/dim | Ways of reporting a likelihood for pictures |
| Inception score, FID | Two scores for picture quality; Module 8, Topic 5 explains what they hide |
| Progressive coding, lossy compression | The view of sampling as decoding a picture bit by bit |
| LSUN, CelebA-HQ, CIFAR-10 | Public picture collections used for the experiments |

**Reading guide**

*First pass.* Read the abstract, the introduction and the conclusion, and look at the two algorithm boxes, one for training and one for sampling. They are only a few lines each. Write them out by hand and compare them with the code you ran in Module 8, Topic 4. Everything else in the paper exists to justify those two boxes.

*Second pass.* Read in this order:

1. **The background.** The forward process, the jump formula with ᾱₜ, and the split of the bound into one term for each step. Check the jump formula yourself for two steps, as the lesson did. Find the term that does not depend on the weights at all, and say why it can be ignored.
2. **The choice of the reverse variance.** The authors fix it instead of learning it, and they say which two choices they compared. Note how little the choice mattered to them, and remember that a later paper won back likelihood by learning it.
3. **The step from the bound to the squared error.** This is the heart of the paper. Follow how the mean of the exact backward step is rewritten with the noise, how the terms with **x**ₜ cancel, and what weight is left in front. Then find the sentence where the weight is dropped, and the table that compares the full bound with the simplified loss. Write down in one line what was gained and what was lost.
4. **The results.** Note the two headline numbers on CIFAR-10, an Inception score of **9.46** and an FID of **3.17** [S790], and then look for the likelihood numbers in the same section. Ask yourself which of these you would quote in a report, and what Module 8, Topic 5 says about comparing any of them with numbers from another paper.
5. **The ablation of the parameterization.** Predicting the noise with the simplified loss is better than predicting the mean, and the paper shows it rather than asserting it. This is the table to copy the style of when you compare two versions of your own model.
6. **Progressive coding and interpolation.** Shorter and lighter, and they explain what the noise levels mean: the early steps carry the large shapes and the late ones the fine detail. Keep this picture; it is what makes guidance and short samplers understandable.

*You may skip* the proofs in the appendix, the architecture details and the discrete decoder for the last step on first reading.

**Questions to think about**

1. The simplified loss gives better samples and a worse likelihood. What does that tell you about using a likelihood to compare generative models?
2. The paper needs 1,000 network calls for one picture. Which of its claims would still hold if you sampled with 50 steps, and which would you have to measure again?
3. Module 8, Topic 4 showed that the exact minimum of this loss on a finite training set only copies that set. Where in this paper would you expect to see a warning about memorisation, and is it there?
4. The forward process is fixed, so the "encoder" has nothing to learn. Name one thing a learned encoder could buy you, and one thing it would cost.
5. If you had to reproduce the CIFAR-10 number on a laptop, which part of the setup would you have to change first, and which result would that invalidate?

---

## Your reading note

Write half a page for each paper, as in Sections 1 and 2, with these lines:

1. The claim, in one sentence of your own.
2. The figure, table or algorithm box that carries it.
3. One limit that the authors state, and one that you found yourself.
4. Another explanation for the main result, and the experiment that would rule it out.
5. As in Section 3, but shorter: the smallest list of numbers that would let you repeat the main experiment, and which of them the paper does not give.
6. **New:** one condition under which you expect the claim to fail, and how you would test it.

## Sources

- [S789] Hu and others, "LoRA: Low-Rank Adaptation of Large Language Models", arXiv page with authors and version history
- [S790] Ho, Jain and Abbeel, "Denoising Diffusion Probabilistic Models", arXiv page with authors and headline results
- [S751] Hu and others, 2021, as read for Module 7, Topic 4
- [S851] Ho, Jain and Abbeel, 2020, as read for Module 8, Topic 4

Links and notes are in `sources.md` and in `q/sources-s4.md`.
