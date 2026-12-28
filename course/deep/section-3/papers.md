# Section 3: two papers that removed a barrier

You have finished Modules 5 and 6. Both papers here begin with a graph that shows something going wrong, and end with a small change in design that repairs it. You have built both ideas yourself: the residual block in Module 5, Topic 3, and attention in Module 6, Topic 5. Now read how their inventors argued for them.

In Section 1 you learned the parts of a paper, and in Section 2 you read as a critic. The new step is to read as a **builder**: somebody who wants to repeat the result.

:::key What is new in this section
For each paper, write down everything that you would need to repeat its main experiment: data, model, settings, number of runs, and the measure. Mark what the paper does not say. Then repeat the idea on a small scale.
:::

---

## Paper 1: when more layers made things worse

**Title:** Deep Residual Learning for Image Recognition

**Authors:** Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun

**Year:** 2015, on arXiv

**Free and legal link:** https://arxiv.org/abs/1512.03385 [S520]

**Why we chose it.** It is one of the clearest papers in the field. It states a problem in one graph, offers one idea, and then tests it with pairs of networks that differ in nothing else. You know nearly all the words. It also shows how honest authors write about a cause that they do not know.

**Words to know first**

| Word | Meaning here |
|---|---|
| Plain network | A stack of layers without shortcuts |
| Degradation | More layers give a higher **training** error |
| Identity mapping | A step that passes its input on unchanged |
| Projection shortcut | A 1 × 1 convolution on the shortcut, used where the shape changes |
| Top-1 and top-5 error | The share of pictures whose true class is not the best guess, or not among the best five |
| 10-crop testing | The mean answer for ten cut-outs of one picture. It gives lower errors than a single view |
| Iteration | One update of the weights with one mini-batch |
| CIFAR-10 | Small colour pictures of 32 × 32 pixels in ten classes |
| Highway network | An older design whose shortcuts have gates, as in an LSTM |
| Response | The output of a layer before its activation |

**Reading guide**

*First pass.* Read the abstract and the introduction, and look at Figures 1 and 2. Say in one sentence why Figure 1 cannot be explained by overfitting.

*Second pass.* Read these parts, in this order:

1. **Sections 3.1 and 3.2, the idea.** Find the sentence in which the authors say what the layers should learn in place of the whole function. Compare it with the formula in Module 5, Topic 3.
2. **Section 4.1 with Figure 4 and Table 2, the main test.** With 18 layers, plain and residual networks have **27.94%** and **27.88%** error. With 34 layers, they have **28.54%** and **25.03%**. In Figure 4, look at the thin lines for training and the thick ones for validation. Which of the two tells you that the problem is one of training?
3. **The paragraph on vanishing gradients** in the same section. The authors checked their gradients and call this cause unlikely. They offer a guess of their own, and leave the question to later work. Note the exact strength of their words.
4. **Table 3, the shortcuts.** Types B and C reach **24.52%** and **24.19%** with 34 layers. Ask what this small difference says about the need for weights on the shortcut.
5. **Section 4.2 with Table 6, the small pictures.** The error falls from **8.75%** with 20 layers to **6.43%** with 110 layers, and rises to **7.93%** with 1,202. Look at the number for 110 layers once more: it is the best of five runs. The mean is 6.61% with a spread of 0.16.
6. **Figure 7, the responses.** It asks whether the blocks really make small changes. This is a test of the *reason* and not only of the result.

*You may skip* Section 4.3 and the appendices on finding objects, unless you want to use them for a detector.

**Build it small.** Module 5, Topic 3 has the code for plain and residual networks on the 8 × 8 digits. Repeat it with three depths and three seeds. Then change **one** thing that the paper holds fixed, such as the learning rate or the number of epochs. Does the plain network catch up? What does this say about the claim?

**Questions to think about**

1. The plain network with 34 layers contains the one with 18 layers as a special case. Why is this argument needed before Figure 1 becomes surprising?
2. For 110 layers, the authors first train with a smaller learning rate until the network begins to learn. Is it fair to do this for one depth only?
3. The error of 1,202 layers is explained by overfitting. Which number in the paper supports this? Which experiment would test it?
4. Skip connections and better starting weights both help deep networks. How would you plan an experiment that separates the two?
5. An LSTM and a residual block both add something to an old value. Which part of the LSTM has no partner in the residual block, and does it matter?

---

## Paper 2: letting the decoder look back

**Title:** Neural Machine Translation by Jointly Learning to Align and Translate

**Authors:** Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio

**Year:** 2014 on arXiv, presented at the conference ICLR in 2015. Peer-reviewed.

**Free and legal link:** https://arxiv.org/abs/1409.0473 [S664]

**Why we chose it.** This is where attention for translation was introduced. The next section of the course is built on attention, so it is worth seeing the idea in its first form: as an answer to one concrete weakness, the vector of fixed length. The model is a recurrent network, so you can follow every part of it.

:::warning Other names for things that you know
The word *attention* is rare in this paper. The authors speak of an **alignment model** and of **soft alignment**. Their model is called **RNNsearch**, and the plain model without attention is **RNNencdec**, or RNNenc in the graph. The words **annotations** and **expected annotation** mean the encoder states and the context vector.
:::

**Words to know first**

| Word | Meaning here |
|---|---|
| Alignment | Which input word belongs to which output word |
| Annotation *hⱼ* | The encoder state for input word *j*, made from both reading directions |
| BLEU | A score for translations that counts short word sequences shared with human ones. More is better |
| UNK | The token for words outside the vocabulary, our `<unk>` |
| Phrase-based system, Moses | The older way of translating, with large tables of phrases |
| Gated hidden unit | A close relative of the GRU |
| Maxout | A layer that keeps the larger one of two values. You may read it as "one more layer" |
| Adadelta | An optimiser that adapts its steps, a relative of RMSProp |
| Beam search | As in Module 6, Topic 5 |

**Reading guide**

*First pass.* Read the abstract, the introduction and the conclusion. Then look at Figure 2. It is the most important graph of the paper: BLEU against the length of the sentence.

*Second pass.* Read these parts, in this order:

1. **Section 2.1, the plain model.** Find the vector *c* that must hold the whole sentence.
2. **Section 3.1, the new decoder.** Write its three formulas next to those in Module 6, Topic 5: score, softmax, weighted sum. Notice that the decoder asks with its **previous** state.
3. **Section 3.2, the encoder.** It reads in both directions. Ask why a state from only one direction would be a poor annotation for the first words.
4. **Section 5.1 with Table 1.** Each model was trained twice: with sentences of up to **30** and of up to **50** words. On all test sentences, the models trained up to 50 words reach **17.82** BLEU without and **26.75** with attention. The phrase-based system has **33.30**. Now look at the second column, which leaves out sentences with unknown words: **26.71**, **34.16** and **35.63**. The best attention model was trained much longer and reaches **36.15** there. Which of the two columns would you quote to a customer, and why?
5. **Section 5.2 with Figure 3.** Each picture is a map of weights. Find a place where the word order differs between English and French, and follow the bright squares.
6. **Section 5.2.2, long sentences.** Two examples are translated by both models. Compare where the plain model loses the thread.

*You may skip* most of Section 6 and the details in Appendix A. Table 2 in the appendix is worth a look: training a model took about **110 hours**, and 252 hours for the longest run.

**Build it small.** Module 6, Topic 5 has a model that reverses lists of digits. Draw your own Figure 2: the share of completely right outputs against the length, with and without attention, for three seeds. Then train a second pair with shorter lists, as the authors did with 30 and 50 words. Does the same pattern appear?

**Questions to think about**

1. Figure 2 has four lines, and not two. What does the comparison of 30 with 50 training words add to the argument?
2. The plain model and the attention model have the same hidden size, but not the same number of parameters. Does this weaken the claim? How could one answer the objection?
3. The authors show four maps of weights that look sensible. What can four chosen examples prove, and what would be a stronger test?
4. In the first column of Table 1, the older system wins clearly. How do the authors deal with this, and do you find it fair?
5. Attention computes one score for each pair of input and output words. The authors call this cost acceptable for sentences of 15 to 40 words. For which data would you disagree?

---

## Your reading note

Write half a page for each paper, as in Sections 1 and 2, and add three lines:

1. The claim, in one sentence of your own
2. The figure or table that carries it, and what its axes or columns are
3. One limit that the authors name, and one that you found yourself
4. Another explanation for the main result, and the experiment that could rule it out
5. **New:** a list of all the settings needed to repeat the main experiment, with a mark for those that you could not find
6. **New:** the result of your small version, with its seeds, next to the claim of the paper
7. **New:** if the two differ, three possible reasons, sorted by how likely you think they are

:::key If your small version disagrees
This is not a failure. A small version has other data, fewer steps and fewer weights. Say what you changed, and claim only what your runs show.
:::

## Sources

- [S520] He, Zhang, Ren and Sun, 2015
- [S664] Bahdanau, Cho and Bengio, 2014

Links and notes are in `sources.md`.
