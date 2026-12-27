# Topic 1: What deep learning is

## What you will learn

By the end of this topic you can:

- say how artificial intelligence, machine learning and deep learning fit inside one another
- explain what the word "deep" means
- describe the loop a network goes through when it learns
- judge whether a problem suits deep learning, or whether something simpler will do

**What you need first:** nothing. Every new word is explained when it appears.

## The idea in plain words

Try to write down exact rules for recognising a cat in a photo. "It has pointed ears" fails for a cat that is curled up. "It has whiskers" fails when the photo is dark. You recognise a cat at once, but you cannot say how.

Computers have the opposite strength. They are excellent at tasks with exact rules, such as chess, and for a long time they were poor at tasks that people do without thinking, such as recognising a face or a spoken word [S1].

Deep learning is a way round this. Instead of writing the rules, you show the computer thousands of examples, each with the right answer. The computer adjusts itself until its own answers come close to the right ones.

**An everyday comparison.** Think of a child learning what a dog is. Nobody gives the child a definition. An adult points and says "dog" many times, and corrects the child who calls a sheep a dog. After enough examples, the child recognises a dog it has never met.

**Where the comparison stops being true.** A child needs only a few examples and understands that a dog is alive, eats and can bite. A network usually needs far more examples, and it understands nothing about dogs. It has only found number patterns that go together with the label "dog".

## Formal definition

:::definition Machine learning
**Machine learning** is the study of computer systems that improve at a task by learning from data, instead of following rules that a person wrote for every case.
:::

:::definition Deep learning
**Deep learning** is a kind of machine learning that uses models made of many layers, one after another. Each layer turns its input into a slightly more useful form, so that complicated ideas are built from simpler ones. The layers are learned from data.
:::

Both follow the standard textbook by Goodfellow, Bengio and Courville [S1]. A **model** here means a calculation with adjustable numbers inside it: data goes in, an answer comes out. In deep learning the model is called a **neural network**, or just a network.

## How it works

### AI, machine learning and deep learning

These three names are often mixed up. They are not three rival things: each one sits inside the one before it, as the picture shows.

![Three ovals, one inside another. The largest is artificial intelligence, with hand-written rules, search and planning. Inside it is machine learning, with decision trees and linear regression. Inside that is deep learning, with networks that have many layers.](images/topic-1-nested.svg)

*What to notice: all deep learning is machine learning, but plenty of machine learning is not deep.*

| Name | What it covers | Example |
|---|---|---|
| Artificial intelligence (AI) | Any method that lets a computer do something we would call intelligent | A chess program that follows rules written by people |
| Machine learning | AI that learns from examples | A program that learns to spot spam from old emails |
| Deep learning | Machine learning with many-layered networks | A program that turns speech into text |

### Why it is called deep

"Deep" has nothing to do with deep thinking. It describes the layers. A **layer** is one step of the calculation: it receives numbers, changes them, and passes new numbers on. A deep network has many of these steps, one after another [S2].

Why bother with many steps? Because hard ideas can be built from easy ones. In a photo, the first layer can find edges. The next can join edges into corners and outlines. A later one can join those into parts, and the last can name the object [S1].

![Five boxes joined by arrows. A photo made of raw pixel numbers goes to layer 1, which finds edges, then layer 2, which finds corners and outlines, then layer 3, which finds parts such as a wheel, and finally the output, which says car.](images/topic-1-layers.svg)

*What to notice: nobody tells the network to look for edges or wheels. It finds useful steps by itself during learning. Real layers are rarely as tidy as this drawing.*

This is the main difference from older methods. There, a person chose the **features**, meaning the measurements the model looks at, such as "number of straight lines". A deep network learns its own features. That is called **representation learning** [S1].

:::warning How many layers make a network deep?
There is no agreed number. The textbook says so plainly: depth can be counted in more than one way, and no single value is the correct one [S1]. If an exam asks, say that deep means "several learned layers between input and output", and add that there is no fixed limit.
:::

### How a network learns, step by step

Inside a network there are adjustable numbers called **parameters**. Changing them changes its answers. Learning, also called **training**, means finding good values for them. It is a loop of four steps [S2]:

1. **Start** with random parameters. The network knows nothing yet, so it guesses.
2. **Take some examples** whose right answers are known. The right answer is called the **label**.
3. **Adjust the parameters a little**, so that the network's answers move closer to the labels.
4. **Repeat** steps 2 and 3 until the results stop getting better.

Four things make this possible, and you will meet them in every module of this course [S2]:

| Part | Plain meaning |
|---|---|
| Data | The examples to learn from |
| Model | The calculation with adjustable parameters |
| Objective function, also called the loss | A number that says how wrong the answers are |
| Optimisation algorithm | The rule for changing the parameters to make the loss smaller |

**A tiny example by hand.** Imagine a model with just one parameter, *w*. It predicts the price of a taxi ride as *w* × kilometres. We know one true ride: **4 km** cost **12** coins. So the right value is 3, but the model does not know that.

| Round | *w* now | Prediction for 4 km | True price | Error | Change |
|---|---|---|---|---|---|
| 1 | 1.0 | 4 | 12 | 8 too low | raise *w* by 1.0 |
| 2 | 2.0 | 8 | 12 | 4 too low | raise *w* by 0.5 |
| 3 | 2.5 | 10 | 12 | 2 too low | raise *w* by 0.25 |
| 4 | 2.75 | 11 | 12 | 1 too low | raise *w* by 0.125 |

The error halves each round, and *w* creeps towards 3. In this made-up example, the rule was "change *w* by one eighth of the error". Real networks do the same thing with far more parameters. Module 2 shows where such a rule comes from.

Now a real run. We trained a small network on **1,257** handwritten digits [S9] and, after each round, tested it on **540** digits that it had never seen. One round through all the training examples is called an **epoch**.

![Line graph of wrong answers on new digits over 40 rounds of training. It starts at 79.1 percent after round 1, falls to 12.4 percent after round 10, and reaches 3.3 percent after round 40.](images/topic-1-learning.svg)

*What to notice: the wrong answers fall fast at first, from **79.1%** to **12.4%** in ten rounds, then slowly, to **3.3%** after forty.*

After round 1 the network was wrong about eight times in ten. Guessing among ten digits would be wrong about nine times in ten, so it had learned a little already.

### What deep learning is good and bad at

Deep learning has brought great progress on images, sound and text [S1, S4]. These kinds of data have something in common: a single number in them means almost nothing. One pixel cannot tell you that a photo shows a cat. The meaning is in how thousands of numbers fit together, and layers are good at finding that.

It is not always the best tool. One older method is the **decision tree**, which finds its answer through a chain of yes-or-no questions, such as "is the income above 30,000?". The computer learns the questions from data. **Tree-based models** use one such tree or many together. For ordinary tables, such as a spreadsheet of customers, a large comparison on **45** datasets found that tree-based models still did better on medium-sized data, about **10,000** rows, and were faster too [S4].

| Good fit | Poor fit |
|---|---|
| Images, sound, text, video | Small tables with clear columns |
| Many labelled examples, or a trained network to start from | Very few examples and nothing to start from |
| The rules are impossible to write down | The rules are simple and known |
| A wrong answer now and then is acceptable, or a person checks | Every decision must be explained exactly |

The number of examples matters a great deal. We trained a small network and a much simpler model on the same digits, with more and more examples. The simpler one is a **linear model**: it multiplies each input by a number, adds up the results, and has no layers in between.

![Line graph comparing a neural network and a simple linear model on new digits. With 30 training digits they get 70.7 and 66.7 percent right. With 1257 training digits they get 98.0 and 97.0 percent right. The two lines stay close together.](images/topic-1-examples.svg)

*What to notice: both improve with more examples, and on this easy task the simple model is only about **1** percentage point behind (97.0% against 98.0%). Each point is the average of five runs.*

:::key Try the simple model first
A network is worth its extra cost only if it clearly beats a simple model on the same data. Always compare.
:::

## Examples

:::example 1. Simple: is it deep learning?
A shop's website gives **10%** off when the basket is above 50 coins. A programmer typed in that rule. Nothing was learned from data, so this is neither machine learning nor deep learning.
:::

:::example 2. In between: learning without depth
A bank looks at 8 columns of past loans, such as income and age, and a decision tree learns which loans were not paid back. It learned from examples, so it is machine learning. It has no stack of learned layers, so it is not deep learning.
:::

:::example 3. Realistic: reading handwriting
The network in our graph receives 64 numbers, one for each square of an 8 × 8 picture. It passes them through two learned layers of 32 values each and gives one score for each digit from 0 to 9. It learned from examples and it has several learned layers, so it is deep learning, although a small case of it.
:::

:::example 4. Historic: AlexNet
In 2012 a network now known as AlexNet sorted photos into **1,000** classes, meaning 1,000 kinds of object. It had **eight** learned layers and about **60 million** parameters. On one set of test photos, its first guess was wrong **37.5%** of the time. The right answer was missing from its five best guesses only **17.0%** of the time, which the authors reported as considerably better than earlier results [S3]. Five of its layers were of a special kind for pictures, which you will build in Module 5.
:::

## Real-world use

:::realworld Medicine: checking the eye
Researchers at Google trained a deep network on **128,175** photos of the back of the eye to find signs of diabetic retinopathy, an eye disease caused by diabetes. The photos had been graded by a panel of **54** doctors. The study was published in the medical journal JAMA in 2016. Its authors said that more research was needed to show whether using it improves patients' care [S5].
:::

:::realworld Finance: stopping stolen cards
The payment company Stripe checks online payments for fraud. It says its system looks at more than **1,000** characteristics of a payment and decides in less than **100 milliseconds**. In mid-2022 it moved to a system built only on deep networks, after using one that combined them with a tree-based model [S7]. Notice that this is table-like data at a huge scale, so the result for medium-sized tables in the last section does not settle every case.
:::

:::realworld Business: what to watch next
Engineers at YouTube described a recommendation system with two deep networks. The first picks a set of possible videos, and the second puts them in order [S8].
:::

:::realworld A warning from hospitals
A 2018 study trained networks to find pneumonia in chest X-rays from several hospital systems. In **3 of 5** comparisons the networks did worse on X-rays from other hospitals. They had also learned to recognise which hospital an X-ray came from, with **99.95%** accuracy for one of them [S6]. A clue like that can help a network score well without looking at the disease.
:::

## Common mistakes

:::warning "Deep learning and AI are the same"
Deep learning is one part of AI. A program of hand-written rules can be AI without learning anything.
:::

:::warning "Deep means the network understands"
Deep refers to the number of layers. The hospital study shows a network that gave good answers for a poor reason [S6].
:::

:::warning "A bigger network is always better"
On our digits, a simple model came within about 1 percentage point of the network. On medium-sized tables, tree-based models often win [S4].
:::

:::warning "Good on the training examples means good"
A network can do well on examples it has already seen and badly on new ones. Always test on data that was kept aside.
:::

## Key points

:::key How the names fit together
Deep learning is inside machine learning, and machine learning is inside artificial intelligence.
:::

:::key What makes it deep
Many learned layers, one after another. Simple features are combined into complex ones, and the network finds the features itself.
:::

:::key How it learns
Start with random parameters, look at examples, adjust a little to reduce the error, and repeat.
:::

:::key When to use it
Best for images, sound and text with many examples. For small or medium-sized tables, try a simpler model first.
:::

## Exam practice

**Short questions**

1. *Define deep learning.* (2 marks)

   **Model answer:** Deep learning is a kind of machine learning that uses models with many layers, one after another. Each layer turns its input into a more useful form, and the layers are learned from data.

2. *Give one example of AI that is not machine learning, and say why.* (2 marks)

   **Model answer:** A chess program that follows rules written by people. It does something we call intelligent, but it does not improve by learning from data.

3. *What is a parameter, and what happens to it during training?* (2 marks)

   **Model answer:** A parameter is an adjustable number inside a model. Training changes it a little at a time so that the model's answers move closer to the correct labels.

4. *What is representation learning?* (2 marks)

   **Model answer:** It is learning the features, the useful forms of the data, from the data itself instead of having a person design them.

**Long questions**

5. *Describe the training loop of a neural network, and name the four parts that make learning possible.* (8 marks)

   **Model answer:** Training begins with random parameters, so the first answers are guesses. Some labelled examples are taken from the data and passed through the model. An objective function, or loss, gives a number for how wrong the answers are. An optimisation algorithm then changes the parameters slightly so that the loss gets smaller. This repeats until the results stop improving. The four parts are the data, the model, the objective function and the optimisation algorithm. The model should then be tested on examples kept aside, because good results on the training examples do not prove that it works on new ones.

6. *A clinic has a table of 900 patients with 12 columns and wants to predict who will miss an appointment. A supplier offers a deep network. What do you advise?* (8 marks)

   **Model answer:** Start with a simple model, such as a decision tree or a linear model. The data is a small table with clear columns, and research on tables of about 10,000 rows found that tree-based models did better than deep networks. The clinic has far fewer rows than that. A simple model is also faster to train and easier to explain to staff. Keep some patients aside and test both models on them. Choose the network only if it is clearly better there. Also test on patients from a later month or another clinic, because a model can learn clues that hold in one place only, as the study on chest X-rays showed.

## Sources

- [S1] Goodfellow, Bengio and Courville, *Deep Learning*, Chapter 1
- [S2] *Dive into Deep Learning* (first edition by Zhang, Lipton, Li and Smola), chapter "Introduction"
- [S3] Krizhevsky, Sutskever and Hinton, 2012
- [S4] Grinsztajn, Oyallon and Varoquaux, 2022
- [S5] Gulshan and others, 2016
- [S6] Zech and others, 2018
- [S7] Drapeau, Stripe, 2023
- [S8] Covington, Adams and Sargin, 2016
- [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs of digits come from our own runs: see `images/topic-1-graphs.py`.
