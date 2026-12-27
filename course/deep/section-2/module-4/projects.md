# Module 4 projects: networks that keep their promise

Every project here is built around a way to fool yourself: too few people, a sensor that changes with age, a comparison that was not fair. The network is the smaller part of the work. The larger part is the proof that your result will still hold tomorrow.

| Project | Domain | What the network must do |
|---|---|---|
| 1. 450 numbers, 174 people | Medicine | Tell people with Alzheimer's disease from healthy people by their handwriting, without fooling itself |
| 2. The nose that grew old | Chemistry and industry | Name a gas from 16 sensors that slowly change over three years |
| 3. Letters that few can read | History and culture | Read characters from old Japanese books, and prove that changed copies of the pictures help |

The tutor gives you all three, in this order. The first is about overfitting and leakage. The second is about data that drifts, and about normalisation layers. The third is about augmentation and fair tuning.

**How these projects were chosen.** We left out flowers, ordinary digits, cats and dogs, and house prices, which many courses use. Then we searched for tutorials on the three that remained. For the first two datasets we found only research papers. A tutorial exists for the small sister of the third dataset, with ten characters and a network made for pictures. It uses no changed copies of the pictures, and its settings are fixed in advance [S390]. You take the large version with 49 characters, and your question is another one.

**What we checked.** We opened the page of each dataset and confirmed its size, contents and licence on 27 December 2026. We did not open the data files themselves. Load the file first, print the shape and the first rows, and compare them with the description here. If they differ, trust the file and say so. We give you no score to reach. Your own baseline, tuned with the same care as your network, is the mark to beat.

**What you may use:** everything from Modules 1 to 4. Networks that are made for pictures come in Module 5, so please stay with linear layers here, also in Project 3. pandas reads the tables. A laptop is enough. For Project 3, a free cloud notebook saves time.

## Rules for all three projects

1. Write down your split and your plan **before** the first training. Keep this note, and hand it in.
2. Everything that is learned from data happens inside the training part: means, fillings, and the choice of columns.
3. Keep a record of every trial in a CSV file, with the seed, and also the trials that failed.
4. The baseline gets the same number of trials as the network.
5. Report a mean and a spread over at least five runs. A single run proves nothing.
6. The test part is used once.

## How to use the hints

In this section the tutor gives directions and asks questions, but no solutions. Try alone first. Open one step of the ladder only when you are stuck, and then go back to work.

1. **Study the data.** What is in it, and what could be found?
2. **Small hint.** Where to look.
3. **Bigger hint.** How two things may be connected.
4. **A way forward.** Begins with your own idea and asks the next question.

When you ask the tutor for help, bring your record of trials and both loss curves.

---

## Project 1: 450 numbers, 174 people

**The problem.** Alzheimer's disease changes how people move, and writing is a very fine movement. People were asked to write and draw, and the movement of the pen was measured in many ways. Can a network use them to tell ill from healthy people, when there are far more measurements than people?

**Domain:** medicine.

**Data.** DARWIN, by Francesco Fontanella and colleagues, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/732/darwin. Licence: CC BY 4.0. File: `data.csv`. [S385]

- **174** people, one row for each, with no missing values
- **89** people with Alzheimer's disease and **85** healthy people [S386]
- **25** tasks of writing and drawing, with **18** measurements for each: total time, time with the pen in the air, speed, pressure and others. That makes 25 × 18 = 450 columns [S386].
- Besides these, there is a column `ID`, and a column that names the group: P for patient, H for healthy

```python
import pandas as pd
data = pd.read_csv("data.csv")
print(data.shape)
print(list(data.columns[:4]), "...", list(data.columns[-3:]))      # find the ID and the group
print(data.iloc[:, -1].value_counts())
```

**What it proves:** working where overfitting is certain, finding leaks in your own work, choosing regularisation with evidence, and saying how unsure a result is.

**Taught in:** Topic 1 (curves, leakage, `SelectKBest`), Topic 2 (weight decay, dropout, early stopping, label smoothing), Topic 6 (random search, baselines, spread), and Module 3, Topic 6 (recall and specificity).

**Submit**

1. The plan that you wrote before the first training.
2. Training and validation curves of a network without any regularisation, and one sentence about them.
3. A table that compares at least three kinds of regularisation, each alone and one combination, on the same splits.
4. Logistic regression as a baseline, with the same number of trials.
5. Results over at least **ten different splits** into training and test part: mean, lowest and highest accuracy, recall and specificity.
6. One experiment in which you cheat **on purpose**: choose the 20 best columns on all rows, then split. How much does the score gain? Explain it.
7. One page for a doctor who asks: "Can I use this next week?"

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Plan and splits | 20 | Written first, `ID` not used, all choices made inside the training part of each split |
| Regularisation | 25 | One change at a time, strength chosen on validation data, both curves read correctly |
| Baseline | 15 | Same trials, same splits, reported even if it wins |
| Uncertainty | 20 | Ten splits, spread shown, one person translated into percentage points |
| The leak and the report | 20 | Gain measured and explained, limits clear to a doctor |

**Hint ladder**

1. **Study the data.** How large is the test part if you set 20% aside? What is one person worth in percentage points? Do the columns have similar sizes? Are some of them almost copies of others?
2. **Small hint.** Train a network without regularisation and look at the training accuracy. How many epochs does it need to reach 100%? What do you conclude from this about the 100%?
3. **Bigger hint.** Your validation part holds only about 35 people. Compare the best epoch in three runs with different seeds. If it jumps about, how far can you trust a choice that was made on this validation part? What could you average?
4. **A way forward.** Take your best setting so far, and write down which decisions led to it and which people were used for each decision. Is there anyone who helped with a decision and also sits in a test part? If so, which step must move inside the loop over the splits? After that, compare your spread over the splits with the distance to the baseline. Which of the two is larger, and what may you then claim?

**Why it adds to your profile.** Small medical datasets are common, and results on them are often too good to be true. You can show that you find such errors in your own work before others do.

---

## Project 2: The nose that grew old

**The problem.** An "electronic nose" is a set of chemical sensors that tells gases apart. The sensors age, so the same gas gives slightly different numbers each year. This slow change is called **drift**. A network that was perfect in the first months gets worse without any warning. How much worse, and what can you do about it before it happens?

**Domain:** chemistry and industrial safety.

**Data.** Gas Sensor Array Drift Dataset, by Alexander Vergara, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset. The page gives the licence CC BY 4.0, but the description adds that the data is for research only and not for commercial use. Respect the stricter rule. [S387]

- **13,910** measurements with no missing values
- **128** inputs: 16 sensors with 8 values each
- Six gases as classes: ethanol, ethylene, ammonia, acetaldehyde, acetone and toluene, in very different strengths
- Collected over 36 months and stored in ten files, `batch1.dat` to `batch10.dat`, in the order of time. We call them **periods** here, because "batch" already means something else for you.
- Period 1 covers months 1 and 2, and period 10 is month 36

```python
import numpy as np
from sklearn.datasets import load_svmlight_file
periods = {}
for k in range(1, 11):
    X, y = load_svmlight_file(f"batch{k}.dat", n_features=128)
    periods[k] = (X.toarray().astype(np.float32), y.astype(int) - 1)       # classes 0 to 5
    print(k, periods[k][0].shape, np.bincount(periods[k][1], minlength=6))
```

`load_svmlight_file` reads a file in which each value is written as "column:value". `toarray()` turns the result into an ordinary table.

**What it proves:** a test that follows time, normalisation layers used with understanding, a deep network that starts in good health, and changed copies for data that are not pictures.

**Taught in:** Topic 1 (the future must not help the past), Topic 3 (starting weights, signals), Topic 4 (batch and layer normalisation, running averages), Topic 5 (changes that keep the label), and Topic 6 (fair comparison).

**Submit**

1. The plan: which periods are for training, which one is for validation, and which are for the test.
2. A graph of the accuracy in each later period, for a network that was trained on the early periods only.
3. The same accuracy with an ordinary mixed split of all rows. Put both numbers side by side.
4. A network with at least six hidden layers in three versions: plain, with batch normalisation, and with layer normalisation. Show the size of the signal in each layer before training, and the accuracy in the later periods after it.
5. One idea of your own against drift, tested fairly, with a baseline that is as simple as possible.
6. Half a page for a factory: after how many months should the nose be calibrated again, and how would the staff notice that it is time?

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Split by time | 20 | Later periods never used for any choice, mixed split shown only as a warning |
| Three versions | 25 | Same trials for each, healthy start shown by measurement, `eval()` used, differences explained |
| Drift over time | 20 | Graph for each period, with the numbers of each gas in mind |
| Own idea | 20 | A reason first, then a fair test with several seeds, also if it fails |
| Report | 15 | A clear rule for the factory, and the limits |

**Hint ladder**

1. **Study the data.** Count the gases in each period. Are all six always there? Compare the mean of a few columns in period 1 and in period 10. How large are the values, and how different are the columns?
2. **Small hint.** Look at the accuracy for each gas in each period, and not only at the total. Does everything get worse together, or are two gases mistaken for each other?
3. **Bigger hint.** A batch normalisation layer keeps running averages. From which months do they come, and to which months are they applied? Layer normalisation has no such memory, but it removes something else from each measurement. What could this be here, and is it useful for naming a gas?
4. **A way forward.** Describe your best version, and say what you think goes wrong in the late periods: a shift of all sensors, a change of single sensors, or a new mix of gases? Which two numbers from the data would support your guess? Only then think about changed copies in training. Topic 5 asks: can such an example appear in real use? Which small random change would look like a sensor that has aged, and how would you choose its strength without touching the test periods?

**Why it adds to your profile.** Almost every model in a company meets drift. A graph that shows how a network ages, with a plan for it, is worth more in an interview than one high number.

---

## Project 3: Letters that few can read

**The problem.** Japan has millions of books and papers in an old flowing script called Kuzushiji. The researchers behind this dataset write that most people in Japan today cannot read books that are more than 150 years old [S389]. Networks could help to open these books again. How well can a simple network read single characters, and do changed copies of the pictures really help?

**Domain:** history and culture.

**Data.** Kuzushiji-49, by Tarin Clanuwat and colleagues: https://github.com/rois-codh/kmnist. Licence: CC BY-SA 4.0. You may use and share the data if you name the source, and if you share a changed version, it must have the same licence. The page asks for this credit: "KMNIST Dataset" (created by CODH), adapted from "Kuzushiji Dataset" (created by NIJL and others), doi:10.20676/00000341. [S388]

- **270,912** grey pictures of 28 × 28 pixels: 232,365 for training and 38,547 for the test
- **49** classes: 48 characters of the script Hiragana and one sign for repetition. Some classes are rare.
- Four files with pictures and labels in NumPy form, and one table that names the classes. The largest file has 63 MB. The page gives the links and a small download program.
- The page recommends **balanced accuracy**: the mean of the recalls of all classes [S388]
- The characters come from 35 books of the 18th century. Training and test pictures come from the **same** 35 books [S389].

```python
import numpy as np
X = np.load("k49-train-imgs.npz")["arr_0"]
y = np.load("k49-train-labels.npz")["arr_0"]
print(X.shape, X.dtype, X.min(), X.max())
counts = np.bincount(y)
print("rarest class:", counts.min(), "most common class:", counts.max())
```

You do not need all the pictures. Decide on a part that trains in a few minutes, for example a fixed number for each class, and say how you chose it.

**What it proves:** loading pictures through your own dataset class, deciding which changes are safe, a measure that respects rare classes, and a comparison that others can repeat.

**Taught in:** Topic 5 (augmentation, mixup), Topic 6 (random search, records, fair comparison), Topics 2 to 4 (regularisation, start, normalisation), and Module 3, Topics 2 and 6 (own dataset class, macro recall).

**Submit**

1. A sheet with 20 changed copies of real characters, and your decision for each kind of change: safe, unsafe or not sure. Give your reason.
2. The code, with the changes made inside the dataset class, for the training part only.
3. The record of your search: at least 15 trials, on the right scales.
4. A comparison of three versions: no change, your safe changes, and mixup. Each version gets its own search for the learning rate and at least five seeds.
5. Balanced accuracy and ordinary accuracy on the test pictures, once, for the final version and for a simple baseline.
6. The ten pairs of characters that are mixed up most often, with pictures, and your explanation.
7. Half a page for a librarian who wants to use the network on a book that is not among the 35.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Safe or unsafe | 20 | Judged by looking at the characters, doubts stated, unsafe changes left out |
| Pipeline | 20 | New random changes for each picture and each epoch, clean validation part, no copies before the split |
| Fair comparison | 25 | Same trials for each version, five seeds, mean and spread, complete record |
| Results | 20 | Balanced accuracy, baseline, rare classes looked at, pairs explained |
| Report | 15 | Says why a new book may be harder, and how one could test this |

**Hint ladder**

1. **Study the data.** Show ten pictures of the same class next to each other, for five classes. Do they all look alike? The authors point out that one character may have several quite different shapes [S389]. What does this mean for a network with one output for each class?
2. **Small hint.** Take a character, mirror it, and compare it with the other 48 classes. Then turn it by 5, 15 and 45 degrees. At which point would you no longer dare to name it?
3. **Bigger hint.** Your ordinary accuracy may be clearly higher than the balanced one. Which classes cause the gap? Look at the way you chose your part of the pictures, and at the loss. Which settings from Module 3 treat rare classes differently?
4. **A way forward.** Lay out your three versions and the budget that each one received. Did the version with changes have enough epochs, although its task is harder? How would you see this in the curves? If two versions lie within the spread, which sentence may you still write in the report? And think of the librarian: which split of the pictures would answer the question about a new book, and do the files tell you which book a picture comes from?

**Why it adds to your profile.** You work with a script that you probably cannot read. So you must rely on careful measurement and not on your eye. The record and the fair comparison are what a research team would ask of you.

---

## Before you submit

- Is the plan from before the first training in the folder, unchanged?
- Can somebody repeat your best trial from the record alone?
- Did the baseline get as many trials as the network?
- Do all results have a mean, a spread and the number of runs?
- Was anything learned from the validation or test part, even a mean?
- Did you use `eval()` before each measurement?
- Did you name the dataset, its author and its licence?

If the simple baseline wins, say so. A fair test with an unwelcome answer earns full marks.

## Sources

- [S385] Fontanella, DARWIN, UCI
- [S386] Cappiello and others, a study that uses DARWIN, 2024
- [S387] Vergara, Gas Sensor Array Drift Dataset, UCI, 2012
- [S388] Kuzushiji-49, page of the dataset on GitHub
- [S389] Clanuwat and others, "Deep Learning for Classical Japanese Literature", 2018
- [S390] PyImageSearch, tutorial on Kuzushiji-MNIST, 2021

Links and notes are in `sources.md`.
