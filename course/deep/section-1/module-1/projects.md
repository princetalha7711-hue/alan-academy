# Module 1 projects: networks that you set by hand

You have not learned training yet, and that is the point. In these three projects **you** choose every weight and every bias. Module 2 will show how a network finds its own. Few portfolios contain a network whose every number the author can explain.

| Project | Domain | What the network must do |
|---|---|---|
| 1. Two answers at once | Medicine | Repeat the decisions of a medical expert for two illnesses |
| 2. The machine that must not stop | Manufacturing | Turn five written failure rules into layers, and find out which rules cannot be copied |
| 3. Which room is the phone in? | Tech | Name one of four rooms from seven Wi-Fi signals |

The tutor gives you all three, in this order. The first has exact answers, the second has rules with limits, and the third has groups that may overlap.

**How these projects were chosen.** We searched for tutorials first. The usual ones, such as flowers, ship passengers and house prices, were rejected. The three datasets below are public and used in research. The second one also appears in tutorials, but there a model is trained on it. In our searches we found no tutorial that asks you to set the network by hand.

**What we checked.** We opened the page of each dataset and confirmed its size, contents and licence on 27 December 2026. We did not open the data files themselves. So the first step is always yours: load the file, print the shape and the first rows, and compare them with the description here.

**What you may use:** everything from Topics 1 to 5: arrays, masks, neurons, step, ReLU, sigmoid, softmax, `argmax`, layers, parameter counts and the `forward` function of Topic 5. Two extra tools help you: pandas reads tables, and matplotlib draws pictures. Each project gives you the lines you need. Install them once with `pip install pandas matplotlib`. An ordinary laptop is enough.

## How to use the hints

Try alone first. Open one step of the ladder only when you are stuck, and then go back to work.

1. **Study the data.** What is in it, and what could be found?
2. **Small hint.** Where to look.
3. **Bigger hint.** How two things may be connected.
4. **A way forward.** Begins with your own idea and shows the next move.

When you ask the tutor for help, say what you tried and what you saw. The tutor starts from your idea.

---

## Project 1: Two answers at once

**The problem.** Two illnesses of the urinary system share some of their signs. A patient can have one of them, both, or neither. Can a small network, set by hand, give the same two answers as a medical expert?

**Domain:** medicine.

**Data.** Acute Inflammations, by Jacek Czerniak, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/184/acute+inflammations. Licence: CC BY 4.0, so you may use and share it if you name the source. [S181]

- **120** possible patients, one in each row, with no missing values
- Six inputs: temperature (35 to 42 °C), and yes or no for nausea, lumbar pain (pain in the lower back), urine pushing (a constant need to go), micturition pains (pain when passing water) and burning
- Two targets, each yes or no: inflammation of the bladder, and nephritis (inflammation of the kidney)
- The data was made by a medical expert to test a computer system that follows rules. These are not records of real patients. Say so in your report.

```python
import pandas as pd
names = ["temperature", "nausea", "lumbar", "pushing", "micturition", "burning", "bladder", "nephritis"]
data = pd.read_csv("diagnosis.data", sep="\t", decimal=",", header=None, names=names, encoding="utf-16")
print(data.shape)
print(data.head())
temperature = data["temperature"].to_numpy(dtype=float)
lumbar = (data["lumbar"] == "yes").to_numpy(dtype=int)      # do the same for the other columns
```

The file uses a decimal comma (`35,9`) [S181], and a published script reads it with an unusual way of storing letters, called UTF-16 [S182]. The two settings `decimal` and `encoding` take care of this. If reading fails, leave out `encoding`.

**What it proves:** turning words into numbers, building logic from neurons, choosing the right output layer, and testing every possible case.

**Taught in:** Topic 2 (numbers from the real world), Topic 3 (AND and OR), Topic 4 (one output for each label), Topic 5 (forward pass, counting).

**Submit**

1. Your code, which runs from the first line to the last.
2. A drawing of the network with every weight and bias, and the number of its parameters.
3. For each illness, a table with four counts: right "yes", right "no", missed cases, false alarms.
4. A test on **all possible patients**: the 32 combinations of the five yes or no signs, each at several temperatures around your limit. Which answers do you doubt?
5. Half a page: what the network does, why its result on 120 made-up cases is no proof for a clinic, and what you would check next.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Data loaded and coded correctly | 15 | Shapes checked, yes and no as 1 and 0, targets not used as inputs |
| Network design | 30 | Each hidden neuron asks one clear question, and two separate outputs are used |
| Correct forward pass | 15 | Matrix form for all rows at once, parameters counted |
| Testing | 20 | Both kinds of mistakes counted for each illness, and all possible patients tried |
| Honest report | 20 | Limits stated: made-up cases, no real use, doubtful combinations named |

**Hint ladder**

1. **Study the data.** Count the "yes" answers in each column. How many patients have both illnesses, and how many have neither? What does that say about softmax at the output?
2. **Small hint.** Take nephritis first. Look at the temperature of the patients with it and of those without it. Then look at the column for lumbar pain.
3. **Bigger hint.** The dataset page describes the kidney illness as beginning with a sudden high fever together with pain in the lower back, and the bladder illness as a constant need to go with pain, usually without a high fever [S181]. Could two signs belong together, like the two switches of AND in Topic 3? For the bladder, could there be more than one way to a "yes"?
4. **A way forward.** Write your rule as a sentence first: "yes, if … and …, or if … and …". Each "and" becomes one hidden step neuron, and each "or" becomes the output neuron after it. A fever with one more sign needs two layers, because the first neuron must turn the temperature into yes or no. Then print the rows on which you and the expert disagree. Look at one such row, and ask which sign your sentence forgot.

**Why it adds to your profile.** You show that a network can be read and explained, and that you test every case and do not stop at a single score. This is the habit that health projects need.

---

## Project 2: The machine that must not stop

**The problem.** A milling machine fails for five different reasons, and an engineer has written the rules down. Can you build a network that follows the rules, and say in advance which failures it can never see?

**Domain:** manufacturing.

**Data.** AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, introduced in a paper by S. Matzka: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset. Licence: CC BY 4.0. [S183]

- **10,000** rows with no missing values. The data is **synthetic**: a program made it so that it looks like data from industry.
- Inputs: product type (L, M or H), air temperature and process temperature (kelvin), rotational speed (turns per minute, rpm), torque (the turning force, in Nm) and tool wear (minutes)
- Target: machine failure, 0 or 1. Further columns name the type of the failure.

The rules, as the page gives them [S183]:

| Failure | Rule |
|---|---|
| Heat | Process temperature minus air temperature is below **8.6 K**, and the speed is below **1,380 rpm** |
| Power | Power is below **3,500 W** or above **9,000 W** |
| Overstrain | Tool wear × torque is above **11,000** for type L, **12,000** for M and **13,000** for H |
| Tool wear | At a tool wear time chosen by chance between **200** and **240** minutes, the tool fails or is replaced |
| Random | A chance of **0.1%** in each process, whatever the values are |

```python
import numpy as np, pandas as pd
data = pd.read_csv("ai4i2020.csv")          # use the name of the file that you downloaded
print(data.shape)
print(list(data.columns))                   # copy the exact column names from here
print(data.head())
```

**What it proves:** turning written rules into layers, making useful inputs, meeting a rule that no network can copy, and reading results when failures are rare.

**Taught in:** Topic 2 (one-hot), Topic 3 (limits as biases), Topic 5 (the recycling project is a small version of this).

**Submit**

1. The code, with one hidden neuron for each question in the rules.
2. A drawing with all weights and biases, and the number of parameters.
3. For each type of failure: how many are in the data, how many your network finds, and how many it misses.
4. The number of false alarms, and the result of the simplest method: always say "no failure".
5. Half a page for a factory manager: which failures the network finds, which it cannot find and why, and what the word "synthetic" means for the promise you can make.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Inputs prepared | 15 | Type as one-hot, units of the power correct, no failure column used as an input |
| Heat, power and overstrain | 35 | Built from neurons, with the three limits of overstrain in **one** neuron if possible |
| Forward pass and structure | 15 | Matrix form, shapes shown, parameters counted |
| Results | 20 | Split by type of failure, false alarms and the simplest method included |
| What cannot be known | 15 | Tool wear and random failures explained correctly, limits stated plainly |

**Hint ladder**

1. **Study the data.** How many of the 10,000 rows are failures? What share would "always no failure" get right? Do some rows have more than one type of failure? The page says that the machine failure column is 1 whenever at least one type occurs [S183]. Check this, and compare your counts with the counts on the page. If they differ, trust the file and report it.
2. **Small hint.** Make a new column: process temperature minus air temperature. Look at it, and at the speed, only in the rows with a heat failure.
3. **Bigger hint.** Power is torque × speed, and overstrain is wear × torque. One neuron only adds. It never multiplies two inputs. Must the network do the multiplication, or may you hand it a ready column? Think about who chooses the features (Topic 1). For the power in watts, the speed must be in radians per second: rpm × 2π / 60.
4. **A way forward.** Take your list of questions, and give each its own step neuron: "difference below 8.6?" has the weight −1 and the bias 8.6. The second layer joins them: AND for heat, OR for power. For overstrain, feed in wear × torque with weight 1 and the three one-hot columns with weights −11,000, −12,000 and −13,000. Now the limit follows the type by itself. A last OR neuron gives the final answer. Then check each type of failure alone before you join them. If a few rows disagree, print them and see how close they lie to a limit. Rounded numbers in the file could be the reason.

**Why it adds to your profile.** Most people train a model on this dataset and report one accuracy. You can show **why** each failure is found, and say which part of the problem is pure chance. That is what an engineer asks first.

---

## Project 3: Which room is the phone in?

**The problem.** Satellite signals are weak inside buildings. A phone still hears the Wi-Fi of several senders, some strong and some faint. Can you tell from seven signal strengths in which of four rooms the phone is, with weights that you choose by looking at the data?

**Domain:** tech, finding positions inside buildings.

**Data.** Wireless Indoor Localization, by Rajen Bhatt, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/422/wireless+indoor+localization. Licence: CC BY 4.0. File: `wifi_localization.txt`. [S184]

- **2,000** measurements with no missing values
- Columns 1 to 7: the strength of seven Wi-Fi signals, measured with a smartphone in an office. The unit is dBm, and the values lie between −100 and 0. A number closer to 0 is a stronger signal: −40 is stronger than −70.
- Column 8: the room, 1 to 4, with **500** measurements for each room
- The dataset page does not name the columns. The unit, the rooms and the counts come from the documentation of an R package that contains the same data [S185].

```python
import numpy as np
data = np.loadtxt("wifi_localization.txt")
print(data.shape)                      # expect 2,000 rows, with seven signals and the room
signals, room = data[:, :7], data[:, 7].astype(int)
print(np.unique(room, return_counts=True))
print(signals[:3])
```

`np.unique(..., return_counts=True)` lists the different values and how often each occurs. If the file looks different from this description, trust the file and say so in your report.

Two more tools for this project, which the lessons did not show:

```python
order = np.random.default_rng(0).permutation(len(data))   # the row numbers in random order
work, test = order[:1000], order[1000:]                   # look only at the rows in work

import matplotlib.pyplot as plt
plt.scatter(signals[work, 0], signals[work, 1], c=room[work])   # signals 1 and 2, one colour for each room
plt.colorbar()
plt.show()
```

**What it proves:** reading data with your own eyes, scores and `argmax` for several classes, softmax, comparing a network with one layer and one with two, and honest testing.

**Taught in:** Topic 1 (test on examples kept aside), Topic 3 (many neurons at once), Topic 4 (softmax), Topic 5 (forward pass, width).

**Submit**

1. A table with the average strength of each signal in each room.
2. The code of a first network with **one** layer, and of a second network with a hidden layer.
3. For both, on the test half only: the share of right answers, and a 4 × 4 table that counts true room against answered room.
4. The two rooms that are mixed up most, with one sentence that explains it from the table of averages.
5. Half a page: which weights you chose and why, what would happen if one sender were moved, and what the test does not show.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Honest split | 15 | Rows mixed with a seed, half set aside **before** any weight is chosen, test half used once |
| Study of the data | 15 | Table of averages, and at least one picture or count that led to a decision |
| One-layer network | 20 | Weights explained, shapes shown, softmax used correctly |
| Two-layer network | 25 | Hidden neurons ask clear questions, and the change against one layer is measured |
| Results and errors | 25 | Table of mix-ups, comparison with guessing, limits stated |

**Hint ladder**

1. **Study the data.** Mix the rows, and put 1,000 aside for the test. In the other 1,000, find the average of each signal for each room. Which signal differs most between the rooms? Which hardly differs?
2. **Small hint.** Pick the two signals with the largest differences, and draw them as a scatter plot, one colour for each room. Which room stands alone?
3. **Bigger hint.** One signal may split the four rooms into two pairs, and another may split a pair. Could "signal A is above a limit" and "signal B is above a limit" together name a room, like the four bins of the recycling project?
4. **A way forward.** Take the limit that you would draw on your scatter plot, for example halfway between the averages of two rooms. Turn it into a step neuron: weight 1 for this signal, and minus the limit as the bias. Make three or four such neurons. In the second layer, give each room +1 for every answer that fits it and −1 for every answer that does not. The highest score wins. Compare this with your one-layer network. Change **one** limit at a time, always on the first half of the data, and write down what each change did.

**Why it adds to your profile.** You start from raw signals and end with a system that you can defend number by number. In an interview you can answer "why this weight?", which people with a trained network often cannot.

---

## Before you submit

- Does the code run from the top in a fresh session?
- Did you compare with the simplest method?
- Did you count both kinds of mistakes?
- Did you name the dataset, its author and its licence?
- Can you explain each number in your network to a friend?

A result that is not perfect, with a clear reason, earns more than a perfect score that nobody can explain.

## Sources

- [S181] Czerniak, Acute Inflammations, UCI
- [S182] Script by jkrijthe on GitHub that reads the same file
- [S183] AI4I 2020 Predictive Maintenance Dataset, UCI
- [S184] Bhatt, Wireless Indoor Localization, UCI
- [S185] Documentation of the dataset `wireless` in the R package QuadratiK

Links and notes are in `sources.md`.
