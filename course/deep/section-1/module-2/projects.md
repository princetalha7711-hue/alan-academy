# Module 2 projects: networks that you train yourself

Now the network finds its own weights. You may use NumPy only for the network: your own loss, your own backward pass, your own training loop. All three projects have the same hidden question: **how do you test so that the result is honest?** A wrong split of the data can make a poor network look perfect.

| Project | Domain | What the network must do |
|---|---|---|
| 1. The boat that was never tested | Ship building | Predict the resistance of a hull that the network has never seen |
| 2. How many people are in the room? | Buildings and energy | Count people from sensors, without a camera, on a day it has never seen |
| 3. A second look before the scan | Medicine | Flag people who may have gallstones, and judge a small dataset fairly |

The tutor gives you all three, in this order. The first changes your loss, the second has several classes of very different size, and the third is small and noisy.

**How these projects were chosen.** We searched for tutorials first, and rejected the usual ones: digits, flowers, ship passengers, house prices, heart disease. Tutorials for the first dataset and studies of the other two exist. We chose these three because of the test that we ask for, which is harder and more honest than mixing all rows.

**What we checked.** We opened the page of each dataset and confirmed its size, contents and licence on 27 December 2026. We did not open the data files themselves. Load the file first, print the shape and the first rows, and compare them with the description here. For this reason we also give you no score to reach. Your own simple method is the mark to beat.

**What you may use:** everything from Modules 1 and 2, above all `init_params`, `forward`, `backward`, `loss` and `train` from Topic 5, and the gradient check from Topic 4. pandas reads the files: `pip install pandas openpyxl`. An ordinary laptop is enough, because the datasets are small.

## Rules for all three projects

1. Split the data **before** you look for good settings.
2. Find means and standard deviations on the training part only.
3. Check your backward pass with measured slopes before you train for long.
4. Check that the network can memorise about 20 examples.
5. Choose settings on validation data. Use the test part once.
6. Save the weights **and** the scaling numbers, load them again, and show one prediction.

## How to use the hints

Try alone first. Open one step of the ladder only when you are stuck, and then go back to work.

1. **Study the data.** What is in it, and what could be found?
2. **Small hint.** Where to look.
3. **Bigger hint.** How two things may be connected.
4. **A way forward.** Begins with your own idea and shows the next move.

When you ask the tutor for help, bring your loss curve and the last thing you tried. The tutor starts from your idea.

---

## Project 1: The boat that was never tested

**The problem.** Before a sailing yacht is built, engineers want to know how strongly the water will hold it back. Tests with models cost time and money. Can a network learn from hulls that were tested, and predict a hull that was **not**?

**Domain:** ship building and engineering.

**Data.** Yacht Hydrodynamics, by J. Gerritsma, R. Onnink and A. Versluis, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics. Licence: CC BY 4.0. [S186]

- **308** experiments with **22** hull forms, with no missing values
- Six inputs. Five describe the hull: position of the centre of buoyancy, prismatic coefficient, length-displacement ratio, beam-draught ratio and length-beam ratio. The sixth is the Froude number, a measure of speed that takes the length of the boat into account.
- Target: the residuary resistance for each unit of weight. This is an amount, not a class.

```python
import numpy as np, pandas as pd
data = pd.read_csv("yacht_hydrodynamics.data", sep=r"\s+", header=None)    # use the name of your file
D = data.dropna().to_numpy(dtype=float)
print(D.shape)                               # expect 308 rows, 7 columns
X, y = D[:, :6], D[:, 6:]                    # y keeps two axes: (308, 1)
hulls, hull = np.unique(X[:, :5], axis=0, return_inverse=True)
hull = hull.reshape(-1)
print("hull forms:", len(hulls))
```

`np.unique(..., axis=0, return_inverse=True)` finds the different rows and gives each experiment the number of its hull. If you do not get 22, look at the rows and find out why.

**Why this split matters.** A software company offers a finished example for this data, and it divides the data row by row. Its own page says that independence between hulls was not shown [S187]. In such a split, the same hull can be in the training and in the test part at different speeds. The network then only fills a gap in a curve that it knows. You keep **whole hulls** apart, which is the question an engineer really has.

**What it proves:** changing a network from classes to amounts, mean squared error and its backward pass, a split by groups, and a strong simple comparison.

**Taught in:** Topic 1 (MSE, RMSE, outliers), Topic 2 (chain rule), Topic 4 (backward pass, gradient check), Topic 5 (loop, standardising, saving).

**Submit**

1. The code: loading, split by hull, gradient check, training, test, saving and loading.
2. Two numbers for the unknown hulls: RMSE and MAE.
3. The same two numbers for two simple methods: always the training mean, and the average of the training hulls at the same Froude number.
4. The loss curve for training and validation hulls, and one graph of true and predicted resistance against the Froude number for one test hull.
5. A second run with an ordinary mixed split by rows. How much better does it look, and why must you not trust it?
6. Half a page for a boat designer.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Split by hull | 20 | No hull in two parts, shown with a line of code |
| Network for amounts | 25 | Linear output, MSE, correct slopes with a gradient check |
| Training | 15 | Curve read correctly, settings chosen on validation hulls |
| Comparison | 20 | Both simple methods and the second split are included |
| Report | 20 | Clear for a designer, says where the errors are largest |

**Hint ladder**

1. **Study the data.** Draw the resistance against the Froude number for three hulls. What do the curves have in common? At which speeds do the hulls differ most?
2. **Small hint.** Look at the smallest and the largest target. MSE cares about large errors. Which experiments will rule the loss?
3. **Bigger hint.** In Topic 4 the slope at the output was "probability minus target". What is the slope of (ŷ − y)² at ŷ, and which other line of the backward pass changes? And if the target runs over a very wide range, what would its natural logarithm do to that range? Check first that all targets are above 0.
4. **A way forward.** Keep your `train` function, and change three places only. The output is `H @ W2 + b2`, without softmax. The loss is `((Y_hat - Y) ** 2).mean()`. The first line of the backward pass is `D2 = 2 * (Y_hat - Y) / len(Y)`. All other lines stay as they are. Standardise the target too, with the training numbers, and turn the predictions back before you work out RMSE. For the split, mix the 22 **hull numbers**, not the 308 rows, and take for example 14 hulls for training, 4 for validation and 4 for the test. If four test hulls seem few, repeat everything with other hulls and report all the results.

**Why it adds to your profile.** Splitting by group is a skill that many beginners lack. "I tested on hulls that the network had never seen, and compared with a simple curve" is a sentence that an engineer respects.

---

## Project 2: How many people are in the room?

**The problem.** An office wants to heat and light only the rooms that are in use, and nobody wants cameras. Can sensors for temperature, light, sound, CO₂ and movement tell how many people are there, on a day that the network has not seen?

**Domain:** buildings and energy.

**Data.** Room Occupancy Estimation, by Adarsh Pal Singh and Sachin Chaudhari, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation. Licence: CC BY 4.0. [S188]

- **10,129** rows with no missing values, one about every **30 seconds**, from a room of 6 m × 4.6 m
- Date, time, and sensor values: temperature (°C), light (lux) and sound (volts) from four sensor nodes, CO₂ and its slope from a fifth, and movement (0 or 1) from two more on the ceiling [S188] [S189]
- Target: the number of people, **0 to 3**, written down by hand

```python
import numpy as np, pandas as pd
data = pd.read_csv("Occupancy_Estimation.csv")       # use the name of your file
print(data.shape)
print(list(data.columns))
target = data["Room_Occupancy_Count"].to_numpy(dtype=int)
print(data.groupby("Date")["Room_Occupancy_Count"].value_counts())     # people counts for each date
X = data.drop(columns=["Date", "Time", "Room_Occupancy_Count"]).to_numpy(dtype=float)
```

The page speaks of four days. Count the dates in the file yourself.

**Why this split matters.** Two rows that are 30 seconds apart are almost twins. If you mix all rows, nearly every test row has a twin in the training part. Split by **date**, and compare the two results.

**What it proves:** a network for several classes, rare classes, a split over time, and a clear view of what a sensor really tells.

**Taught in:** Topic 1 (cross-entropy, weights for rare classes), Topic 3 (mini-batches), Topic 5 (everything else).

**Submit**

1. The code, with whole dates kept for validation and for the test.
2. A table that counts true number of people against predicted number, for the test date.
3. The share of right answers, next to the simplest method: always say "0 people". Also give the share of right answers for each number of people alone.
4. The loss curve, and the settings that you tried on the validation date.
5. The same network with a split by mixed rows, and your explanation of the difference.
6. Half a page for the owner of the building: what the system would get wrong, and what each kind of mistake costs. Is it worse to switch off the light on a quiet reader, or to heat an empty room?

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Split by date | 20 | Whole dates apart, scaling from the training dates only |
| Network and checks | 25 | First loss near ln 4, 20 examples memorised, gradient check shown |
| Rare classes | 20 | Results for each class, and at least one idea tried against rare classes |
| Comparison | 15 | "Always 0" and the mixed split are included |
| Report | 20 | Costs of mistakes, limits of one room and a few days |

**Hint ladder**

1. **Study the data.** Count the rows for 0, 1, 2 and 3 people on each date. Is there a date without any people? What would it be worth as a test?
2. **Small hint.** Draw the four light sensors over one day, with the number of people below them. What do you see at the moment when somebody comes in?
3. **Bigger hint.** Some sensors react at once, and others slowly. CO₂ still rises long after a person has entered. Which sensors can tell "somebody" from "nobody", and which could tell two people from three? And think of the lamp: does light mean a person, or only a habit of the people on these days?
4. **A way forward.** Take the dates on which people were present, and give one to validation and one to the test. Dates without people can go into training. Start with your Topic 5 network, 16 hidden neurons and a learning rate of 0.1. If the network almost always answers "0", return to your idea about the rare classes. One way is to multiply each row of `D2` by a weight, larger for rare classes, and to divide by the sum of the weights in place of `n`. Change your loss in the same way, so that the gradient check still agrees. Then leave out the light sensors and train again. What you lose tells you how much the network leaned on the lamp.

**Why it adds to your profile.** Sensor data over time appears in factories, shops and homes. You show that you know the trap of twin rows, and that you can talk about costs with a customer.

---

## Project 3: A second look before the scan

**The problem.** A scan can show gallstones, but not everybody can be scanned at once. Could simple measurements of the body and the blood tell a doctor who should be scanned first? The dataset is small, and that is what makes the project hard: can your network beat a single neuron at all, or does it only memorise?

**Domain:** medicine.

**Data.** Gallstone dataset, by Irfan Esen and others, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/1150/gallstone-1. Licence: CC BY 4.0. [S190]

- **319** people from a hospital clinic in Ankara, seen between June 2022 and June 2023, with no missing values. The page also gives the number 320 in one place, so count the rows.
- 38 inputs: age, sex, other illnesses, height, weight, body composition measured with a weak electric current, and blood values
- Target: Gallstone Status. **161** people have gallstones [S190], and 158 do not [S191].

:::warning Check the code of the target
On the dataset page, **0** means that gallstones are **present**, and 1 that they are absent [S190]. The paper about the same data says that 1 means present [S191]. Only one can be true for your file. Count the zeros and the ones before you do anything else. The value that occurs **161** times should mean "gallstones". The two counts are close, so look for a second sign too: the paper links gallstones with low vitamin D and high CRP, a blood value for inflammation [S191]. Compare the averages of both groups. If the two signs disagree, write this in your report.
:::

```python
import numpy as np, pandas as pd
data = pd.read_excel("dataset-uci.xlsx")             # use the name of your file
data.columns = data.columns.str.strip()
print(data.shape)
print(data["Gallstone Status"].value_counts())
print(data.describe().T[["min", "mean", "max"]])     # one line for each column
```

**What the paper reached.** The authors report **85.4%** right answers as their best result, with tree-based models, and with 30% of the data kept for testing [S191]. That is about 96 people, so one person is about 1%. Do not expect to copy this number, and do not search until you find it.

**What it proves:** careful reading of a dataset, work with few examples, stopping at the right epoch, and a fair comparison of a large and a small model.

**Taught in:** Topic 1 (binary cross-entropy, limits), Topic 4 (gradient check), Topic 5 (overfitting, three parts of the data).

**Submit**

1. The code, with your proof of what 0 and 1 mean.
2. Results of three methods on the same splits: the larger class always, one neuron with a sigmoid (or a softmax with two outputs and no hidden layer), and your network with a hidden layer.
3. All of this for **at least five different random splits**, with the average, the lowest and the highest result.
4. A loss curve in which one can see overfitting, and the epoch at which you would stop.
5. Missed cases and false alarms, for two different limits chosen on validation data.
6. Half a page for a doctor: what the result allows, and what it does not. Name the clinic, the size and the missing test in another hospital.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Reading the data | 15 | Target code proved, strange values looked for, inputs scaled correctly |
| Models and checks | 25 | Backward pass checked, network and single neuron trained in the same way |
| Several splits | 20 | Five or more, with the spread shown and no best run picked out |
| Overfitting | 15 | Seen, explained and handled |
| Report | 25 | Both kinds of mistakes, honest answer to "is the network worth it?" |

An honest "the single neuron was just as good" can earn full marks.

**Hint ladder**

1. **Study the data.** Which columns are yes or no, and which are amounts? For the amounts, compare the averages of the two groups, measured in standard deviations. Which five differ most?
2. **Small hint.** How many parameters does your network have with 38 inputs and 32 hidden neurons? How many people are in your training part?
3. **Bigger hint.** Look at both loss curves. Where does the validation loss turn? Could the size of the network, the number of epochs and the number of people be connected?
4. **A way forward.** Begin with the model that has no hidden layer, and write down its results for the five splits. Then add a hidden layer with only 4 neurons. Keep a copy of the weights from the epoch with the lowest validation loss: `best = [p.copy() for p in params]`. Give both models the same splits, and compare them split by split. If the difference is smaller than the jump from one split to the next, say that you cannot tell them apart. You could also keep only the columns that you found in step 1. Choose them on the **training** part of each split, never on all 319 people.

**Why it adds to your profile.** Health data is often small. Showing the spread over several splits, and proving the meaning of a label before training, is what a careful medical team looks for.

---

## Before you submit

- Does the code run from the top in a fresh session, with fixed seeds?
- Is the gradient check in the notebook, with its result?
- Did the test part play no role in any choice?
- Are the simple methods in the same table as the network?
- Did you name the dataset, its authors and its licence?

## Sources

- [S186] Gerritsma, Onnink and Versluis, Yacht Hydrodynamics, UCI
- [S187] Neural Designer, "Yacht hydrodynamics modeling"
- [S188] Singh and Chaudhari, Room Occupancy Estimation, UCI
- [S189] Mao, Yuan, Li, Wang, Yao and Kang, "Room Occupancy Prediction", arXiv:2312.14426, 2023
- [S190] Esen and others, Gallstone, UCI
- [S191] Esen and others, paper on gallstone disease and body measurements, 2024

Links and notes are in `sources.md`.
