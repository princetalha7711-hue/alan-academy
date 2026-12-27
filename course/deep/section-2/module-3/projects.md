# Module 3 projects: PyTorch, and a result that means something

You no longer write the backward pass. PyTorch does it. So these projects ask for something harder: the right split, the right optimiser and rate, and above all the right **measure**. In each of them, a careless project reports a number that sounds excellent and means little.

| Project | Domain | What the network must do |
|---|---|---|
| 1. The chimney in two years' time | Energy and environment | Predict the nitrogen oxides from a gas turbine, in years that come after the training |
| 2. Three facts about a patient | Medicine | Say who is at risk after sepsis, knowing only age, sex and episode number, and test it in another country |
| 3. The company that may fail | Finance | Find the few companies that will go bankrupt, and choose the threshold from costs |

The tutor gives you all three, in this order. The first predicts an amount and is about time. The second has many rows, but very little information in each. The third has gaps, wild values and rare positives.

**How these projects were chosen.** We left out datasets that many courses use, such as heart disease, credit card fraud and customer churn. Then we searched for tutorials. One candidate, a set of telescope signals, was dropped because worked solutions are easy to find. For the three below we found mostly research papers, and for the third also some student projects. What makes your work different is the test that we ask for: later years, another country, and a threshold with a price.

**What we checked.** We opened the page of each dataset and confirmed its size, contents and licence on 27 December 2026. We did not open the data files themselves. Load the file first, print the shape and the first rows, and compare them with the description here. If they differ, trust the file and say so in your report. For the same reason we give you no score to reach. Your own simple method is the mark to beat.

**What you may use:** everything from Modules 1 to 3: PyTorch, your training script from Topic 3, the optimisers and schedules of Topics 4 and 5, and the measures of Topic 6. pandas reads the files: `pip install pandas`. An ordinary laptop is enough. You do not need a graphics card.

## Rules for all three projects

1. Split before you look for good settings, and say in one sentence why this split copies the real use.
2. Find means, standard deviations and fillings for gaps on the training part only.
3. Let the network memorise 20 rows before you train for long.
4. Give each optimiser that you compare its own search for a learning rate, with the same number of tries.
5. Choose settings **and** the threshold on validation data. Use the test part once.
6. Save one file with the weights, the sizes and the numbers for normalising. Load it in a fresh session and show one prediction.

## How to use the hints

In this section the tutor gives directions and asks questions, but no solutions. Try alone first. Open one step of the ladder only when you are stuck, and then go back to work.

1. **Study the data.** What is in it, and what could be found?
2. **Small hint.** Where to look.
3. **Bigger hint.** How two things may be connected.
4. **A way forward.** Begins with your own idea and asks the next question.

When you ask the tutor for help, bring your loss curves, your table of results and the last thing you tried.

---

## Project 1: The chimney in two years' time

**The problem.** A power plant burns gas and must watch the nitrogen oxides (NOx) that leave its chimney. Sensors for the exhaust gas can fail or drift. Can a network work out the NOx from the other sensors of the turbine, and does it still work years after it was trained?

**Domain:** energy and environment.

**Data.** Gas Turbine CO and NOx Emission Data Set, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set. Licence: CC BY 4.0. [S381]

- **36,733** rows, each for one hour, from a gas turbine in the north-west of Turkey, with no missing values
- Five files, one for each year: `gt_2011.csv` to `gt_2015.csv`. The rows stand in the order of time, but the dates themselves are not given.
- Nine inputs about the air and the machine: outside temperature, pressure and humidity (AT, AP, AH), and six values of the turbine (AFDP, GTEP, TIT, TAT, TEY, CDP)
- Two measured gases: CO and NOx, both in mg/m³. NOx lies between about 26 and 120, with a mean of about 65. **Your target is NOx.**
- The page asks for this test: train and choose on 2011 to 2013, and test on 2014 and 2015 [S381].

```python
import pandas as pd
years = {y: pd.read_csv(f"gt_{y}.csv") for y in range(2011, 2016)}
for y, t in years.items():
    print(y, t.shape, "mean NOx:", round(t["NOX"].mean(), 1))      # copy the exact column name from the file
print(list(years[2011].columns))
```

**Why this split matters.** Two neighbouring hours are nearly equal. If you mix all the rows, almost every test hour has a neighbour in the training part. The network then fills gaps in days that it knows. A power plant needs an answer for next year.

**What it proves:** a data loader for real tables, a network for amounts in PyTorch, a schedule with a reason, and a test on the future.

**Taught in:** Topic 2 (loaders, normalising, splits by time), Topic 3 (script, saving), Topic 4 (fair comparison of optimisers), Topic 5 (schedules, range test), Topic 6 (threshold, recall), and Module 2, Topic 1 (MSE, RMSE, MAE).

**Submit**

1. The code: loading, split by year, training, one saved file, and a test that loads this file.
2. RMSE and MAE for each test year **separately**, next to two simple methods: always the training mean, and one single linear layer.
3. A comparison of two optimisers, each with its own search for a rate, and of a constant rate with one schedule. At least three seeds for each.
4. A second run with an ordinary mixed split. How much better does it look?
5. An alarm: call an hour "high" if the true NOx is above a limit that you choose from the training years. Give precision and recall of the network's alarm in the test years.
6. Half a page for the manager of the plant.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Split and preparation | 20 | Years kept apart, validation inside 2011 to 2013, no numbers from the test years used, CO not used as an input without a reason |
| Network and script | 15 | Shapes right, linear output, one file that can be loaded and used |
| Optimiser and schedule | 25 | Each method has its own rate, several seeds, the choice is explained from the curves |
| Results | 25 | Both simple methods, each test year alone, mixed split compared, alarm measured |
| Report | 15 | Clear for a manager, says when the network should be trained again |

**Hint ladder**

1. **Study the data.** Print the mean and the spread of every column for every year. Which columns change from year to year? Does the target change as well?
2. **Small hint.** Look at your errors in 2014 and in 2015 as a graph over the row number. Is the network wrong here and there, or is it wrong in one direction for weeks?
3. **Bigger hint.** You need validation data inside 2011 to 2013. If you take random hours from these years, will the validation error tell you anything about 2014? Which other part of these three years could play the role of "the future"?
4. **A way forward.** Say first which split you have now and what its validation error promised. Compare this with the first test year. If the two are far apart, ask: has the relation between inputs and NOx changed, or have only the inputs moved to values that the network never saw? How could you find out which of the two it is, with the training years alone?

**Why it adds to your profile.** Many people can fit a curve. Few can show how fast a model goes out of date, and say when it needs new training. That is a daily question in industry.

---

## Project 2: Three facts about a patient

**The problem.** Sepsis is a dangerous reaction of the body to an infection. A hospital knows three things about each patient at once: age, sex, and whether this is the first sepsis episode or a later one. How much do these three facts tell about the risk of dying? And does the answer hold in another country?

**Domain:** medicine.

**Data.** Sepsis Survival Minimal Clinical Records, by Davide Chicco and Giuseppe Jurman, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/827/sepsis+survival+minimal+clinical+records. Licence: CC BY 4.0. [S382] The authors describe the data in a free paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC7555553 [S383].

| File | Where from | Rows | Died |
|---|---|---|---|
| Primary cohort | Norway, 2011 and 2012 | 110,204 | 8,105 (7.35%) |
| Study cohort | Norway, a part of the primary cohort | 19,051 | 3,606 (18.93%) |
| Validation cohort | South Korea | 137 | 24 (17.52%) |

A **cohort** is a group of patients who are studied together. The rows and countries come from the page [S382], and the numbers of deaths from the paper [S383].

- Inputs: `age_years`, `sex_0male_1female`, and `episode_number` (1 to 5)
- Target: `hospital_outcome_1alive_0dead`. Read this name twice. **1 means alive.**
- No missing values. There is no column that names the patient, although the 110,204 stays belong to 84,811 people [S382].
- The page says "9,351 days" in one place and about 9 days in another [S382]. The paper explains it: the mean stay was 9.351 days [S383].

```python
import pandas as pd
norway = pd.read_csv("s41598-020-73558-3_sepsis_survival_primary_cohort.csv")
korea = pd.read_csv("s41598-020-73558-3_sepsis_survival_validation_cohort.csv")
print(norway.shape, korea.shape)
print(list(norway.columns))
print(norway.iloc[:, -1].value_counts())       # how many ones and zeros has the target?
```

**What it proves:** training on 100,000 rows with loaders, honest measures for rare cases, a test on patients from elsewhere, and the courage to report a weak result.

**Taught in:** Topic 2 (batches, three sets), Topic 3 (loop, saving), Topic 5 (steps and epochs), and Topic 6 (precision, recall, ROC and precision-recall curves, costs).

**Submit**

1. The code, with "died" as the positive class.
2. A simple method without a network: the share of deaths in each age group of the training data, used as a score.
3. For both methods on the Norwegian test part: ROC curve with AUC, precision-recall curve with average precision, and the baseline of each curve.
4. One threshold, chosen on validation data from costs that you state and explain. Give the confusion matrix at this threshold.
5. The same measures on the South Korean patients, with the number of deaths written next to every percentage.
6. One page for a doctor: what the three facts can tell, what they cannot, and why nobody should use this network for a real patient.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Preparation | 15 | Positive class right, no patient of the test in the training as far as the data allows, and the limit of this stated |
| Training | 20 | Loader, sensible number of steps, first loss checked, curves shown and read |
| Measures | 30 | Both curves with their baselines, confusion matrix, no accuracy without its comparison |
| Simple method and test abroad | 20 | Same measures for both methods, small number of deaths taken seriously |
| Report | 15 | Honest about a weak result, clear for a doctor |

**Hint ladder**

1. **Study the data.** Draw the share of deaths against age. How many **different** rows exist, if you leave out the target? What does this say about the largest accuracy that any method could reach?
2. **Small hint.** What does a program score that says "alive" every time? Write this number at the top of your notes, together with the share of deaths. Which of your measures can beat the first number without learning anything?
3. **Bigger hint.** The paper reports an area under the precision-recall curve of 0.966 on the primary cohort, and there the *survivors* are the positive class [S383]. What is the baseline of that curve? What happens to baseline and result if you turn the classes round?
4. **A way forward.** Start with your own two curves. If the network and the simple age table lie close together, ask what the network could know that the table does not. Which combinations of the three facts would show it? Then look at your plan for the test. The study cohort is a part of the primary cohort. What follows for the question which file may be used for training and which for testing?

**Why it adds to your profile.** A program that says "alive" for everyone is right for about 93% of the Norwegian stays and finds nobody who is at risk. You can show why such a number is empty, and you have tested your work on patients from another country.

---

## Project 3: The company that may fail

**The problem.** A bank lends money to companies. Some of them will go bankrupt within a year. Can a network find them early from the numbers in their yearly reports, and is it worth the good customers whom it warns against by mistake?

**Domain:** finance.

**Data.** Polish Companies Bankruptcy, by Sebastian Tomczak, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data. Licence: CC BY 4.0. [S384]

| File | The label tells whether the company was bankrupt after | Rows | Bankrupt |
|---|---|---|---|
| `1year.arff` | 5 years | 7,027 | 271 |
| `2year.arff` | 4 years | 10,173 | 400 |
| `3year.arff` | 3 years | 10,503 | 495 |
| `4year.arff` | 2 years | 9,792 | 515 |
| `5year.arff` | 1 year | 5,910 | 410 |

- **64** financial ratios for each company, such as net profit divided by total assets, or sales divided by inventory. A **ratio** is one amount divided by another.
- The bankrupt companies were studied from 2000 to 2012, and the others from 2007 to 2013. The two groups come partly from different years, so ask in your report what this may do to the result.
- There **are** missing values
- The names of the files are easy to misread: `5year.arff` is the one with the **shortest** look ahead. Start with it.

```python
import pandas as pd
from scipy.io import arff
rows, info = arff.loadarff("5year.arff")
table = pd.DataFrame(rows)
print(table.shape)
label = table.iloc[:, -1].astype(str).str.contains("1").astype(int)       # the file stores the class as text
print("bankrupt:", label.sum())
print(table.iloc[:, :-1].isna().mean().sort_values(ascending=False).head())      # largest share of gaps
```

SciPy comes with scikit-learn. `isna().mean()` gives the share of missing values in each column.

**What it proves:** cleaning a difficult table without leaking, rare positives, a comparison of optimisers that is fair, and a threshold with a reason in money.

**Taught in:** Topic 2 (stratified split, normalising, limiting values with `clamp`), Topic 3 (weights in the loss, script), Topic 4 (optimisers), Topic 5 (range test), and Topic 6 (cost, precision-recall curve).

**Submit**

1. The code. Every number that is used for filling gaps or for scaling comes from the training part.
2. A table of the gaps, and one paragraph on what you did with them and why.
3. A cost for a missed bankruptcy and a cost for a wrong warning, with your reasons. The threshold that follows from them, and the threshold with the lowest cost on the validation data.
4. On the test part: confusion matrix, precision, recall, average precision, total cost. The same for two simple methods: never warn, and one single linear layer with a sigmoid.
5. The same network design, trained and tested on `1year.arff`. How much harder is it to look five years ahead?
6. Half a page for the head of the loans department.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Cleaning without leaks | 25 | Split first, stratified, gaps and extreme values treated with training numbers and explained |
| Training | 20 | 20 rows memorised as a check, rate found by a test and not guessed, several seeds |
| Threshold from costs | 20 | Costs explained, chosen on validation data, compared with 0.5 |
| Results | 20 | Both simple methods, both files, number of bankruptcies in the test part stated |
| Report | 15 | Says what a wrong warning does to a healthy company, and what the data cannot show |

**Hint ladder**

1. **Study the data.** Which columns have the most gaps? Compare the median (the middle value) with the largest value in ten columns. What would a mean and a standard deviation look like in such a column?
2. **Small hint.** Look at the share of gaps among bankrupt companies and among the others, column by column. Is a gap only a hole, or could it be information?
3. **Bigger hint.** Your loss may turn into `nan`, or a few companies may produce huge inputs. Topic 2 showed how to limit values, and the script of Topic 3 uses it. At which moment must it happen, before or after normalising, and what does your choice do to the standard deviation?
4. **A way forward.** Take the threshold that you use now, and list the bankrupt companies that it misses in the validation part. Do they look healthy in their numbers, or were their values filled in or cut off by your own cleaning? Decide which of the two it is before you change the network. Then ask whether a weight for the rare class in the loss and a lower threshold do the same job. Which experiment on the validation data would tell you?

**Why it adds to your profile.** You begin with a table as untidy as those in real companies, and you end with a decision in money. Banks must be able to explain such decisions, and you can.

---

## Before you submit

- Does the script run from the top, and does a second script load your file and make one prediction?
- Is there a simple method next to every result?
- Is the number of positive cases in the test written beside each percentage?
- Did each optimiser get its own rate, and did you use several seeds?
- Was the threshold chosen without looking at the test part?
- Did you name the dataset, its author and its licence?

A modest result with a test that can be trusted earns more than a splendid one that cannot be repeated.

## Sources

- [S381] Gas Turbine CO and NOx Emission Data Set, UCI, 2019
- [S382] Chicco and Jurman, Sepsis Survival Minimal Clinical Records, UCI
- [S383] Chicco and Jurman, "Survival prediction of patients with sepsis from age, sex, and septic episode number alone", 2020
- [S384] Tomczak, Polish Companies Bankruptcy, UCI, 2016

Links and notes are in `sources.md`.
