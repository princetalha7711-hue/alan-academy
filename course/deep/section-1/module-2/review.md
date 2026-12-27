# Module 2: review

Date: 27 December 2026. Reviewer: a separate agent, not a person.

## What was checked

- All 5 lessons, `projects.md` and `papers.md` of Section 1, read from the first line to the last.
- All **495** questions: 375 topic and review questions, 60 in the module test, 60 in the Section 1 test. The builder ran the code questions again after the repairs. A text comparison also looked for repeats, with Module 1 included.
- All **22** pictures, seen as PNG and compared with the text around them.
- The numbers in the text against the printed output. The main hand-worked examples of Topics 1 to 4 were worked again in Python.
- 26 web calls. Pages were read through a tool that answers questions about a page, not word for word. Opened: S6, S189, S186 to S188, S190, S191, S193, S201, S203 and S252 (same chapter), S206, S207, S212, S214 to S217, S251, S255 to S259, S261.
- Marking guides: each project adds up to 100 points.

## Problems found and repaired

| Where | Problem | Repair |
|---|---|---|
| Topic 3, `SGDRegressor` | The table said that `eta0` works "as above". scikit-learn has a ½ in front of the squared error, so its steps are half as long. A test run confirmed it | Said in the table |
| Topic 5 test, equal starting weights | A "wrong" option (slopes of exactly zero) was true in the first step, because the slopes of a softmax add up to 0 | Question and option rewritten |
| Topic 4 review, stored input | Two answers could be defended: a sigmoid needs its output, not its input | Question now asks about any stored value |
| Topic 4, gradient check | The source divides by the larger slope, the lesson by the sum. The lesson only said "slightly different" | The difference is explained (our number is between half as large and equal), and the range between the limits is described |
| Topic 1, flat curve | Hard to follow before Topic 2 | One example with numbers added: 0.995 to 0.987 against 6.00 to 5.01. "Slope" is no longer needed there |
| Topic 5, overfitting picture | The validation loss starts below the training loss, and nobody said why | Explained by the wrong training labels. A run with the right labels confirmed it |
| Topics 4 and 5 | 6 questions repeated others in the module: one epoch, steps in an epoch, 1,000 / 64, first loss of 9.8, runs for a gradient check, whole-number weights | Replaced by 6 new ones |
| Project 3, gallstones | The dataset page says 0 = present, the paper says 1 = present. The student was not told how to decide | Rule added: the value that occurs 161 times should mean gallstones, with a second check on vitamin D and CRP |
| Source S189 | Authors missing | Mao, Yuan, Li, Wang, Yao and Kang, confirmed on arXiv |
| `papers.md`, paper 2 | "Related to XOR" was vague | Parity explained in one sentence |

**Topic 2:** no problem found. The rules, the worked slopes, the step-size run, the pictures and all 75 questions were checked. Its main source, S209, was not opened again.

## Still open

- The data files of the three projects were not opened. The meaning of 0 and 1 in the gallstone file is therefore not settled. The paper also gives numbers of women and men that do not add up to 319.
- Not opened again: S202, S208 to S211, S213, S218, S253, S254, S260, S262 to S267, S194. Settings of scikit-learn functions were partly checked in the installed package.
- Some questions in different topics still practise the same skill with other numbers, such as ln K for K classes.
- No real student has tried the module.

## Verdict

Ready for students, with the open points above.
