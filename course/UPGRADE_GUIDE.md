# Bringing an existing lesson to the full standard

For the Data Science lessons (22) and Python Foundations (27), which were written before the present standard. The standard itself is `course/WRITING_GUIDE.md`: read it first, then the model lessons `course/lessons/ml-fit/` and `ml-tree/`, then every file of the lesson that you upgrade.

**Upgrade, do not rewrite.** Keep what is right and clear. Students have saved progress, so never change: the slug, the topic ids in `subs`, the section ids, the drill ids, the project id, or the names of the project's functions.

For each lesson:

1. **Check what is there.** Run every example. Is every statement true, does every number match the output, is every word explained before it is used, is the example really showing what the text claims? List the faults and repair them.
2. **Add depth where it is thin.** Aim for about 6,500 words by `check.py` (Python lessons for complete beginners: 4,500 to 6,000, short pages). New pages teach something: why it works, a worked example by hand, what each setting does with real output, how it fails, how to choose between two ways. No padding, and nothing that another lesson teaches.
3. **Definitions.** Every technical word of the lesson has a `!def` that a student could write in an exam.
4. **Boxes.** One `!key` at the end of each topic, a `!formula` for each central formula, 2 to 4 `!warn` where the trap happens, 3 to 5 `!real` from different fields (health, money, shops, transport, farming, public services). No invented company stories.
5. **Examples.** At least three for each topic, simple to realistic. For a function that matters: its main settings, their defaults, and what changes.
6. **Exam practice** (4 short and 2 long `?write`) and **Sources and further reading** (4 to 7 opened sources and, from level 2 on, one research paper that fits), as the writing guide says. At most 10 web calls for a lesson. Evidence goes to `course/review/sources/<slug>.md`.
7. **Questions.** 6 or more multiple-choice and 4 coding templates for each topic; no repeats; the length of an option gives no clue; one template for each topic asks what is wrong with a short program or result.
8. **Project.** Test it with awkward data: a missing value, a constant column, a rare case, large numbers, an empty group. Every rule that is tested is in the text. Keep the old functions working for students who have started.
9. **Real data.** In the project section, after the rules, add one page "Do it with real data": one public data set with link, licence, size and columns (open its page; no data set that another lesson uses; see the list below), a question somebody would care about, and what to write at the end. Leave out the usual ones (Titanic, Iris, house prices, tips, penguins).
10. `meta.json`: true study time and counts. `packages` complete.

Limits, checks and the report are those of the writing guide. Work on one lesson at a time, until `python shared/check.py <slug> show` and `node course/shared/pyodide_check.mjs <slug>` are clean.

## Real data sets already used
Add a line when you use one: slug, data set, link, licence.
