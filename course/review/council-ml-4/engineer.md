# Council, ML Level 4: senior engineer, then hiring manager

**Checked:** all lessons, projects and reference solutions; kmeans questions partly read, others skimmed; lesson code blocks not rerun. I ran the reference solutions on simulated data, plus wine and digits from scikit-learn. Runs are few: read counts as indications.

## Role 1: senior engineer. 85/100. YES, after the one MUST

**What the projects did**

| Project | Test | Result |
|---|---|---|
| kmeans | wine, k = 3 | ARI 0.90 with the true classes; "Worth testing" |
| kmeans | tables without groups | false "Worth testing": 2 of 40 normal, 12 of 40 gamma |
| cluster | 600 accidents on 12 equal streets, 2 real hotspots | both found in 6 of 6 runs, no false place; top-2 100 m grid cells found both in 4 of 6 |
| cluster | two streets with 6 times the traffic | 3 to 6 false places a run |
| maps | digits, t-SNE | 68% kept, PCA 27%, shuffled 28% |
| maps | pure noise | 36%, shuffled 37%, still "use it for near neighbours only" |
| anomaly | 80 pumps, 8 faults, no day cycle | 8 of 8; mean and sd per pump also 8 of 8 |
| anomaly | same, with a day cycle | see MUST |
| recommend | stable tastes | beats both popular lists |
| recommend | new books arriving | beats all-time list, not the recent one, as the brief warns |

**Strongest points**
1. Baselines and chance comparisons are routine: clouds, random points, shuffled columns, recent best-sellers.
2. The recommender's time split and two-baseline rule are right.
3. Operations are taught: `predict` instead of refitting, drift, events instead of readings, alarm budgets, memory limits.

**Problems**

1. **MUST. ml-anomaly, project, steps 2 to 4.** The lesson teaches "Normal depends on the situation", but `learn` has one median and spread per pump, and the brief never says to use the hour there. A day/night cycle inflates the MAD, so real faults stay under the limit.
   - Limit 6, faults of 9 sd, five runs: with a cycle of 3 sd the project found 0.4 of 8 pumps on average; with 4 sd, 0 of 8.
   - The ranking was still perfect. Only the limit fails, and the empty list looks like "all healthy".
   - *Change:* no new function is needed. Add to step 2: "If a sensor follows the day, pass `pump + day/night` as the name to `learn` and `strange`, and the plain pump name to `events`." This found 8 of 8 in every cycle I tried. Add one test with a day cycle, and say that an empty list needs a check with planted faults.

2. **COULD (strong). ml-cluster, project, warning box:** "With it, the report named no false place in 12 tests." This holds for equal traffic only. With `road` rows repeated by traffic, false places vanished, but `eps=50, min_samples=5` then found 0 of 2 real hotspots in all six runs, because chance groups chain along busy streets. `eps=25, min_samples=8` found both every time, with one false place in six runs. *Change:* state the equal-traffic condition, suggest repeating road positions by traffic, and tell students to shrink `eps` if the random groups become large.

3. **COULD. ml-maps, project, step 6.** The checker recommends a map of pure noise. The brief admits this, but leaves the shuffle test outside the tool. *Change:* optional argument `shuffled=None` (share kept by the shuffled map); if `near` is not clearly above it, return "no more than unrelated columns show".

4. **COULD. ml-kmeans, project, closing note.** It warns about evenly spread and whole-number columns, not moderately skewed ones. Gamma columns gave 12 false results of 40. *Change:* add "and skewed columns, also after the logarithm".

5. **COULD. ml-recommend, project.** `shrink` has no selection step, so students will tune it on `truth`. *Change:* "Choose `shrink` with an earlier `day`, then use the last period once."

6. **COULD. ml-recommend, `recommend`.** The reference recalculates `popular(past)` for every reader: 0.026 s each with 35,000 loans, about 1.8 minutes for 4,000 readers. *Change:* one sentence on calculating it once.

## Role 2: hiring manager. 80/100. YES

**Would I interview this student?** On `librarylist` or `hotspots`: yes. On `shopgroups` or `mapchecker` alone: probably not. `pumpalarms`: yes, once the day cycle is handled.

**Strongest points**
1. The verdict functions can say "keep the simple rule".
2. The interview answers are short and correct, and cover what I ask.
3. Each project ends in a decision for a named user, not in a score.

**Problems**

1. **COULD (strong). All projects.** Every signature, threshold and output sentence is fixed, so all graduates submit nearly the same code. I cannot see judgement. *Change:* leave one choice open in each project (k, `eps`, alarm limit, `shrink`) and ask for three sentences defending it with a small table.

2. **COULD. ml-anomaly, `events`.** The lesson says "Give a reason", yet an event holds no sensor name. *Change:* add a `"sensor"` key.

3. **COULD. ml-anomaly, `verdict`.** "About 40 more may be missed" has no interval, although the lesson says of its own interval "Report it". *Change:* add the Wilson range.

4. **COULD. ml-recommend, factors.** Matrix factorisation is taught by hand, but no library for implicit data is named. *Change:* one sentence naming one, marked "not in this browser".
