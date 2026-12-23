export default {
  'ds-1-1': {
    minutes: 45,
    objectives: [
      'Describe the seven stages of a real data science project, from question to monitored decision',
      'Turn a vague stakeholder request into a precise, measurable question tied to a decision',
      'Compute a rate, a difference and a simple business impact by hand and in pandas',
      'Explain why a difference between two groups is not automatically a cause, and when an experiment is needed',
      'Tell apart the work of a data analyst, a data scientist and an ML engineer',
    ],
    prerequisites: [],
    sections: [
      { h: 'A question worth answering', md: `Imagine you have just joined a group of outpatient clinics as their first data analyst. On your second day the operations director stops by your desk. "One in five patients does not turn up for their appointment," she says. "Each empty slot costs us money and pushes other patients further down the waiting list. Some clinics started sending text reminders last year. Do they work? Should we roll them out everywhere?"

That short conversation contains everything this course is about. There is a **decision** waiting to be made (roll out reminders or not). There is a **question** that, if answered well, informs the decision (do reminders reduce missed appointments, and by how much?). There is **data** somewhere: the booking system knows who was booked, who was sent a text and who attended. And there is a **person** who needs an answer she can trust and act on, probably within a few weeks, not a few years.

Data science is the craft of getting from that conversation to a good decision using data. It is not mainly about clever algorithms. Most of the value, and most of the risk, sits in the steps around the algorithm: asking the right question, finding and cleaning the right data, checking that a pattern is real, and explaining the result honestly to someone who will spend money because of it.

This lesson walks the whole path once, end to end, using the clinic question. Every later lesson in this track zooms in on one stage of the path. By the end you will have done a small but complete analysis yourself, in Python, and you will know which questions to ask before you write a single line of code.

You do not need any background beyond school arithmetic. If you have used a spreadsheet, you already understand most of the ideas; Python simply lets you do them at scale, repeatably, and without copying formulas down ten thousand rows.`,
      },

      { h: 'The workflow, end to end', md: `Experienced analysts and data scientists follow roughly the same loop, whatever the industry. Different companies draw it with different boxes, but the stages below appear in almost every version.

1. **Ask.** Agree what decision is being made, what question informs it, and how the answer will be measured.
2. **Get the data.** Find where the relevant facts are recorded, get access, and pull them out (often with SQL from a database).
3. **Clean and prepare.** Fix types, remove duplicates, handle missing values, join tables, and check the data means what you think it means.
4. **Explore.** Summarise and plot. Look at distributions, outliers and simple comparisons. Most surprises appear here.
5. **Analyse or model.** Compare groups, estimate effects, run an experiment, or build a predictive model if the question needs one.
6. **Communicate.** Present the answer, its uncertainty and its limits in the language of the decision, not the language of statistics.
7. **Decide and monitor.** The stakeholder acts; you check afterwards whether the expected effect really happened.

The arrow from the last stage back to the first is the most important part of the figure. Monitoring almost always raises a new question ("reminders helped in city clinics but not rural ones, why?"), and the loop starts again. Real projects also jump backwards constantly: exploration reveals that a column is unreliable, so you return to cleaning; the stakeholder sees a first chart and realises the question was slightly wrong, so you return to asking.

A useful rule of thumb many practitioners repeat is that preparing data takes far more time than modelling it. Whatever the exact share in your job, plan for it. A project plan that allocates one day to "get data" and three weeks to "build model" is usually upside down.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="dsa1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><rect x="30" y="40" width="120" height="44" rx="8" fill="var(--fig-accent)" fill-opacity="0.25"/><text x="90" y="60" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">1 Ask</text><text x="90" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">decision + metric</text><rect x="260" y="40" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="320" y="60" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">2 Get data</text><text x="320" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">SQL, files, APIs</text><rect x="490" y="40" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="550" y="60" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">3 Clean</text><text x="550" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">types, joins, gaps</text><rect x="490" y="200" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="550" y="220" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">4 Explore</text><text x="550" y="236" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">summaries, plots</text><rect x="340" y="200" width="120" height="44" rx="8" fill="var(--fig-soft)"/><text x="400" y="220" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">5 Analyse</text><text x="400" y="236" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">compare, model</text><rect x="185" y="200" width="125" height="44" rx="8" fill="var(--fig-soft)"/><text x="247" y="220" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">6 Communicate</text><text x="247" y="236" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">answer + uncertainty</text><rect x="30" y="200" width="125" height="44" rx="8" fill="var(--fig-accent-2)" fill-opacity="0.25"/><text x="92" y="220" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">7 Decide</text><text x="92" y="236" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">act, then monitor</text><path d="M150 62L258 62" marker-end="url(#dsa1)"/><path d="M380 62L488 62" marker-end="url(#dsa1)"/><path d="M550 84L550 198" marker-end="url(#dsa1)"/><path d="M490 222L462 222" marker-end="url(#dsa1)"/><path d="M340 222L312 222" marker-end="url(#dsa1)"/><path d="M185 222L157 222" marker-end="url(#dsa1)"/><path d="M90 200L90 86" marker-end="url(#dsa1)" stroke-dasharray="5 4"/><text x="100" y="146" fill="currentColor" stroke="none" font-size="11">new questions</text><path d="M480 196C440 150 400 120 380 86" marker-end="url(#dsa1)" stroke-dasharray="3 4" stroke-opacity="0.6"/><text x="420" y="140" fill="currentColor" stroke="none" font-size="11" fill-opacity="0.8">go back when</text><text x="420" y="154" fill="currentColor" stroke="none" font-size="11" fill-opacity="0.8">data surprises you</text></svg>', caption: 'The data science loop. Solid arrows are the main path; dashed arrows show the two most common returns: from exploration back to data work, and from the decision back to a new question.' },
        check: { q: 'You are two days into exploring the clinic data and notice that one clinic records every cancelled appointment as "attended". What is the right next move?', options: ['Carry on to modelling, since one clinic out of many will barely move the averages', 'Go back to cleaning, fix or exclude that clinic, and note it in the report', 'Delete all cancelled appointments from every clinic so the data is consistent', 'Report the problem to IT and pause all analysis until they fix the source system'], answer: 1, why: 'The loop is not one-way. A data-meaning problem found during exploration sends you back to cleaning, and the decision you make about it belongs in the final report so readers know what was done.' } },

      { h: 'Ask: from a vague request to a precise question', md: `"Do reminders work?" is a good start but not yet a question you can answer with data. Before touching any data, write down four things, ideally in one short paragraph the stakeholder agrees to.

**The decision.** What will someone do differently depending on the answer? Here: send SMS reminders for every appointment in all clinics, or not. If no decision depends on the answer, the analysis is probably a curiosity, and you should say so politely.

**The metric.** How exactly will "works" be measured? The natural choice is the **no-show rate**:

no-show rate = (number of booked appointments the patient did not attend) ÷ (number of booked appointments)

Every word in that definition hides a choice. Does a patient who cancels two hours before count as a no-show? Does an appointment the clinic itself cancelled count in the denominator? Does a patient who arrives forty minutes late count as attended? Two analysts who answer these differently will report different rates from the same database and both will be "right". Agree the definition once, write it down, and use it everywhere. This written definition is often called a **metric definition** or data dictionary entry, and in larger companies it lives in a shared catalogue.

**The population and period.** Which appointments? Adult outpatient appointments booked in the last twelve months, say, excluding telephone consultations.

**What counts as a useful effect.** Text messages cost money and staff time. A reduction of 0.1 percentage points might be real but not worth it. Asking "how big would the effect need to be for you to roll this out?" before you see the results protects everyone from moving the goalposts later.

The finished question might read: "Among adult in-person outpatient appointments in the last twelve months, by how many percentage points is the no-show rate lower when an SMS reminder is sent 48 hours before, and is the saving larger than the cost of the messages?"

That sentence is longer than the original, and every extra word removes an argument you would otherwise have at the end of the project.`,
        check: { q: 'Which is the best-formed analytical question?', options: ['Analyse all of our customer data from every channel and report the most important insights you find for the board', 'Why are customers unhappy with us, and what should the company change about its products and service first?', 'Among 2025 joiners, what share cancelled within 90 days, and is it higher when the first order was late?', 'Build an AI model that predicts customer churn so we can reduce it across the whole business next year'], answer: 2, why: 'It names the population (joined in 2025), the metric (share cancelling within 90 days) and a specific comparison. The others name no metric, no population and no decision.' } },

      { h: 'Get and clean: knowing what a row means', md: `Data rarely arrives in one tidy table. For the clinic question you might need three sources: the **appointments** table from the booking system (one row per booked appointment), the **messages** log from the SMS provider (one row per message sent), and the **clinics** table (one row per clinic, with region and size).

The single most useful habit at this stage is to state the **grain** of every table: what one row represents. "One row per appointment" and "one row per patient" sound similar, but if you join messages (one row per message) onto appointments and some appointments received two reminders, those appointments now appear twice, and your no-show rate is silently wrong. Before and after every join, count the rows and check the count makes sense.

Typical cleaning checks, which you will practise properly in lesson ds-1-3:

- **Types.** Dates stored as text, numbers stored with currency symbols, "Yes"/"Y"/"1" all meaning the same thing.
- **Duplicates.** The same appointment exported twice after a system migration.
- **Missing values.** No attendance status recorded for some rows. Are these mostly from one clinic? Missingness that clusters is information, not noise.
- **Impossible values.** Ages of 212, appointment dates in 1900, negative waiting times.
- **Meaning.** Talk to someone who uses the system. Ask: when is this field filled in, and by whom? Many data errors are not typos but misunderstandings about what a field records.

A second important habit is to check whether the data could have been affected by the very thing you are studying. Suppose the SMS log only keeps messages for patients who gave a mobile number. Then "no reminder" mixes two groups: patients whose clinic did not send reminders, and patients with no mobile number on file. Those groups may behave very differently.

Keep a short **analysis log** as you go: what you excluded, why, and how many rows each step removed. It takes five minutes a day and saves hours when someone asks "why does your number differ from the finance report?"`,
        check: { q: 'Appointments has 10,000 rows (one per appointment). After joining the SMS log, the result has 10,600 rows. What is the most likely explanation?', options: ['The join created 600 new appointments that were missing from the original table', 'Some appointments got more than one message, so the join repeated them', 'The SMS log has missing values, and each missing value adds an extra row', 'Pandas rounds row counts after a merge, so the number shown is approximate'], answer: 1, why: 'A join repeats a row once for each match. If 600 appointments matched two messages, the row count grows by 600. Aggregate the log to one row per appointment before joining.' } },

      { h: 'A worked example by hand', md: `Suppose the cleaned data for last year contain 400 appointments at two pilot clinics: 200 where an SMS reminder was sent and 200 where none was sent. You count the outcomes.

| Group | Appointments | No-shows | No-show rate |
|---|---|---|---|
| SMS sent | 200 | 24 | 24 ÷ 200 = 0.12 = 12% |
| No SMS | 200 | 40 | 40 ÷ 200 = 0.20 = 20% |

The **absolute difference** is 20% − 12% = 8 **percentage points**. The **relative reduction** is 8 ÷ 20 = 0.40, a 40% reduction in no-shows. Both numbers are correct, and they sound very different. "Reminders cut no-shows by 40%" is the kind of headline that ends up in a slide deck; "reminders cut the no-show rate from 20% to 12%" lets the reader see the base. Always report the two rates themselves, then the difference in percentage points, and only then the relative change.

Now connect the number to the decision. The clinics book about 10,000 appointments a year. Assume, for this example, that each missed appointment costs £120 in unused staff time and that each SMS costs £0.05.

- Expected no-shows avoided per year: 0.08 × 10,000 = 800.
- Value of those slots: 800 × £120 = £96,000.
- Cost of messages: 10,000 × £0.05 = £500.
- Net benefit: £96,000 − £500 = £95,500 per year.

Even if the true effect were only a tenth as large (0.8 percentage points), the saving would be 80 × £120 = £9,600, still far above £500. This style of reasoning, called a **sensitivity check**, is often more persuasive to a manager than any p-value: it shows the decision does not hinge on the exact number.

But notice what we have not yet asked: were the two groups comparable in the first place? That question is the subject of the next section, and it is the most important idea in the lesson.`,
        check: { q: 'No-show rates are 15% without reminders and 9% with them. Which statement is correct?', options: ['Reminders reduce no-shows by 6%, because 15 minus 9 is 6', 'A fall of 6 percentage points, which is a 40% relative reduction', 'Reminders reduce the no-show rate by 60%, since 9 is 60% of 15', 'The relative reduction is 6 ÷ 9 = 67%, measured against the new rate'], answer: 1, why: '15 − 9 = 6 percentage points. Relative to the starting rate of 15%, that is 6 ÷ 15 = 0.40, a 40% reduction. The relative change divides by the baseline group, not the treated group.' } },

      { h: 'Correlation, confounding and experiments', md: `Suppose you then learn how the pilot worked: reminders were sent only to patients who had **opted in** to text messages when they registered. Patients who bother to opt in are probably more organised, more engaged with their care, and perhaps more likely to own a phone and have stable housing. They might have attended more often even without any reminder.

This is **confounding**. A confounder is a third factor that influences both who gets the "treatment" (the SMS) and the outcome (attendance). When a confounder is present, the 8-point gap mixes two things: the real effect of reminders, and the pre-existing difference between the kinds of patients in each group. From the observational data alone you cannot tell how much of the gap belongs to which.

The figure shows the structure. The arrow you want to measure runs from SMS to attendance. The confounder, engagement, has arrows to both, creating an association even if the SMS arrow were zero.

You have three main options, in rough order of strength:

1. **Run an experiment.** Randomly decide, for each appointment, whether a reminder is sent. Randomisation makes the groups similar on average in everything, measured or not, so the remaining difference can be attributed to the reminder. This is the logic of the randomised controlled trial in medicine and the A/B test in technology companies.
2. **Compare like with like.** If an experiment is impossible, compare within groups that are similar on known confounders (same clinic, same age band, same prior attendance), then combine the comparisons. This helps only with confounders you have recorded.
3. **Look for a natural experiment.** Perhaps one clinic switched reminders on for everyone on a particular date because of a software upgrade. Comparing just before and just after that date, at that clinic, removes the opt-in problem, though seasonal effects can creep in.

In the clinic case the cheapest and most convincing option is a four-week randomised pilot. The data scientist's job is to recognise when observational data cannot answer a causal question and to say so clearly, even when the observational number looks attractive.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="dsa2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><rect x="240" y="30" width="160" height="50" rx="8" fill="var(--fig-accent-2)" fill-opacity="0.25"/><text x="320" y="52" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Engagement</text><text x="320" y="69" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">(confounder)</text><rect x="60" y="200" width="160" height="50" rx="8" fill="var(--fig-soft)"/><text x="140" y="222" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">SMS reminder</text><text x="140" y="239" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">(treatment)</text><rect x="420" y="200" width="160" height="50" rx="8" fill="var(--fig-soft)"/><text x="500" y="222" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Attendance</text><text x="500" y="239" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">(outcome)</text><path d="M270 80L170 198" marker-end="url(#dsa2)"/><path d="M370 80L470 198" marker-end="url(#dsa2)"/><path d="M220 225L418 225" marker-end="url(#dsa2)" stroke-width="2.5" stroke-dasharray="7 5"/><text x="320" y="216" text-anchor="middle" fill="currentColor" stroke="none">effect we want: ?</text><text x="170" y="130" fill="currentColor" stroke="none" font-size="11" text-anchor="end">engaged patients</text><text x="170" y="145" fill="currentColor" stroke="none" font-size="11" text-anchor="end">opt in more</text><text x="470" y="130" fill="currentColor" stroke="none" font-size="11">engaged patients</text><text x="470" y="145" fill="currentColor" stroke="none" font-size="11">attend more</text><text x="320" y="285" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">Randomising who gets the SMS cuts the left arrow, so any remaining gap is the reminder effect.</text></svg>', caption: 'Confounding. Engagement drives both opting in to reminders and attending, so the raw gap between groups overstates (or could even invent) the effect of the reminder. Random assignment breaks the link from engagement to treatment.' },
        check: { q: 'Hospitals with more doctors per bed have higher death rates. What is the most plausible reading?', options: ['Extra doctors lead to more interventions, and the extra interventions cause the deaths', 'Sicker patients go to larger, better-staffed hospitals, so severity confounds it', 'The data must be wrong, because more staff can only ever improve patient outcomes', 'Death rates should be computed per doctor instead of per patient to be fair'], answer: 1, why: 'Case severity influences both where patients go and how likely they are to die. Without adjusting for severity, the raw association says little about the effect of staffing.' } },

      { h: 'The same analysis in pandas', md: `Spreadsheets are fine for 400 rows. Real booking systems produce millions, and you will want to rerun the analysis next month without redoing it by hand. Here is the core of the clinic analysis in Python using **pandas**, the library you will learn properly in lesson ds-1-2.

~~~python
import io
import pandas as pd

csv = """patient_id,reminder,attended
1,sms,1
2,none,0
3,sms,1
4,none,1
5,sms,0
6,none,0
"""
df = pd.read_csv(io.StringIO(csv))   # in real work: pd.read_sql or pd.read_csv("file.csv")

print(df.shape)                       # (rows, columns): always check
print(df.head())                      # first five rows

# no-show = did not attend, so the rate is 1 minus the mean of 'attended'
overall = 1 - df["attended"].mean()
by_group = 1 - df.groupby("reminder")["attended"].mean()
print(round(overall, 3))              # 0.5
print(by_group)                       # none 0.667, sms 0.333
~~~

Read the code line by line. **pd.read_csv** turns comma-separated text into a **DataFrame**, a table with named columns. Because "attended" is stored as 1 or 0, its mean is the attendance rate, and one minus that is the no-show rate. **groupby("reminder")** splits the rows by reminder type, computes the mean for each group, and returns one number per group.

Three things to notice. First, the code is short because the hard thinking (the metric definition, the grain, the confounding) happened before it. Second, the code is a record: anyone can rerun it and get the same answer, which is not true of a spreadsheet with hand-edited cells. Third, the output is not yet an answer to the director's question. It is evidence that still needs the confounding caveat and a recommendation attached.

In the practice exercise at the end of this lesson you will write these calculations as small reusable functions, then use them to compute the yearly net benefit.`,
      },

      { h: 'Communicate, decide, and who does what', md: `A good analysis presented badly changes nothing. When you report back, lead with the answer in the stakeholder's terms, then the evidence, then the caveats.

A one-paragraph summary for the director might read: "In last year's pilot, patients who received a reminder missed 12% of appointments versus 20% for those who did not. If even a tenth of that gap is caused by the reminder, rolling it out saves far more than the £500 a year it costs. However, only patients who opted in received reminders, and they may attend more anyway. I recommend a four-week randomised trial across all clinics to measure the true effect before a full rollout; it needs no new software."

Notice what is absent: no jargon, no p-values in the first sentence, no twelve-chart appendix. Charts and details go in a short appendix for those who want them. Lesson ds-1-3 covers how to make those charts honest.

After the decision, **monitor**. If reminders roll out in March, check the no-show rate each month for the rest of the year. Effects fade (patients learn to ignore texts), and systems break (the SMS provider changes its format and messages stop sending). A simple monthly chart catches both.

**Roles.** Job titles vary between companies, but a common division is:

- A **data analyst** focuses on stages 1 to 4 and 6: defining metrics, writing SQL, building dashboards and answering business questions with descriptive analysis. Strong SQL, spreadsheets, a visualisation tool and clear writing are the core skills.
- A **data scientist** adds stage 5 in depth: experiments, statistical inference and predictive models, usually in Python or R.
- An **ML engineer** takes models that work in a notebook and makes them run reliably in production systems, with monitoring and retraining. That is the ML Engineering track in this academy.

**Where this loop appears.** In medicine: appointment scheduling, readmission risk, waiting-list management, clinical trial analysis. In business: customer churn, pricing tests, demand forecasting, marketing attribution, fraud detection. The vocabulary changes; the seven stages do not.`,
        check: { q: 'What should come first in a report to a non-technical decision maker?', options: ['A careful description of every data cleaning step, so they can trust the result', 'The model accuracy and the validation method, since that shows the work is sound', 'The answer to their question in their terms, with the key caveat', 'All the charts made during exploration, so they can draw their own conclusions'], answer: 2, why: 'Decision makers need the answer and how much to trust it. Process details belong in an appendix for readers who want them.' } },
    ],
    caseStudy: { title: 'Why are new subscribers cancelling?', domain: 'business', md: `A meal-kit subscription company sees that many customers cancel in their first month. The head of growth asks the data team for "a churn model". A data scientist on the team first runs the Ask stage properly.

**Decision and question.** The company can act on three things quickly: delivery reliability, recipe choice and the onboarding discount. The agreed question becomes: "Among customers whose first box was delivered in the last six months, which early experiences are associated with cancelling within 30 days, and how much would fixing the largest one be worth?"

**Data.** Orders (one row per box), deliveries (one row per delivery attempt, from the courier's feed) and customer support tickets. Joining deliveries to orders initially doubled some boxes because failed attempts produced two rows; the team kept only the final attempt per box and checked that the row count matched the order count.

**Exploration.** About 8,000 customers start each month. 12% of first boxes arrived late (after the promised window). First-month cancellation was 22% for customers whose first box was late and 9% for those whose box arrived on time. Overall cancellation is therefore 0.12 × 0.22 + 0.88 × 0.09 = 0.0264 + 0.0792 = 0.1056, about 10.6%.

**Caveat.** Late deliveries cluster in rural postcodes, and rural customers might cancel more for other reasons. Comparing within region, the gap shrank but remained large in every region, which made the team more confident, though not certain, that lateness itself matters.

**Impact estimate.** If a new courier contract reduced late first boxes from 12% to 4%, and lateness truly causes the gap, first-month cancellation would become 0.04 × 0.22 + 0.96 × 0.09 = 0.0088 + 0.0864 = 0.0952. That is 1.04 percentage points lower, or about 0.0104 × 8,000 ≈ 83 more customers kept each month. With an average remaining margin of £180 per retained customer, the value is roughly 83 × £180 ≈ £15,000 per month.

**Decision.** The courier contract cost less than that, so the company switched couriers in two regions first, as a staged rollout, and compared them with the regions still on the old courier. No churn model was needed to make this decision. A model may still be useful later, to target retention offers, but the workflow showed that the first win was operational, not algorithmic.`,
    },
    mistakes: [
      'Starting with the data or a model ("let me see what is in the database") instead of the decision. Write the decision and metric first, and get the stakeholder to agree to it.',
      'Leaving the metric definition vague, so your number disagrees with finance or another team. Write down exactly what is counted in the numerator and the denominator.',
      'Joining tables without checking the grain, which silently duplicates rows. Count rows before and after every join.',
      'Treating a difference between groups as a causal effect when the groups chose themselves. Ask what else differs between the groups, and propose an experiment when the decision depends on cause.',
      'Reporting only a relative change ("40% fewer no-shows") without the underlying rates. Always show both rates and the difference in percentage points.',
      'Stopping at the recommendation. Plan how the effect will be monitored after the decision is made.',
    ],
    interview: [
      { q: 'A product manager asks you to "look at the data and find insights". How do you respond?', a: 'I would ask what decision they are facing in the next quarter and what they would do differently depending on the answer. From that I would propose one or two specific questions with a metric and population, confirm them in writing, and give a time estimate. Open-ended exploration without a decision tends to produce interesting charts that nobody acts on.' },
      { q: 'What is the difference between a percentage-point change and a percentage change?', a: 'A percentage-point change is the arithmetic difference between two percentages, for example 20% to 12% is 8 percentage points. A percentage change divides that difference by the starting value, so 8 / 20 = 40% relative reduction. Reports should show the rates and the point difference, because relative changes can make small effects on rare outcomes sound large.' },
      { q: 'Customers who use our mobile app spend twice as much as those who do not. Should we push everyone to the app?', a: 'Not on that evidence alone. Heavy spenders are more likely to install the app in the first place, so the comparison is confounded by engagement. I would look for an experiment, such as randomly offering an app incentive to some customers and comparing spending of the whole offered group with the non-offered group, or at least compare spending before and after installation for the same customers.' },
      { q: 'What does "grain" of a table mean and why does it matter?', a: 'The grain is what one row represents: one order, one customer, one customer per day. It matters because aggregations and joins assume it. Joining a one-row-per-message table onto a one-row-per-appointment table duplicates appointments with several messages, inflating counts. I state the grain of every table and check row counts after each join.' },
      { q: 'How do you decide whether an analysis result is big enough to act on?', a: 'Before seeing results I ask the stakeholder what effect size would change their decision, given the cost of acting. After the analysis I translate the effect into money, time or patients, and run a sensitivity check: would the decision change if the true effect were half or a tenth as large? If the decision is robust to that, precision matters less.' },
    ],
    keyPoints: [
      'Data science is a loop: ask, get data, clean, explore, analyse, communicate, decide and monitor.',
      'A good question names the decision, the metric, the population and the size of effect that matters.',
      'Write the metric definition down; every word in it is a choice that changes the number.',
      'State the grain of every table and check row counts around every join.',
      'Report the two rates, the difference in percentage points, then the relative change.',
      'A gap between self-selected groups is not a causal effect; confounders can create or hide it, and randomisation removes them.',
      'Lead reports with the answer in the decision maker\'s terms, then evidence, then caveats.',
    ],
    quiz: [
      { q: 'Which stage of the workflow usually takes the most time in practice?', options: ['Choosing and comparing algorithms', 'Getting, cleaning and preparing data', 'Writing and polishing the final report', 'Setting up Python and the libraries'], answer: 1, why: 'Finding, joining and checking data is where most time goes in real projects. Plans should allow for it.' },
      { q: 'A conversion rate rises from 2% to 3%. Which statement is correct?', options: ['A 1% increase, because 3 minus 2 is 1', '1 percentage point, a 50% relative rise', 'A 33% relative increase, measured from 3%', 'A 3 percentage point increase from zero'], answer: 1, why: 'The difference is 3 − 2 = 1 percentage point. Relative to the 2% baseline, that is 1 / 2 = 50%.' },
      { q: 'Which design best estimates the causal effect of SMS reminders on attendance?', options: ['Compare patients who opted in to reminders with patients who did not opt in', 'Randomly assign which appointments get a reminder and compare the groups', 'Survey a large sample of patients about whether the reminders help them', 'Compare this year\'s attendance, with reminders, to the year before them'], answer: 1, why: 'Random assignment makes the groups comparable on all factors, measured or not, so the difference can be attributed to the reminder.' },
      { q: 'A table of hospital admissions has one row per admission. You want the number of patients. What must you do?', options: ['Count the rows in the table', 'Count the distinct patient IDs', 'Count the distinct admission dates', 'Count rows where discharge is set'], answer: 1, why: 'Patients can be admitted more than once, so rows count admissions. Distinct IDs count patients.' },
      { q: 'An analyst reports no-show rate as 18% and finance reports 15% for the same month. What is the most likely cause?', options: ['One of them made an arithmetic error when dividing missed visits by bookings', 'Different definitions, such as whether late cancellations count as no-shows', 'Pandas and Excel compute means differently when a column has blank cells', 'Monthly rates are too noisy to compare, so a 3-point gap is just random chance'], answer: 1, why: 'Different numerators or denominators are by far the most common cause of disagreeing metrics. A shared written definition prevents it.' },
      { q: 'Why is a sensitivity check useful when presenting an estimated effect?', options: ['It makes the p-value smaller, so the result looks more convincing to readers', 'It shows whether the decision holds if the true effect is smaller', 'It removes confounding, because it reruns the analysis on subgroups', 'It increases the effective sample size by reusing the same data rows'], answer: 1, why: 'If the action still pays off when the effect is half or a tenth as large, the decision is robust to uncertainty in the estimate.' },
      { q: 'Which task is most typical of an ML engineer rather than a data analyst?', options: ['Agreeing the definition of a revenue metric with the finance team for reporting', 'Building and maintaining the weekly sales dashboard that managers read on Mondays', 'Deploying a trained model as a monitored service that is retrained', 'Writing SQL to answer an urgent one-off question from the head of operations'], answer: 2, why: 'Production deployment, reliability and retraining are the core of ML engineering. The other tasks are analyst work.' },
    ],
    practice: { type: 'code',
      prompt: `You have the cleaned pilot data as a CSV string called **APPTS** (already defined for you). Each row is one appointment with columns patient_id, reminder ("sms" or "none"), age_band and attended (1 or 0).

Write three small functions:

1. **no_show_rate(df)**: return the overall no-show rate as a float (share of rows where attended is 0).
2. **rate_by(df, col)**: return a pandas Series of no-show rates, one per value of column col, with the group values as the index (sorted, which groupby does by default).
3. **net_benefit(rate_without, rate_with, appts_per_year, cost_per_no_show, cost_per_sms)**: return the yearly net benefit of sending a reminder for every appointment: (rate_without − rate_with) × appts_per_year × cost_per_no_show − appts_per_year × cost_per_sms.

Load the data with pd.read_csv(io.StringIO(APPTS)). The tests check your functions on this data and on the lesson's worked example (20% vs 12%, 10,000 appointments, £120, £0.05 should give 95,500).

Then look at rate_by(df, "age_band"). What does it suggest about the reminder comparison if younger patients were less likely to opt in?`,
      setup: `APPTS = """patient_id,reminder,age_band,attended
1,sms,18-39,1
2,none,18-39,0
3,sms,40-64,1
4,none,40-64,1
5,sms,65+,1
6,none,65+,0
7,sms,18-39,0
8,none,18-39,0
9,sms,40-64,1
10,none,40-64,1
11,sms,65+,1
12,none,65+,1
13,sms,18-39,1
14,none,18-39,1
15,sms,40-64,1
16,none,40-64,0
17,sms,65+,1
18,none,65+,1
19,sms,18-39,0
20,none,18-39,0
"""`,
      starter: `import io
import pandas as pd

def no_show_rate(df):
    pass

def rate_by(df, col):
    pass

def net_benefit(rate_without, rate_with, appts_per_year, cost_per_no_show, cost_per_sms):
    pass

df = pd.read_csv(io.StringIO(APPTS))
`,
      tests: `import io
import pandas as pd
df = pd.read_csv(io.StringIO(APPTS))
assert abs(no_show_rate(df) - 0.35) < 1e-9, no_show_rate(df)
r = rate_by(df, "reminder")
assert isinstance(r, pd.Series)
assert abs(r["none"] - 0.5) < 1e-9 and abs(r["sms"] - 0.2) < 1e-9, r
a = rate_by(df, "age_band")
assert list(a.index) == ["18-39", "40-64", "65+"]
assert abs(a["18-39"] - 0.625) < 1e-9 and abs(a["65+"] - 1/6) < 1e-9, a
assert abs(net_benefit(0.20, 0.12, 10000, 120, 0.05) - 95500) < 1e-6
assert abs(net_benefit(0.20, 0.20, 10000, 120, 0.05) + 500) < 1e-6
print('All tests passed!')`,
    },
    reading: [
      { title: 'Data Science for Business', by: 'Foster Provost and Tom Fawcett', note: 'The clearest book on framing business problems as data problems; read chapters 1 and 2 first.' },
      { title: 'The Art of Statistics: Learning from Data', by: 'David Spiegelhalter', note: 'A friendly tour of the whole question-to-conclusion cycle, with many medical examples and a careful treatment of causation.' },
      { title: 'Storytelling with Data', by: 'Cole Nussbaumer Knaflic', note: 'Practical guidance on the Communicate stage: choosing charts and writing for decision makers.' },
    ],
  },
  'ds-1-2': {
    minutes: 55,
    objectives: [
      'Use NumPy arrays and vectorised operations instead of Python loops, including the axis argument',
      'Load, inspect, filter and add columns to a pandas DataFrame',
      'Summarise data with groupby using the split-apply-combine pattern',
      'Join two tables with merge, choose between inner and left joins, and detect lost or duplicated rows',
      'Reshape data between wide and long (tidy) form with melt and pivot_table',
    ],
    prerequisites: ['ds-1-1'],
    sections: [
      { h: 'Why analysts write code', md: `A pharmacy chain with 300 shops sells thousands of items a day in each shop. Every month the finance team asks the same questions: revenue by region, by customer segment, by product line; which shops are growing; which products are running out. Last year an analyst answered them in a spreadsheet. It took three days each month, the file was enormous, and one month someone pasted a formula one row short and the North region was under-reported for a quarter before anyone noticed.

The same report in Python is about forty lines. It runs in seconds, reads directly from the sales database, and produces identical results every time it is run, which means a mistake, once fixed, stays fixed. That is the real reason data analysts and data scientists write code: not speed alone, but **repeatability** and **auditability**. Anyone can read the code and see exactly what was done.

The Python data ecosystem rests on two libraries. **NumPy** provides fast arrays of numbers and the mathematics on them. **pandas**, built on top of NumPy, provides the **DataFrame**: a table with named columns of possibly different types, plus the operations analysts use every day, such as filtering, grouping, joining and reshaping. Nearly every other tool you will meet in this academy (scikit-learn, plotting libraries, PySpark's pandas interface) speaks the language of these two.

This lesson teaches the 20% of each library that covers most daily work, using one small dataset you can check by hand: seven pharmacy orders and a table of customers. Every number in the examples can be verified with a pencil. When the real dataset has three million rows instead of seven, the code does not change.`,
      },

      { h: 'Just enough Python', md: `You need only a handful of Python ideas to start doing analysis. If you have programmed before, skim this section.

~~~python
price = 12.0                     # a float (decimal number)
qty = 2                          # an int
product = "inhaler"              # a str (text)
in_stock = True                  # a bool

prices = [12.0, 4.0, 1.5]        # a list: ordered, can change
item = {"product": "inhaler", "price": 12.0}   # a dict: name -> value
print(item["price"])             # 12.0

def revenue(qty, price):         # a function: reusable named calculation
    return qty * price

print(revenue(2, 12.0))          # 24.0

total = 0
for p in prices:                 # a loop: repeat for each element
    total = total + p
print(total)                     # 17.5
~~~

Four points matter for analysis.

- **Indentation is syntax.** The body of a function or loop is whatever is indented under it. Mixing tabs and spaces causes confusing errors; let your editor insert four spaces.
- **Python counts from zero.** prices[0] is 12.0 and prices[2] is 1.5. A slice prices[0:2] includes positions 0 and 1 but not 2.
- **Names point at objects.** If you write b = a where a is a list or DataFrame, both names refer to the same object, and changing one changes the other. Use .copy() when you need an independent version.
- **Loops are for logic, not for arithmetic on data.** Summing a list of three numbers with a loop is fine. Summing a column of three million numbers with a Python loop is slow and unnecessary, because NumPy and pandas do it for you in compiled code. The next section shows how.`,
      },

      { h: 'NumPy: arrays and vectorisation', md: `A NumPy **array** is a grid of numbers that all share one type. The key idea is **vectorisation**: an operation written once applies to every element, without a Python loop.

~~~python
import numpy as np
qty = np.array([2, 5, 3, 1, 10, 4, 1])
price = np.array([12.0, 4.0, 4.0, 12.0, 1.5, 4.0, 12.0])
revenue = qty * price           # element by element
print(revenue)                  # [24. 20. 12. 12. 15. 16. 12.]
print(revenue.sum())            # 111.0
print(revenue[revenue > 15])    # boolean mask: [24. 20. 16.]
~~~

The expression revenue > 15 produces an array of True/False values, one per order. Using it inside square brackets keeps only the True positions. This **boolean masking** is how you filter data in both NumPy and pandas.

Arrays can have two (or more) **dimensions**. Here are fasting glucose readings in mmol/L for 3 patients (rows) over 4 days (columns):

~~~python
g = np.array([[5.4, 6.1, 5.8, 6.0],
              [7.2, 7.9, 8.1, 7.5],
              [5.0, 5.2, 4.9, 5.1]])
print(g.shape)            # (3, 4): 3 rows, 4 columns
print(g.mean(axis=1))     # per patient: [5.825 7.675 5.05 ]
print(g.mean(axis=0))     # per day:     [5.867 6.4   6.267 6.2  ]
print((g > 7).sum())      # 4 readings above 7.0
~~~

The **axis** argument confuses everyone at first. Read it as "the axis that gets collapsed". axis=0 collapses the rows, leaving one value per column (per day). axis=1 collapses the columns, leaving one value per row (per patient). Check by hand: patient 2's mean is (7.2 + 7.9 + 8.1 + 7.5) ÷ 4 = 30.7 ÷ 4 = 7.675.

**Broadcasting** lets arrays of different shapes combine when the shapes are compatible. g - g.mean(axis=1, keepdims=True) subtracts each patient's own mean from that patient's row, because a (3, 1) column stretches across the 4 days. You will use this for standardising features in the ML track.`,
        check: { q: 'g has shape (3, 4): 3 patients by 4 days. What shape does g.max(axis=0) have?', options: ['(3,)', '(4,)', '(3, 4)', 'A single number'], answer: 1, why: 'axis=0 collapses the rows, leaving one maximum per column, so 4 values, one per day.' } },

      { h: 'pandas: the DataFrame', md: `A **DataFrame** is a table: rows with an **index** (labels, by default 0, 1, 2, ...) and named **columns**, where each column is a **Series** with one type. Here are the pharmacy's orders.

~~~python
import io
import pandas as pd
orders = pd.read_csv(io.StringIO("""order_id,customer_id,product,qty,price
101,C1,inhaler,2,12.0
102,C2,vitamins,5,4.0
103,C1,vitamins,3,4.0
104,C3,inhaler,1,12.0
105,C2,plasters,10,1.5
106,C4,vitamins,4,4.0
107,C5,inhaler,1,12.0
"""))
print(orders.shape)        # (7, 5)
print(orders.dtypes)       # order_id int64, customer_id object, ..., price float64
orders.info()              # columns, types, non-null counts
print(orders.describe())   # count, mean, std, min, quartiles, max for numeric columns
~~~

Always start with shape, dtypes and a look at a few rows. Most data problems (numbers read as text, unexpected missing values, extra header rows) show up immediately.

The everyday operations:

~~~python
orders["revenue"] = orders["qty"] * orders["price"]     # new column, vectorised
inhalers = orders[orders["product"] == "inhaler"]       # filter rows with a mask
big = orders.loc[orders["revenue"] >= 15, ["order_id", "revenue"]]  # rows and columns
print(big)
#    order_id  revenue
# 0       101     24.0
# 1       102     20.0
# 4       105     15.0
# 5       106     16.0
print(orders.sort_values("revenue", ascending=False).head(3))
~~~

**loc** selects by label: loc[row condition, list of columns]. **iloc** selects by position: iloc[0:3] is the first three rows whatever their labels. Combine conditions with & (and) and | (or), with parentheses around each: orders[(orders["qty"] > 2) & (orders["price"] < 5)].

One warning that catches every beginner. If you filter a DataFrame and then assign into the result, pandas may warn that you are modifying a copy. The fix is to be explicit: inhalers = orders[orders["product"] == "inhaler"].copy(), then modify inhalers freely.`,
        check: { q: 'Which expression keeps orders with quantity above 2 AND price below 5?', options: ['orders[orders["qty"] > 2 and orders["price"] < 5]', 'orders[(orders["qty"] > 2) & (orders["price"] < 5)]', 'orders[orders["qty"] > 2 & orders["price"] < 5]', 'orders.loc[(orders["qty"] > 2) | (orders["price"] < 5)]'], answer: 1, why: 'pandas needs the element-wise & operator, and each comparison must be in parentheses because & binds more tightly than > and <. Python\'s and does not work on whole columns.' } },

      { h: 'groupby: split, apply, combine', md: `Most business and clinical questions are of the form "X per Y": revenue per region, average length of stay per ward, readmission rate per consultant. pandas answers them with **groupby**, which follows a three-step pattern described by Hadley Wickham as **split-apply-combine**.

1. **Split** the rows into groups by the values of one or more key columns.
2. **Apply** a function to each group separately: sum, mean, count, or something custom.
3. **Combine** the per-group results into a new table indexed by the keys.

Work it by hand first. Suppose the six orders from known customers have the customer's region attached: orders 101, 103, 104 and 106 are North, orders 102 and 105 are South. Revenues are 24, 12, 12, 16 for North and 20, 15 for South.

- North: sum 24 + 12 + 12 + 16 = 64; mean 64 ÷ 4 = 16.
- South: sum 20 + 15 = 35; mean 35 ÷ 2 = 17.5.

North brings in more money in total, but South's average order is larger. Which number matters depends on the question, and showing both with the count is usually the honest choice.

~~~python
summary = (orders_with_region
           .groupby("region")["revenue"]
           .agg(total="sum", mean="mean", n="count")
           .sort_values("total", ascending=False))
print(summary)
#         total  mean  n
# region
# North    64.0  16.0  4
# South    35.0  17.5  2
~~~

**agg** with named arguments gives you clear column names. You can group by several keys at once, groupby(["region", "product"]), which yields one row per combination that actually occurs. Add .reset_index() when you want the keys back as ordinary columns, for example before saving to a file or joining.

Two related tools are worth knowing. **value_counts()** is a shortcut for counting rows per value of one column. **transform** applies a group calculation but returns a result aligned with the original rows, which is how you compute "each order's share of its region's revenue": orders["revenue"] / orders.groupby("region")["revenue"].transform("sum").`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="dsb1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><text x="70" y="24" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Data</text><text x="280" y="24" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Split</text><text x="430" y="24" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Apply: sum</text><text x="570" y="24" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Combine</text><g fill="currentColor" stroke="none"><text x="20" y="54">North</text><text x="95" y="54">24</text><text x="20" y="80">South</text><text x="95" y="80">20</text><text x="20" y="106">North</text><text x="95" y="106">12</text><text x="20" y="132">North</text><text x="95" y="132">12</text><text x="20" y="158">South</text><text x="95" y="158">15</text><text x="20" y="184">North</text><text x="95" y="184">16</text></g><rect x="12" y="36" width="120" height="156" rx="6"/><rect x="215" y="40" width="130" height="110" rx="6" fill="var(--fig-accent)" fill-opacity="0.2"/><g fill="currentColor" stroke="none"><text x="228" y="62">North 24</text><text x="228" y="86">North 12</text><text x="228" y="110">North 12</text><text x="228" y="134">North 16</text></g><rect x="215" y="180" width="130" height="62" rx="6" fill="var(--fig-accent-2)" fill-opacity="0.2"/><g fill="currentColor" stroke="none"><text x="228" y="204">South 20</text><text x="228" y="228">South 15</text></g><path d="M134 100L212 95" marker-end="url(#dsb1)"/><path d="M134 130L212 205" marker-end="url(#dsb1)"/><rect x="385" y="75" width="90" height="40" rx="6" fill="var(--fig-accent)" fill-opacity="0.2"/><text x="430" y="100" text-anchor="middle" fill="currentColor" stroke="none">64</text><rect x="385" y="190" width="90" height="40" rx="6" fill="var(--fig-accent-2)" fill-opacity="0.2"/><text x="430" y="215" text-anchor="middle" fill="currentColor" stroke="none">35</text><path d="M347 95L383 95" marker-end="url(#dsb1)"/><path d="M347 211L383 211" marker-end="url(#dsb1)"/><rect x="510" y="110" width="120" height="80" rx="6" fill="var(--fig-soft)"/><g fill="currentColor" stroke="none"><text x="522" y="132" font-weight="bold">region  total</text><text x="522" y="156">North   64</text><text x="522" y="180">South   35</text></g><path d="M477 95L508 130" marker-end="url(#dsb1)"/><path d="M477 211L508 175" marker-end="url(#dsb1)"/><text x="320" y="280" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">orders.groupby("region")["revenue"].sum()</text></svg>', caption: 'Split-apply-combine. Rows are split by region, each group is summed separately, and the results are combined into one table with one row per region.' },
        check: { q: 'You need, for each order, the percentage of its region\'s total revenue, as a new column on the orders table. Which tool fits?', options: ['groupby("region").sum()', 'groupby(...).transform("sum")', 'value_counts(normalize=True)', 'pivot_table(values=..., aggfunc="sum")'], answer: 1, why: 'transform returns a value for every original row (the region total repeated for each order), so you can divide row by row. sum() returns one row per region, which no longer lines up with the orders.' } },

      { h: 'Joins: combining tables safely', md: `The orders table knows the customer ID but not the customer's segment or region. Those live in a separate **customers** table, one row per customer:

| customer_id | segment | region |
|---|---|---|
| C1 | retail | North |
| C2 | clinic | South |
| C3 | retail | North |
| C4 | clinic | North |

Note that order 107 belongs to C5, who is not in the customers table, perhaps a new account not yet synced. Combining the tables is a **join**, done in pandas with **merge**.

~~~python
joined = orders.merge(customers, on="customer_id", how="left", validate="many_to_one")
print(len(orders), len(joined))         # 7 7
print(joined["segment"].isna().sum())   # 1 (order 107)
~~~

The **how** argument decides what happens to unmatched rows:

- **inner** keeps only rows with a match in both tables. Order 107 disappears.
- **left** keeps every row of the left table (orders); unmatched rows get missing values (NaN) in the new columns.
- **right** and **outer** are the mirror image and the union.

Work out what is at stake. Total revenue is 24 + 20 + 12 + 12 + 15 + 16 + 12 = 111. After an inner join it is 111 − 12 = 99. If finance compares your "revenue by segment" table (summing to 99) with their ledger (111), you have an awkward meeting. With a left join, you keep all 111 and can show the 12 explicitly as "unknown segment", which also tells the data team their sync is lagging.

The **validate** argument is cheap insurance. validate="many_to_one" asserts that each customer_id appears at most once in the right table. If someone accidentally loads a customers table with duplicate rows, merge raises an error instead of silently doubling the matching orders. Combine it with a row-count check before and after: for a left many-to-one join, the row count must not change.

Joins can also take several keys (on=["store_id", "date"]) and columns with different names (left_on="cust", right_on="customer_id").`,
        check: { q: 'You left-join orders (7 rows) to a customers table and get 9 rows. What does that tell you?', options: ['Two orders had no matching customer, so the join added empty rows for them', 'Some customer IDs appear more than once in the customers table', 'The join type should have been outer, which would have kept 7 rows', 'Nothing is wrong: left joins often add a few rows to the left table'], answer: 1, why: 'A left join keeps every left row once per match. Extra rows mean some keys matched more than one customer row. validate="many_to_one" would have raised an error and pointed at the problem.' } },

      { h: 'Tidy data: wide and long', md: `A diabetes clinic sends you HbA1c results (a measure of average blood sugar over recent months, in mmol/mol) as a spreadsheet with one row per patient and one column per test month:

| patient_id | hba1c_jan | hba1c_apr | hba1c_jul |
|---|---|---|---|
| P1 | 62 | 58 | 55 |
| P2 | 48 | (blank) | 50 |
| P3 | 71 | 66 | (blank) |

This **wide** layout is easy to read but awkward to analyse: the month, which is a variable, is hidden in column names, and adding October means adding a column. Hadley Wickham's **tidy data** principles describe the layout analysis tools expect:

1. Each **variable** is a column (patient, month, HbA1c value).
2. Each **observation** is a row (one test result).
3. Each type of observational unit is its own table (patients in one table, test results in another).

**melt** turns wide into long:

~~~python
long = (labs.melt(id_vars="patient_id", var_name="month", value_name="hba1c")
            .dropna(subset=["hba1c"]))
long["month"] = long["month"].str.replace("hba1c_", "")
long = long.sort_values("patient_id", kind="stable").reset_index(drop=True)
print(long)
#   patient_id month  hba1c
# 0         P1   jan   62.0
# 1         P1   apr   58.0
# 2         P1   jul   55.0
# 3         P2   jan   48.0
# 4         P2   jul   50.0
# 5         P3   jan   71.0
# 6         P3   apr   66.0
print(long.groupby("patient_id")["hba1c"].mean())   # P1 58.33, P2 49.0, P3 68.5
~~~

Seven real observations, seven rows; the two blanks are gone rather than sitting as empty cells. Now "mean per patient", "results per month" and "plot each patient's trend" are all one line. The **stable** sort keeps months in their original column order within each patient; a plain alphabetical sort of month names would put apr before jan.

**pivot_table** goes the other way, long to wide, which is what you want for a final report table: long.pivot_table(index="patient_id", columns="month", values="hba1c").`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="dsb2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><text x="140" y="30" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Wide: one row per patient</text><rect x="20" y="45" width="240" height="120" rx="6" fill="var(--fig-soft)"/><g fill="currentColor" stroke="none"><text x="30" y="68" font-weight="bold">id</text><text x="85" y="68" font-weight="bold">jan</text><text x="145" y="68" font-weight="bold">apr</text><text x="205" y="68" font-weight="bold">jul</text><text x="30" y="98">P1</text><text x="85" y="98">62</text><text x="145" y="98">58</text><text x="205" y="98">55</text><text x="30" y="124">P2</text><text x="85" y="124">48</text><text x="145" y="124">-</text><text x="205" y="124">50</text><text x="30" y="150">P3</text><text x="85" y="150">71</text><text x="145" y="150">66</text><text x="205" y="150">-</text></g><path d="M20 78L260 78"/><text x="470" y="30" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Long (tidy): one row per test</text><rect x="370" y="45" width="200" height="225" rx="6" fill="var(--fig-accent)" fill-opacity="0.15"/><g fill="currentColor" stroke="none"><text x="382" y="68" font-weight="bold">id</text><text x="432" y="68" font-weight="bold">month</text><text x="510" y="68" font-weight="bold">hba1c</text><text x="382" y="94">P1</text><text x="432" y="94">jan</text><text x="510" y="94">62</text><text x="382" y="119">P1</text><text x="432" y="119">apr</text><text x="510" y="119">58</text><text x="382" y="144">P1</text><text x="432" y="144">jul</text><text x="510" y="144">55</text><text x="382" y="169">P2</text><text x="432" y="169">jan</text><text x="510" y="169">48</text><text x="382" y="194">P2</text><text x="432" y="194">jul</text><text x="510" y="194">50</text><text x="382" y="219">P3</text><text x="432" y="219">jan</text><text x="510" y="219">71</text><text x="382" y="244">P3</text><text x="432" y="244">apr</text><text x="510" y="244">66</text></g><path d="M370 78L570 78"/><path d="M270 95L362 120" marker-end="url(#dsb2)" stroke-width="2"/><text x="316" y="96" text-anchor="middle" fill="currentColor" stroke="none">melt</text><path d="M362 200L270 160" marker-end="url(#dsb2)" stroke-dasharray="5 4"/><text x="300" y="205" text-anchor="middle" fill="currentColor" stroke="none">pivot_table</text><text x="140" y="200" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">month hidden in column names;</text><text x="140" y="218" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">blanks are empty cells</text></svg>', caption: 'The same seven lab results in wide and long form. melt moves the month out of the column names into its own column; blanks become dropped rows instead of empty cells. pivot_table reverses the operation for reporting.' },
      },

      { h: 'Habits that keep analyses correct', md: `Libraries make code short; habits make it right. These are the ones experienced analysts rely on.

**Check types on load.** If a price column arrives as text because one row reads "12,00", arithmetic will fail or, worse, concatenate strings. Use dtypes after every load and pd.to_numeric(col, errors="coerce") to convert, then count how many values became missing.

**Parse dates explicitly.** pd.to_datetime(df["date"], format="%Y-%m-%d") is faster and safer than letting pandas guess. Day-first versus month-first ambiguity (03/04) is a classic silent error in international data.

**Count, always.** Rows before and after filters and joins; distinct keys; missing values per column (df.isna().sum()). Most bugs announce themselves as a number that changed when it should not have.

**Prefer method chains for pipelines.** Writing load, clean, join and summarise as one readable chain of steps, as in the groupby example, makes the flow obvious and avoids a dozen half-finished intermediate tables.

**Keep raw data raw.** Never overwrite the source file. Read it, transform in code, write results elsewhere. Then any step can be re-done.

**Know when pandas is the wrong tool.** pandas holds the whole table in memory on one machine. A few million rows are fine on a laptop; billions are not. At that scale the same ideas (filter, groupby, join) carry over to SQL in a data warehouse or to PySpark, which the Spark track covers. Many analysts do the heavy filtering and aggregation in SQL, then pull the smaller result into pandas for exploration.

**Where you will use this.** In business: monthly revenue packs, cohort tables of customer retention, joining marketing spend to sales. In medicine: combining lab, prescribing and admissions extracts keyed on a patient identifier, reshaping repeated measurements for trend analysis, and computing per-ward or per-clinician rates for quality reports. The operations are the same seven or eight verbs every time; fluency in them is what interviewers test in a live coding round.`,
        check: { q: 'A column of prices loads with dtype object. What should you do first?', options: ['Ignore it, because pandas converts object columns to numbers whenever you do maths', 'Use pd.to_numeric(..., errors="coerce") and count values that became NaN', 'Drop the column, because an object dtype means the prices cannot be trusted', 'Call .astype(int) so every price becomes a whole number before analysis'], answer: 1, why: 'An object dtype means at least some values are not clean numbers. Coercing reveals them as missing, and counting tells you how big the problem is before you decide how to fix it.' } },
    ],
    caseStudy: { title: 'Merging lab and registration data in a diabetes clinic', domain: 'medicine', md: `A primary-care network wants to know whether its new diabetes education programme is associated with better blood sugar control. An analyst receives two extracts: a wide spreadsheet of HbA1c results for 1,200 patients with four quarterly columns, and a registration table with each patient's age, practice and whether they attended the programme.

**Reshape.** The analyst melts the results into long form: 1,200 patients × 4 quarters = 4,800 possible results, of which 4,310 were actually recorded. That is 490 missing results, about 10%. The long table makes the missingness easy to break down: almost half the missing results came from a single practice whose lab interface failed for one quarter. That is a data problem to report, not a clinical finding.

**Join.** A first attempt with an inner join on patient_id produced results for only 1,110 patients. The 90 missing patients (7.5%) had registered in the last quarter and were not yet in the registration extract. Had the analyst not counted distinct patients before and after the join, those newest patients, who are also the most likely to have recently joined the education programme, would have silently vanished. The analyst switched to a left join, labelled the 90 as "registration pending", and asked for a refreshed extract.

**Group.** With the corrected data, the analyst computed each patient's change between the first and last recorded result, then grouped by programme attendance and age band, reporting count, mean change and median change for each group. Attendees in every age band showed a larger average fall than non-attendees.

**Caveat.** Patients chose whether to attend, so attendees may be more motivated, the confounding problem from lesson ds-1-1. The analyst wrote that the result was encouraging but not proof, and suggested offering the programme at randomly chosen practices first in the next rollout.

The technical work was unglamorous: one melt, one left join with validation, one groupby. The value came from the counts at each step, which caught two data problems that would otherwise have shaped a clinical decision.`,
    },
    mistakes: [
      'Writing Python loops over rows for arithmetic. Use vectorised column operations; they are shorter and often hundreds of times faster.',
      'Using an inner join by default and silently losing unmatched rows. Choose the join type deliberately, usually left, and count rows and missing values after joining.',
      'Joining to a lookup table with duplicate keys, which multiplies rows. Pass validate="many_to_one" and check that the row count did not change.',
      'Using Python\'s and / or on columns, or forgetting parentheses around each condition. Use & and | with each comparison in parentheses.',
      'Modifying a filtered slice and getting a copy warning or no effect. Add .copy() when you create a subset you intend to change.',
      'Keeping repeated measurements in wide form and writing a separate line of code per column. Melt into tidy long form first.',
    ],
    interview: [
      { q: 'What is the difference between a NumPy array and a pandas DataFrame?', a: 'An array is a grid of values of one type with integer positions, built for fast numerical computation. A DataFrame is a table of named columns, each of which can have its own type, with a labelled index, plus analysis operations such as groupby, merge and reshaping. A DataFrame column is backed by an array, so you get NumPy speed with table semantics.' },
      { q: 'Explain the split-apply-combine pattern with an example.', a: 'Split the rows into groups by key, apply a function to each group, and combine the results into a table indexed by the key. For example, to get average length of stay by ward, groupby("ward")["los"].mean() splits admissions by ward, averages each group and returns one row per ward. I usually report the count alongside so small groups are visible.' },
      { q: 'When would you use a left join instead of an inner join?', a: 'When every row of the main table must be kept, for example all orders when computing total revenue. An inner join drops rows without a match, which changes totals silently. With a left join, unmatched rows have missing values in the new columns, which I can count, label and report.' },
      { q: 'What is tidy data and why does it matter?', a: 'Each variable is a column, each observation is a row and each type of unit has its own table. It matters because grouping, filtering, plotting and modelling tools all assume it. Wide data with variables encoded in column names needs a melt before these operations become one-liners.' },
      { q: 'How would you find each customer\'s most recent order in pandas?', a: 'Sort by order date, then take the last row per customer: df.sort_values("order_date").groupby("customer_id").tail(1). An alternative is idxmax on the date within each group followed by loc. I would check that the result has exactly one row per distinct customer.' },
      { q: 'Your groupby result has fewer groups than you expected. What could cause it?', a: 'Rows with a missing key are dropped by default (pass dropna=False to keep them), or the key has inconsistent spellings that split or merge groups unexpectedly, such as "North" and "north ". I would check value_counts(dropna=False) on the key and clean the values with str.strip and str.lower.' },
    ],
    keyPoints: [
      'Code makes analysis repeatable and auditable; NumPy and pandas are the foundation of the Python data stack.',
      'Vectorised operations and boolean masks replace loops; axis names the dimension that is collapsed.',
      'Inspect every new DataFrame with shape, dtypes, info and describe before analysing it.',
      'groupby implements split-apply-combine; use agg for named summaries and transform for row-aligned results.',
      'Choose join types deliberately, validate key uniqueness, and count rows before and after every merge.',
      'Tidy data has one variable per column and one observation per row; melt and pivot_table convert between wide and long.',
    ],
    quiz: [
      { q: 'a = np.array([[1, 2, 3], [4, 5, 6]]). What is a.sum(axis=1)?', options: ['[5, 7, 9]', '[6, 15]', '21', '[1, 2, 3, 4, 5, 6]'], answer: 1, why: 'axis=1 collapses the columns, giving one sum per row: 1+2+3 = 6 and 4+5+6 = 15.' },
      { q: 'Which is the vectorised way to compute revenue for every row?', options: ['A for loop setting df.loc[i, "rev"] one row at a time', 'df["rev"] = df["qty"] * df["price"]', 'df.apply(print)', 'df["rev"] = sum(df["qty"])'], answer: 1, why: 'Multiplying two columns applies element by element in compiled code. The loop gives the same result much more slowly.' },
      { q: 'Orders total 111. After an inner join to customers the total is 99. Why?', options: ['merge rounds numeric values, so the revenue total drifts a little', 'An order whose customer is missing was dropped by the inner join', 'The customers table has duplicates, which an inner join removes', 'Inner joins always drop about 10% of rows to save memory space'], answer: 1, why: 'Inner joins keep only matched rows. The unmatched order (12) disappeared. A left join would keep it with a missing segment.' },
      { q: 'What does validate="many_to_one" do in merge?', options: ['Removes duplicate keys from the right table automatically', 'Raises an error if the right table has duplicate keys', 'Converts the join keys to strings so their types match', 'Forces an inner join whatever the how= argument says'], answer: 1, why: 'It checks the assumption that each key appears at most once on the right, so the join cannot multiply left rows.' },
      { q: 'A table has columns patient_id, bp_2023, bp_2024, bp_2025. What is the tidy form?', options: ['Keep it as it is: one row per patient is already tidy data', 'Columns patient_id, year, bp, with one row per measurement', 'One column per patient, with the years as the row index', 'A single column holding all the blood pressure values'], answer: 1, why: 'Year is a variable, so it should be a column. Each measurement becomes one row.' },
      { q: 'You need total and average revenue and the number of orders per region in one table. Which is best?', options: ['groupby("region")["revenue"].agg(total="sum", mean="mean", n="count")', 'df["revenue"].sum()', 'df.value_counts()', 'df.pivot()'], answer: 0, why: 'agg with named outputs computes several summaries per group in one step and gives clear column names.' },
      { q: 'Which statement about pandas and very large data is most accurate?', options: ['pandas handles any size of data if you are willing to wait long enough', 'pandas works in one machine\'s memory; use SQL or Spark at large scale', 'pandas is faster than a SQL database at every size of data, large or small', 'pandas cannot read CSV files larger than 1 MB without special options set'], answer: 1, why: 'pandas loads data into memory. For data larger than memory, push filtering and aggregation into a warehouse or a distributed engine.' },
    ],
    practice: { type: 'code',
      prompt: `Three small CSV strings are defined for you: **ORDERS** (order_id, customer_id, product, qty, price), **CUSTOMERS** (customer_id, segment, region) and **LABS** (patient_id, hba1c_jan, hba1c_apr, hba1c_jul). They are the lesson's data.

Write three functions:

1. **add_revenue(orders)**: return a **copy** of orders with a new column revenue = qty × price. Do not modify the input.
2. **revenue_by(orders, customers, col)**: add revenue, left-join customers on customer_id with validate="many_to_one", fill missing values in col with "unknown", then return a Series of total revenue per value of col, sorted from largest to smallest.
3. **to_long(labs)**: melt to columns patient_id, month, hba1c; strip the "hba1c_" prefix from month; drop rows with missing hba1c; sort by patient_id with kind="stable" (so months stay jan, apr, jul) and reset the index.

Expected: revenue_by(orders, customers, "segment") gives clinic 51, retail 48, unknown 12. The tests also check that a customers table with a duplicated key makes revenue_by raise an error.`,
      setup: `ORDERS = """order_id,customer_id,product,qty,price
101,C1,inhaler,2,12.0
102,C2,vitamins,5,4.0
103,C1,vitamins,3,4.0
104,C3,inhaler,1,12.0
105,C2,plasters,10,1.5
106,C4,vitamins,4,4.0
107,C5,inhaler,1,12.0
"""
CUSTOMERS = """customer_id,segment,region
C1,retail,North
C2,clinic,South
C3,retail,North
C4,clinic,North
"""
LABS = """patient_id,hba1c_jan,hba1c_apr,hba1c_jul
P1,62,58,55
P2,48,,50
P3,71,66,
"""`,
      starter: `import io
import pandas as pd

def add_revenue(orders):
    pass

def revenue_by(orders, customers, col):
    pass

def to_long(labs):
    pass
`,
      tests: `import io
import pandas as pd
o = pd.read_csv(io.StringIO(ORDERS)); c = pd.read_csv(io.StringIO(CUSTOMERS)); w = pd.read_csv(io.StringIO(LABS))
r = add_revenue(o)
assert "revenue" not in o.columns, "add_revenue must not modify its input"
assert r["revenue"].tolist() == [24.0, 20.0, 12.0, 12.0, 15.0, 16.0, 12.0]
s = revenue_by(o, c, "segment")
assert list(s.index) == ["clinic", "retail", "unknown"], s
assert s.tolist() == [51.0, 48.0, 12.0] and abs(s.sum() - 111) < 1e-9
g = revenue_by(o, c, "region")
assert list(g.index) == ["North", "South", "unknown"] and g.tolist() == [64.0, 35.0, 12.0], g
dup = pd.concat([c, c.iloc[[0]]])
raised = False
try:
    revenue_by(o, dup, "segment")
except pd.errors.MergeError:
    raised = True
assert raised, "a duplicated customer key should raise MergeError (use validate)"
L = to_long(w)
assert list(L.columns) == ["patient_id", "month", "hba1c"], L.columns
assert len(L) == 7 and L.index.tolist() == list(range(7))
assert L["month"].tolist() == ["jan", "apr", "jul", "jan", "jul", "jan", "apr"], L["month"].tolist()
assert L["hba1c"].tolist() == [62, 58, 55, 48, 50, 71, 66]
print('All tests passed!')`,
    },
    reading: [
      { title: 'Python for Data Analysis', by: 'Wes McKinney', note: 'Written by the creator of pandas; the standard reference for NumPy and pandas. The chapters on data wrangling, groupby and reshaping match this lesson.' },
      { title: 'Tidy Data', by: 'Hadley Wickham (Journal of Statistical Software, 2014)', note: 'The short paper that defined tidy data. Very readable.' },
      { title: 'Python Data Science Handbook', by: 'Jake VanderPlas', note: 'Clear chapters on NumPy arrays, broadcasting and pandas, with many small examples.' },
    ],
  },
  'ds-1-3': {
    minutes: 55,
    objectives: [
      'Summarise a variable with the right measures of centre and spread, and explain when the median beats the mean',
      'Read and build histograms and box plots, and detect outliers with the 1.5 × IQR rule',
      'Profile missing data and reason about why it is missing before deciding what to do',
      'Explore relationships with scatter plots and correlation, and recognise Simpson\'s paradox',
      'Spot and avoid misleading charts: truncated axes, inconsistent scales and decorative clutter',
    ],
    prerequisites: ['ds-1-2'],
    sections: [
      { h: 'Look before you model', md: `A hospital's board report says the average length of stay on a surgical ward is 6.1 days. A new bed manager plans staffing around that number and is puzzled: on most days, patients seem to go home much sooner. She asks you to look at the data.

You pull nine recent stays, in days: 2, 3, 3, 4, 4, 5, 6, 7, 21. The mean really is 55 ÷ 9 ≈ 6.1. But eight of the nine patients stayed 7 days or less, and the typical patient (the middle one when sorted) stayed 4. One patient with a complication, 21 days, has pulled the average up by about two days. Both numbers are correct. They answer different questions, and the board report chose the one that describes almost nobody.

That is **exploratory data analysis** (EDA) in miniature: before drawing conclusions or fitting models, you look at the data itself, its shape, its extremes, its gaps and its relationships, and ask whether the summary you were about to use is honest. The statistician John Tukey, who named the field in his 1977 book, argued that looking at data with an open mind is a different activity from confirming a hypothesis, and that skipping it is how analysts get fooled.

EDA has a practical goal in every project. It tells you whether the data are fit for purpose, which cleaning steps are needed, which summaries describe the data fairly, and which questions are worth pursuing. It also produces many of the charts that will eventually convince a stakeholder, so this lesson ends with the rules for charts that tell the truth.

You will work through one variable at a time (centre, spread, shape, outliers), then missing data, then pairs of variables, then charts, and finally put it all into a short pandas routine you can run on any new dataset.`,
      },

      { h: 'Centre and spread, by hand', md: `Use the nine stays again: 2, 3, 3, 4, 4, 5, 6, 7, 21.

**Mean.** Add the values and divide by how many there are: x̄ = (Σ xᵢ) ÷ n, where xᵢ is the i-th value, Σ means "add them all up" and n is the count. Here 55 ÷ 9 = 6.11.

**Median.** Sort the values and take the middle one (for an even count, average the two middle ones). The 5th of 9 sorted values is 4.

**Quartiles.** The first quartile Q1 has a quarter of the data below it; the third quartile Q3 has three quarters below it. pandas, by default, uses linear interpolation at position p × (n − 1) in the sorted list, counting from 0. For Q1, 0.25 × 8 = 2, and the value at position 2 is 3. For Q3, 0.75 × 8 = 6, and the value at position 6 is 6. So Q1 = 3 and Q3 = 6. Other software may use slightly different conventions, which is why quartiles of small samples can differ between tools.

**Interquartile range.** IQR = Q3 − Q1 = 6 − 3 = 3 days. The middle half of patients stayed within a 3-day window.

**Standard deviation.** The sample standard deviation is s = √( Σ (xᵢ − x̄)² ÷ (n − 1) ). Each term (xᵢ − x̄) is how far one value lies from the mean; squaring stops positive and negative distances cancelling; dividing by n − 1 rather than n corrects a small downward bias when estimating from a sample. Here s ≈ 5.80 days, inflated mostly by the 21: that one value contributes (21 − 6.11)² ≈ 222 of the total 268.9 in the sum of squares.

Now remove the 21 and recompute. The mean drops to 34 ÷ 8 = 4.25; the median stays at 4. The median and IQR are **robust**: one extreme value barely moves them. The mean and standard deviation are not.

The rule that follows: for roughly symmetric data without extreme values, mean and standard deviation are fine and have useful mathematical properties. For **skewed** data, such as stays, incomes, house prices, claim amounts and delivery times, report the median and IQR, and add the mean when totals matter (a finance team budgeting bed-days needs the mean, because total bed-days = mean × number of patients).`,
        check: { q: 'Annual incomes in a small team are 30, 32, 35, 38 and 400 (thousand). Which summary best describes a typical member?', options: ['Mean, 107', 'Median, 35', 'Standard deviation', 'Maximum, 400'], answer: 1, why: 'One very large value pulls the mean far above four of the five people. The median, 35, is unaffected by how large the top value is.' } },

      { h: 'Histograms and box plots', md: `Numbers summarise; pictures show shape. Two charts do most of the work for a single numeric variable.

A **histogram** splits the range into equal-width bins and draws a bar whose height is the count (or share) of values in each bin. With 2-day bins, the stays fall into 2 to 4 days (three patients: 2, 3, 3), 4 to 6 days (three: 4, 4, 5), 6 to 8 days (two: 6, 7), then nothing until a single bar at 20 to 22 days. You immediately see a cluster on the left and a long **right tail**: the distribution is **right-skewed**. In a right-skewed distribution the mean sits to the right of the median, as it does here (6.1 versus 4).

Bin width matters. Too wide and the shape disappears into two or three bars; too narrow and every bar is noise. Try a few widths and choose one that shows the structure without inventing it. Never compare two histograms drawn with different bin widths.

A **box plot** (Tukey's box-and-whisker plot) compresses the same information into five landmarks. The box runs from Q1 to Q3 with a line at the median. Whiskers extend to the most extreme values within 1.5 × IQR of the box. Anything beyond is drawn as an individual point and flagged as a potential outlier. Box plots are compact, so they are excellent for comparing many groups side by side: stays by ward, delivery times by courier, basket values by country.

What a box plot hides is the shape inside the box. Two very different distributions, one with two separate clusters and one smooth, can produce identical boxes. That is why experienced analysts look at a histogram first and use box plots for comparisons.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><text x="20" y="22" fill="currentColor" stroke="none" font-weight="bold">Histogram (2-day bins)</text><path d="M60 150L615 150"/><path d="M60 150L60 50"/><g fill="currentColor" stroke="none" font-size="11"><text x="52" y="154" text-anchor="end">0</text><text x="52" y="124" text-anchor="end">1</text><text x="52" y="94" text-anchor="end">2</text><text x="52" y="64" text-anchor="end">3</text></g><text x="18" y="100" fill="currentColor" stroke="none" font-size="11" transform="rotate(-90 18 100)" text-anchor="middle">patients</text><rect x="110" y="60" width="50" height="90" fill="var(--fig-accent)" fill-opacity="0.45"/><rect x="160" y="60" width="50" height="90" fill="var(--fig-accent)" fill-opacity="0.45"/><rect x="210" y="90" width="50" height="60" fill="var(--fig-accent)" fill-opacity="0.45"/><rect x="560" y="120" width="50" height="30" fill="var(--fig-accent)" fill-opacity="0.45"/><path d="M160 45L160 150" stroke-dasharray="4 3" stroke-width="2"/><text x="156" y="42" fill="currentColor" stroke="none" font-size="11" text-anchor="end">median 4</text><path d="M213 45L213 150" stroke="var(--fig-accent-2)" stroke-width="2"/><text x="218" y="42" fill="currentColor" stroke="none" font-size="11">mean 6.1</text><text x="20" y="190" fill="currentColor" stroke="none" font-weight="bold">Box plot</text><path d="M110 225L135 225"/><path d="M110 213L110 237"/><rect x="135" y="205" width="75" height="40" fill="var(--fig-soft)"/><path d="M160 205L160 245" stroke-width="3"/><path d="M210 225L235 225"/><path d="M235 213L235 237"/><circle cx="585" cy="225" r="5" fill="var(--fig-accent-2)" stroke="none"/><text x="585" y="205" fill="currentColor" stroke="none" font-size="11" text-anchor="middle">outlier 21</text><path d="M322 215L322 235" stroke-dasharray="3 3"/><text x="322" y="208" fill="currentColor" stroke="none" font-size="11" text-anchor="middle">fence 10.5</text><g fill="currentColor" stroke="none" font-size="11" text-anchor="middle"><text x="135" y="200">Q1 3</text><text x="210" y="200">Q3 6</text></g><path d="M60 265L615 265"/><g fill="currentColor" stroke="none" font-size="11" text-anchor="middle"><text x="60" y="282">0</text><text x="185" y="282">5</text><text x="310" y="282">10</text><text x="435" y="282">15</text><text x="560" y="282">20</text><text x="590" y="296">days</text></g><g><path d="M60 265L60 270"/><path d="M185 265L185 270"/><path d="M310 265L310 270"/><path d="M435 265L435 270"/><path d="M560 265L560 270"/></g></svg>', caption: 'The nine lengths of stay drawn two ways on the same day scale. The histogram shows a cluster from 2 to 7 days and one long stay; the mean sits to the right of the median. The box plot shows Q1, median and Q3, whiskers to the last values inside the fence (Q3 + 1.5 × IQR = 10.5), and the 21-day stay as a separate point.' },
        check: { q: 'In a histogram of order values, the mean is much larger than the median. What does that suggest?', options: ['The data are left-skewed', 'The data are right-skewed with a tail of large orders', 'The data are symmetric', 'There are missing values'], answer: 1, why: 'A few large values in the right tail pull the mean up while the median stays with the bulk of the data. That is the signature of right skew.' } },

      { h: 'Outliers: error, rare event, or the point', md: `The 1.5 × IQR rule flags values outside the **fences**:

lower fence = Q1 − 1.5 × IQR, upper fence = Q3 + 1.5 × IQR.

For the stays, IQR = 3, so the fences are 3 − 4.5 = −1.5 and 6 + 4.5 = 10.5. The 21-day stay is above the upper fence and is flagged. Nothing is below the lower fence (stays cannot be negative anyway).

A flag is a prompt to investigate, not an instruction to delete. Every flagged value falls into one of three categories, and each needs a different response.

1. **Errors.** A body temperature of 370 (a missing decimal point), an age of 212, a delivery that arrived before it was ordered. Fix them if you can work out the true value, otherwise set them to missing, and record what you did.
2. **Rare but real.** The 21-day stay after a complication. Real outliers belong in the data. Whether they belong in a particular summary depends on the question: the bed manager's typical-patient question uses the median, the finance team's bed-day budget must include every day.
3. **The point of the analysis.** In fraud detection, equipment monitoring or sepsis alerts, the unusual values are exactly what you are looking for. Removing outliers here removes the signal.

Two more cautions. The 1.5 × IQR rule assumes nothing about the distribution, which makes it a safe default, but in heavily skewed data it will flag many perfectly ordinary values in the long tail. A log transform (looking at log of the value) often makes skewed data roughly symmetric, after which outlier rules behave more sensibly. And with very large datasets, even rare events appear thousands of times; describe them as a group ("0.4% of orders exceed £1,000") rather than one by one.

Domain knowledge beats any rule. A clinician can tell you in seconds that a heart rate of 250 recorded on a toddler during a known arrhythmia is plausible, while the same reading in a resting adult outpatient is almost certainly a sensor error.`,
        check: { q: 'Q1 = 20, Q3 = 40. Which value is flagged by the 1.5 × IQR rule?', options: ['5', '15', '55', '75'], answer: 3, why: 'IQR = 20, so the fences are 20 − 30 = −10 and 40 + 30 = 70. Only 75 lies outside them.' } },

      { h: 'Missing data: ask why before you fix', md: `Real datasets have holes. The first job is to measure them: count missing values per column and as a share of rows, and then look at **where** they are, by clinic, by month, by customer type.

~~~python
report = (df.isna().sum()
            .to_frame("n_missing")
            .assign(pct_missing=lambda t: 100 * t["n_missing"] / len(df))
            .sort_values("pct_missing", ascending=False))
~~~

The second job, which matters more, is to think about **why** values are missing. Statisticians, following Donald Rubin, use three categories.

- **Missing completely at random (MCAR).** The chance a value is missing has nothing to do with any data, observed or not. A lab sample tube dropped on the floor at random. Dropping these rows loses information but does not bias results.
- **Missing at random (MAR).** Missingness depends on other things you have recorded. Weight is missing more often for emergency admissions than for planned ones, but within each admission type it is missing at random. You can correct for it using the recorded variables, for example by imputing within admission type.
- **Missing not at random (MNAR).** Missingness depends on the missing value itself. Patients with the highest alcohol consumption are least likely to answer the alcohol question; parcels that were lost never get a delivery date. Dropping or simply imputing these values biases your results, and no purely statistical trick fully fixes it without extra information.

You usually cannot prove which category applies, but you can gather evidence: compare rows with and without the value on the variables you do have. If patients missing a cholesterol result are older and sicker, the data are not MCAR.

Common responses, from simplest to more careful: drop rows (fine for small MCAR gaps), fill with a median or a group median (simple, but shrinks variability), add a "was missing" indicator column alongside the filled value (lets models learn that missingness itself carries information), or use model-based imputation. Whatever you choose, report how much was missing and what you did. And never let a missing value silently become zero: a blank in "number of prior admissions" is not the same as "no prior admissions".`,
        check: { q: 'A survey on income gets far fewer answers from the highest earners. What kind of missingness is this most likely to be?', options: ['MCAR', 'MAR', 'MNAR', 'Not missing data'], answer: 2, why: 'Whether income is missing depends on the income itself, which is the definition of missing not at random. Analysing only responders would understate average income.' } },

      { h: 'Relationships between variables', md: `Once each variable makes sense on its own, look at pairs. For two numeric variables, the **scatter plot** is the essential chart: one point per row, one variable on each axis. It shows direction (up or down), form (straight or curved), strength (tight or loose) and unusual points in one glance.

**Correlation** summarises the strength of a straight-line relationship in one number. Pearson's correlation coefficient is

r = Σ (xᵢ − x̄)(yᵢ − ȳ) ÷ √( Σ (xᵢ − x̄)² × Σ (yᵢ − ȳ)² )

The numerator adds up, for every point, the product of its distance from the mean of x and its distance from the mean of y. When large x tends to go with large y, most products are positive. The denominator scales the result to lie between −1 and +1.

Work a tiny example: x = 1, 2, 3, 4, 5 and y = 2, 4, 5, 4, 5. The means are x̄ = 3 and ȳ = 4. The deviations are x: −2, −1, 0, 1, 2 and y: −2, 0, 1, 0, 1. The products sum to 4 + 0 + 0 + 0 + 2 = 6. The squared x deviations sum to 10 and the squared y deviations to 6. So r = 6 ÷ √(10 × 6) = 6 ÷ 7.746 ≈ 0.77, a fairly strong positive relationship.

Three warnings travel with every correlation.

- **r measures only straight-line association.** A perfect U-shaped relationship can have r near 0. Francis Anscombe's famous quartet (1973) contains four datasets with almost identical means, variances and correlations that look completely different when plotted. Always plot.
- **Correlation is not causation**, for all the confounding reasons in lesson ds-1-1.
- **Aggregation can reverse a relationship.** This is **Simpson's paradox**. A well-known 1986 study of kidney stone treatments reported overall success of 78% (273 of 350) for open surgery and 83% (289 of 350) for a less invasive procedure, so the less invasive one looked better. But for small stones, surgery succeeded in 93% (81 of 87) versus 87% (234 of 270); for large stones, 73% (192 of 263) versus 69% (55 of 80). Surgery was better in both groups. The overall comparison flipped because surgeons used surgery mostly on large, harder stones. Stone size was a confounder, and the fix was to compare within groups.

For a categorical variable against a numeric one, use side-by-side box plots; for two categorical variables, use a cross-tabulation (pd.crosstab) of counts and row percentages.`,
        check: { q: 'Two variables have r = 0.02. Which conclusion is justified?', options: ['They are unrelated', 'There is no strong straight-line relationship; a curved relationship is still possible, so plot them', 'One causes the other', 'The data are wrong'], answer: 1, why: 'Pearson r measures linear association only. A strong curved relationship can give r near zero, which is why you always look at the scatter plot.' } },

      { h: 'Charts that tell the truth', md: `A chart is an argument. The same numbers can be drawn honestly or in a way that misleads, sometimes without the author meaning to. These rules cover most cases.

**Bars start at zero.** A bar's length encodes its value, so a bar chart whose axis starts at 80 exaggerates differences. In the figure, satisfaction of 82% versus 85% looks like a 2.5-fold difference on the truncated axis (bar heights of 2 and 5 units above 80) and like what it is, a 3-point difference, on the full axis. Line charts and dot plots show position rather than length, so a non-zero baseline is acceptable there, provided it is labelled clearly.

**Keep scales consistent.** When comparing panels, use the same axis range in each. Two clinics' charts with different y-axes invite the reader to compare heights that mean different things.

**Show the denominator.** "120 complaints in March" means little without the number of orders. Plot rates, and say what the rate is per (per 1,000 orders, per 100 admissions).

**Avoid dual y-axes.** Two lines on two different scales can be made to cross, diverge or move together just by choosing the axis ranges. Use two panels instead.

**Prefer position over angle and area.** People compare lengths and positions on a common scale accurately, angles and areas poorly. A sorted horizontal bar chart is almost always clearer than a pie chart with more than three slices. 3D effects distort further and add nothing.

**Use colour with purpose.** Highlight the one series the reader should look at and grey out the rest. Check that the chart still works for colour-blind readers, for example by also varying line style or labelling lines directly.

**Title with the finding.** "No-show rate fell from 20% to 12% after reminders" tells the reader what to see; "No-show rate by month" makes them work it out.

**Show uncertainty when it matters.** If a difference could plausibly be noise, show intervals (lesson ds-1-4 explains how to compute them).`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><text x="165" y="24" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Truncated axis (misleading)</text><path d="M70 250L290 250"/><path d="M70 250L70 50"/><g fill="currentColor" stroke="none" font-size="11" text-anchor="end"><text x="64" y="254">80</text><text x="64" y="187">82</text><text x="64" y="121">84</text><text x="64" y="54">86</text></g><rect x="110" y="183" width="60" height="67" fill="var(--fig-soft)" stroke="currentColor"/><rect x="200" y="83" width="60" height="167" fill="var(--fig-accent)" fill-opacity="0.45"/><g fill="currentColor" stroke="none" text-anchor="middle"><text x="140" y="176">82%</text><text x="230" y="76">85%</text><text x="140" y="270">Clinic A</text><text x="230" y="270">Clinic B</text></g><text x="485" y="24" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Axis from zero (honest)</text><path d="M390 250L610 250"/><path d="M390 250L390 50"/><g fill="currentColor" stroke="none" font-size="11" text-anchor="end"><text x="384" y="254">0</text><text x="384" y="154">50</text><text x="384" y="54">100</text></g><rect x="430" y="86" width="60" height="164" fill="var(--fig-soft)" stroke="currentColor"/><rect x="520" y="80" width="60" height="170" fill="var(--fig-accent)" fill-opacity="0.45"/><g fill="currentColor" stroke="none" text-anchor="middle"><text x="460" y="79">82%</text><text x="550" y="73">85%</text><text x="460" y="270">Clinic A</text><text x="550" y="270">Clinic B</text></g><text x="320" y="294" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">Same data. Left: B looks 2.5 times better. Right: a 3-point difference.</text></svg>', caption: 'Patient satisfaction at two clinics. Starting the bar axis at 80 makes a 3-percentage-point gap look enormous; starting at zero shows its true size.' },
      },

      { h: 'An EDA routine in pandas', md: `Here is a compact first-look routine you can run on any new table. It is not exhaustive; it is the habit that catches most problems in the first ten minutes.

~~~python
import numpy as np
import pandas as pd

def first_look(df):
    print(df.shape)
    print(df.dtypes)
    print(df.isna().sum().sort_values(ascending=False).head(10))   # worst gaps
    print(df.describe().T)                                          # numeric summary
    for col in df.select_dtypes("object"):
        print(df[col].value_counts(dropna=False).head(10))          # top categories
    print(df.duplicated().sum(), "duplicate rows")

los = pd.Series([2, 3, 3, 4, 4, 5, 6, 7, 21], name="los")
q1, q3 = los.quantile([0.25, 0.75])
iqr = q3 - q1
flag = (los < q1 - 1.5 * iqr) | (los > q3 + 1.5 * iqr)
print(q1, q3, iqr)          # 3.0 6.0 3.0
print(los[flag].tolist())   # [21]
print(round(los.mean(), 2), los.median())   # 6.11 4.0
~~~

For charts, pandas wraps matplotlib: los.plot.hist(bins=10), df.boxplot(column="los", by="ward") and df.plot.scatter(x="age", y="los") cover a surprising amount. Libraries such as seaborn add grouped and faceted plots with less code.

**Where EDA earns its keep.** In medicine, EDA on a new electronic health record extract routinely finds implausible vital signs, units that changed partway through the year (glucose recorded in mg/dL at one site and mmol/L at another) and test results that are missing precisely for the sickest patients. In business, it finds duplicated orders after a system migration, prices in different currencies in the same column, and a spike of zero-value orders that turn out to be staff test transactions. Every one of these would quietly corrupt a model or a dashboard. None needs sophisticated statistics to find, only the discipline to look before you conclude.`,
      },
    ],
    caseStudy: { title: 'The delivery promise that was almost true', domain: 'business', md: `An online homeware retailer advertises "average delivery in 2.6 days". Customer complaints about late parcels keep rising, and the head of operations asks an analyst to check whether the courier is meeting its contract.

**First look.** The extract has 20,000 orders from the last quarter, with order and delivery timestamps. Delivery time in days is computed by subtraction. 600 orders (3%) have no delivery timestamp at all.

**Shape.** The histogram is strongly right-skewed: a tall peak at 1 to 2 days and a long tail out past 10 days. The median is 2 days and the mean 2.6, consistent with the advertised figure. But the 90th percentile is 5 days: one customer in ten waits at least five days. The box plot by region shows the long tail is concentrated in two rural regions, where the median itself is 4 days.

**Outliers.** A handful of orders show negative delivery times. Investigation shows these come from one warehouse whose clock was set to the wrong time zone after a system change. They are errors, fixed by correcting the time zone, not deleted.

**Missing data.** The 600 orders with no delivery date are not random. Cross-checking with the support system, the analyst finds that about two thirds of them have a "parcel not received" complaint. This is missing not at random: the orders most likely to be very late or lost are exactly the ones missing the measurement. Dropping them, as the original report did, made performance look better than it was.

**Reporting.** The analyst's summary chart is a horizontal bar chart of the share of orders delivered within 3 days by region, axis from 0% to 100%, with a separate bar for "no delivery recorded". The title states the finding: "One in ten orders takes 5 days or more; lost parcels are missing from the courier's own figures." The recommendation is to renegotiate the contract around the 90th percentile and the share of orders with no delivery scan, rather than the mean.

The courier's reported average was not false. It was simply the least informative summary of a skewed distribution with informative gaps, which is what careful EDA exists to catch.`,
    },
    mistakes: [
      'Reporting only the mean for skewed data such as stays, incomes or delivery times. Report the median and IQR (or percentiles) and add the mean when totals matter.',
      'Deleting every value the 1.5 × IQR rule flags. Investigate each: fix errors, keep rare real events, and remember that in fraud or alerting the outliers are the signal.',
      'Dropping rows with missing values without asking why they are missing. Compare rows with and without the value; if missingness is related to the outcome, dropping biases the result.',
      'Treating a blank as zero, for example "no recorded prior admissions" as "zero prior admissions". Keep missing as missing, or add an explicit indicator.',
      'Trusting a correlation coefficient without a scatter plot. Plot first; r misses curves and is distorted by a few extreme points.',
      'Drawing bar charts with a truncated axis, or comparing panels with different scales. Bars start at zero and compared panels share axes.',
    ],
    interview: [
      { q: 'When would you report the median instead of the mean?', a: 'When the distribution is skewed or has extreme values, such as income, length of stay or transaction size, because the median describes the typical case and is robust to extremes. I would still report the mean when the stakeholder needs totals, for example total bed-days or revenue, since totals equal mean times count.' },
      { q: 'How do you decide whether to remove an outlier?', a: 'I first check whether it is an error, a rare but real event or the thing the analysis is about. Errors are corrected or set to missing and documented. Real values stay in the data; I may report robust summaries or show results with and without them. In anomaly detection problems, outliers are the target, so removing them would defeat the purpose.' },
      { q: 'Explain MCAR, MAR and MNAR with examples.', a: 'MCAR: missingness is unrelated to anything, like a randomly dropped sample tube. MAR: missingness depends on other recorded variables, like weight missing more often for emergency admissions. MNAR: missingness depends on the missing value itself, like heavy drinkers skipping the alcohol question. Dropping rows is safe only under MCAR; MAR can be handled using the recorded variables; MNAR needs extra information or sensitivity analysis.' },
      { q: 'What is Simpson\'s paradox? Give an example.', a: 'A relationship that holds within every subgroup reverses or disappears when the groups are combined, because a confounder is unevenly distributed. In the 1986 kidney stone study, open surgery had higher success for both small and large stones, but lower success overall, because it was used mostly on large stones, which are harder to treat. The fix is to compare within the levels of the confounder.' },
      { q: 'A colleague shows a bar chart where the y-axis starts at 90%. What feedback do you give?', a: 'Bar length encodes value, so a truncated axis exaggerates differences. I would ask them to start the axis at zero, or switch to a dot plot, which can use a narrower range honestly as long as it is labelled. I would also suggest titling the chart with the actual difference so readers judge its size correctly.' },
    ],
    keyPoints: [
      'EDA means looking at shape, extremes, gaps and relationships before drawing conclusions or fitting models.',
      'Mean and standard deviation are sensitive to extremes; median and IQR are robust. Use the median for skewed data, the mean for totals.',
      'Histograms show shape; box plots compare groups. Check several bin widths.',
      'The 1.5 × IQR rule flags candidates; domain knowledge decides whether each is an error, a rare event or the signal.',
      'Ask why data are missing (MCAR, MAR, MNAR) before dropping or imputing, and never turn blanks into zeros.',
      'Plot before trusting a correlation; aggregated comparisons can reverse (Simpson\'s paradox).',
      'Honest charts: bars from zero, shared scales, rates with denominators, findings as titles.',
    ],
    quiz: [
      { q: 'Values: 1, 2, 2, 3, 100. Which statement is true?', options: ['Mean and median are both 2', 'Median is 2; mean is 21.6', 'Mean is 2; median is 21.6', 'Median is 3'], answer: 1, why: 'Sorted, the middle value is 2. The sum is 108, and 108 ÷ 5 = 21.6. One large value moves the mean, not the median.' },
      { q: 'Q1 = 10 and Q3 = 18. What is the upper outlier fence under the 1.5 × IQR rule?', options: ['27', '30', '22', '36'], answer: 1, why: 'IQR = 8 and 1.5 × 8 = 12, so the upper fence is 18 + 12 = 30.' },
      { q: 'Which chart best compares the distribution of delivery times across 12 regions?', options: ['12 pie charts', 'Side-by-side box plots on one axis', 'A single histogram of all regions combined', 'A line chart of the mean by region'], answer: 1, why: 'Box plots on a shared axis show median, spread and outliers for every region compactly. Combining all regions would hide the differences.' },
      { q: 'Patients missing a blood test are, on average, older than those with it. What can you conclude?', options: ['The data are MCAR', 'The data are at least not MCAR; missingness is related to age', 'The data are definitely MNAR', 'Nothing'], answer: 1, why: 'Under MCAR, missingness would be unrelated to age. The difference rules out MCAR; whether it is MAR or MNAR cannot be decided from this alone.' },
      { q: 'Overall, Hospital A has a higher death rate than Hospital B, but A has a lower rate for both mild and severe cases. What explains this?', options: ['A calculation error', 'A treats a much higher share of severe cases', 'B is lying', 'The sample is too small'], answer: 1, why: 'This is Simpson\'s paradox. If A sees mostly severe cases, its overall rate is pulled up even though it does better within each severity group.' },
      { q: 'Which is the clearest way to show a 3-point difference between two satisfaction scores in a bar chart?', options: ['Start the axis at the lower score', 'Start the axis at zero and put the difference in the title', 'Use a 3D pie chart', 'Use two y-axes'], answer: 1, why: 'Bars encode value by length, so the axis starts at zero; the title states the size of the difference directly.' },
      { q: 'A dataset has r = 0.85 between ice cream sales and drowning incidents. What is the best explanation?', options: ['Ice cream causes drowning', 'Hot weather increases both', 'The correlation must be a data error', 'Drowning increases ice cream sales'], answer: 1, why: 'Warm weather drives both swimming and ice cream sales, a confounder creating a strong correlation without any causal link between the two.' },
    ],
    practice: { type: 'code',
      prompt: `Write three EDA helpers with pandas.

1. **summary(s)**: for a numeric Series s, return a dict with keys "mean", "median", "std" (sample standard deviation, pandas default), "q1", "q3" and "iqr", using pandas' default quantile method.
2. **iqr_outliers(s, k=1.5)**: return a boolean Series, True where a value is below Q1 − k × IQR or above Q3 + k × IQR.
3. **missing_report(df)**: return a DataFrame indexed by column name with columns "n_missing" (count of missing values) and "pct_missing" (percentage of rows, 0 to 100), sorted by pct_missing from largest to smallest. Use a stable sort (kind="stable") so ties keep the original column order.

The tests use the lesson's nine lengths of stay (Q1 = 3, Q3 = 6, outlier 21) and a small generated table with gaps.`,
      starter: `import numpy as np
import pandas as pd

def summary(s):
    pass

def iqr_outliers(s, k=1.5):
    pass

def missing_report(df):
    pass
`,
      tests: `import numpy as np
import pandas as pd
los = pd.Series([2, 3, 3, 4, 4, 5, 6, 7, 21])
r = summary(los)
assert abs(r["mean"] - 55/9) < 1e-9 and r["median"] == 4
assert r["q1"] == 3 and r["q3"] == 6 and r["iqr"] == 3, r
assert abs(r["std"] - los.std()) < 1e-9
f = iqr_outliers(los)
assert f.dtype == bool and f.tolist() == [False]*8 + [True]
assert iqr_outliers(los, k=10).sum() == 0
rng = np.random.default_rng(3)
df = pd.DataFrame({"age": rng.integers(20, 90, 50).astype(float), "bp": rng.normal(130, 15, 50), "chol": rng.normal(5, 1, 50)})
df.loc[:9, "chol"] = np.nan
df.loc[:4, "bp"] = np.nan
m = missing_report(df)
assert list(m.columns) == ["n_missing", "pct_missing"], m.columns
assert list(m.index) == ["chol", "bp", "age"], m.index
assert m.loc["chol", "n_missing"] == 10 and abs(m.loc["chol", "pct_missing"] - 20) < 1e-9
assert abs(m.loc["bp", "pct_missing"] - 10) < 1e-9 and m.loc["age", "n_missing"] == 0
print('All tests passed!')`,
    },
    reading: [
      { title: 'Exploratory Data Analysis', by: 'John W. Tukey', note: 'The 1977 book that named the field and introduced the box plot. Dated in tools, timeless in attitude.' },
      { title: 'The Visual Display of Quantitative Information', by: 'Edward R. Tufte', note: 'The classic on honest, clear statistical graphics.' },
      { title: 'Fundamentals of Data Visualization', by: 'Claus O. Wilke', note: 'A modern, practical guide to choosing and designing charts, including distributions and common pitfalls.' },
      { title: 'Graphs in Statistical Analysis', by: 'F. J. Anscombe (The American Statistician, 1973)', note: 'The short paper with Anscombe\'s quartet: why you must plot data, not just summarise it.' },
    ],
  },
  'ds-1-4': {
    minutes: 60,
    objectives: [
      'Use conditional probability and Bayes\' rule to interpret a diagnostic test result',
      'Describe the binomial and normal distributions and compute simple probabilities with them',
      'Explain sampling distributions, the standard error and the central limit theorem, and demonstrate them by simulation',
      'Compute and correctly interpret confidence intervals for a mean, a proportion and a difference in proportions',
      'Build a bootstrap confidence interval in NumPy and know when it can mislead',
    ],
    prerequisites: ['ds-1-3'],
    sections: [
      { h: 'A positive test result', md: `A screening test for a disease is advertised as 90% sensitive (it detects 90% of people who have the disease) and 95% specific (it correctly clears 95% of people who do not). About 1% of the people being screened actually have the disease. A patient tests positive. How likely is it that they have the disease?

Most people, including many clinicians when this question has been put to them in studies of risk communication, guess something close to 90%. The real answer is about 15%.

The easiest way to see why is to imagine **10,000 people** going through screening.

- 1% have the disease: 100 people. The test catches 90% of them: **90 true positives**.
- 9,900 do not. The test wrongly flags 5% of them: 0.05 × 9,900 = **495 false positives**.
- Total positives: 90 + 495 = 585. Of those, 90 are real.

So the chance that a positive result is a true case is 90 ÷ 585 ≈ 0.154, about 15%. The test is good; the disease is rare; and rare conditions mean that even a small false-positive rate, applied to a huge healthy population, swamps the true cases. This is why screening positives are followed by a second, more specific test.

This lesson is about reasoning correctly under uncertainty, which is what statistics is for. You will learn the language of probability (this example is Bayes' rule in disguise), the distributions that describe data, and then the single most useful idea in applied statistics: how much a number computed from a **sample** can be trusted to describe the **population** it came from. That idea gives you the standard error, the central limit theorem and confidence intervals, which you will use in every A/B test, clinical study and survey analysis for the rest of your career.`,
      },

      { h: 'Probability: the rules you need', md: `A **probability** is a number between 0 (impossible) and 1 (certain). Write P(A) for the probability of event A. Four rules cover most applied work.

1. **Complement.** P(not A) = 1 − P(A). If 12% of patients miss an appointment, 88% attend.
2. **Addition (or).** P(A or B) = P(A) + P(B) − P(A and B). Subtract the overlap so it is not counted twice.
3. **Conditional probability.** P(A | B), read "probability of A given B", is the probability of A among only the cases where B happened: P(A | B) = P(A and B) ÷ P(B).
4. **Independence.** A and B are independent if knowing B does not change the chance of A: P(A | B) = P(A). Then P(A and B) = P(A) × P(B).

Conditional probabilities are not symmetric, and confusing the two directions is one of the most common and costly reasoning errors. In the screening example, P(positive | disease) = 0.90 is the sensitivity. P(disease | positive) is what the patient wants to know, and it is 0.154. Courts have seen this mistake too, under the name "prosecutor's fallacy": the probability of the evidence given innocence is not the probability of innocence given the evidence.

**Bayes' rule** connects the two directions:

P(D | +) = P(+ | D) × P(D) ÷ P(+)

Symbol by symbol: P(D) is the **prior**, the chance of disease before the test (0.01, the prevalence). P(+ | D) is the sensitivity (0.90). P(+) is the overall chance of a positive, which adds up both ways of getting one: P(+ | D) P(D) + P(+ | no D) P(no D) = 0.90 × 0.01 + 0.05 × 0.99 = 0.009 + 0.0495 = 0.0585. So P(D | +) = 0.009 ÷ 0.0585 ≈ 0.154, exactly the natural-frequency answer.

The same structure appears in fraud alerts, spam filters, quality inspection and predictive maintenance. Whenever the thing you are looking for is rare, expect most alerts to be false alarms unless the false-positive rate is tiny.`,
        check: { q: 'A fraud model flags 2% of legitimate transactions and catches 80% of fraud. Fraud is 0.1% of transactions. Roughly what share of flagged transactions are actually fraud?', options: ['80%', 'About 50%', 'About 4%', '0.1%'], answer: 2, why: 'Per 100,000 transactions: 100 are fraud and 80 are flagged; 99,900 are legitimate and 1,998 are flagged. 80 ÷ (80 + 1,998) ≈ 0.038, about 4%.' } },

      { h: 'Distributions: binomial and normal', md: `A **random variable** is a quantity whose value depends on chance: the number of no-shows in tomorrow's clinic, a patient's blood pressure, the time until a parcel arrives. Its **distribution** says which values are possible and how likely each is. Two distributions carry most of introductory statistics.

**The binomial distribution** counts successes in n independent trials, each with the same success probability p. Tomorrow's clinic has 20 booked patients, each with a 10% chance of not turning up, independently. The number of no-shows X follows a binomial distribution with n = 20 and p = 0.1.

P(X = k) = C(n, k) × pᵏ × (1 − p)ⁿ⁻ᵏ

Here C(n, k) counts the ways to choose which k of the n patients are the no-shows, pᵏ is the chance those k all miss, and (1 − p)ⁿ⁻ᵏ the chance the others all attend. For k = 0: C(20, 0) = 1, so P(X = 0) = 0.9²⁰ ≈ 0.122. There is only about a 12% chance that everyone turns up. The mean is n × p = 2 no-shows and the variance n × p × (1 − p) = 1.8. Now suppose the clinic books 20 patients for 16 places. It is over capacity whenever fewer than 4 patients miss, that is when X ≤ 3. Summing the formula for k = 0 to 3 gives P(X ≤ 3) ≈ 0.87, so this clinic would be over capacity on about 87% of days. That is far too many: the expected 2 no-shows cannot cover 4 extra bookings. Booking 18 for 16 places needs only 2 no-shows, and the same sum (with n = 18) gives over capacity on about 45% of days. Airlines and clinics run exactly this calculation, for each possible number of extra bookings, to choose a level they can live with.

**The normal distribution** is the symmetric bell curve described by two numbers: its mean μ (the centre) and standard deviation σ (the spread). Its useful landmarks are the **68-95-99.7 rule**: about 68% of values lie within 1σ of the mean, 95% within about 2σ (more precisely 1.96σ), and 99.7% within 3σ. Many measurements are roughly normal: heights, measurement errors, blood pressure in a healthy population.

Many are not. Waiting times, incomes, claim sizes, lengths of stay and web session durations are right-skewed, as you saw in lesson ds-1-3. Do not assume normality for raw data without looking. The reason the normal distribution matters so much anyway is not that data are normal; it is that **averages** are, approximately, as the next sections show.`,
        check: { q: 'Systolic blood pressure in a population is roughly normal with mean 120 and SD 10. About what share of people are above 140?', options: ['About 50%', 'About 16%', 'About 2.5%', 'About 0.1%'], answer: 2, why: '140 is 2 SD above the mean. About 95% lie within 2 SD, so about 5% lie outside, split equally between the tails: about 2.5% above 140.' } },

      { h: 'Samples, populations and sampling error', md: `You almost never measure everyone. A survey asks 1,000 customers, a trial enrols 300 patients, an A/B test runs for two weeks. The **population** is the group you want to learn about; the **sample** is the group you actually measured. A number describing the population (the true average delivery time, the true readmission rate) is a **parameter**. The corresponding number computed from your sample is a **statistic**, or an **estimate**.

Two different things can make the estimate wrong.

**Bias** is a systematic error that does not shrink with more data. If the satisfaction survey goes only to customers who completed an order, it misses everyone who gave up at checkout. A billion such responses would still describe the wrong population. Typical sources: who is reachable, who agrees to take part (non-response), who survives long enough to be measured (survivorship), and measurements taken differently in different groups. More data does not fix bias; better design does.

**Sampling error** is the random variation you get because a sample is only part of the population. Draw another random sample of 1,000 customers and the average will be slightly different. Unlike bias, sampling error **does** shrink with larger samples, and, crucially, it can be measured.

Imagine repeating your study many times, each time with a fresh random sample of the same size, and recording the sample mean each time. The distribution of those means is called the **sampling distribution** of the mean. Its standard deviation has a special name, the **standard error** (SE):

SE = σ ÷ √n

where σ is the standard deviation of individual values in the population and n is the sample size. In practice σ is unknown, so you plug in the sample standard deviation s. Notice the square root: to halve the standard error you need four times the data. Going from 100 to 400 customers halves your uncertainty; going from 400 to 1,600 halves it again. This square-root law explains why the last bit of precision is always the most expensive.

Do not confuse the two spreads. The standard deviation describes how much **individuals** vary; the standard error describes how much the **estimate** would vary between repeated samples.`,
        check: { q: 'Individual delivery times have SD 2 days. What is the standard error of the mean for a random sample of 100 orders?', options: ['2 days', '0.2 days', '0.02 days', '20 days'], answer: 1, why: 'SE = σ ÷ √n = 2 ÷ √100 = 2 ÷ 10 = 0.2 days.' } },

      { h: 'The central limit theorem', md: `Here is the result that makes the rest of applied statistics work. The **central limit theorem** (CLT) says: if you take random samples of size n from almost any population with a finite standard deviation, the distribution of the sample mean becomes approximately normal as n grows, centred on the population mean μ, with standard deviation σ ÷ √n. This holds **even when the individual values are far from normal**.

The figure shows it with simulated delivery times. Individual deliveries follow a strongly right-skewed distribution with mean 3 days and SD 3 days: most parcels come quickly, a few take a very long time. Now repeatedly draw 5 orders and average them. The distribution of those averages is still skewed but already much narrower (SD 3 ÷ √5 ≈ 1.34) and more hump-shaped. Average 30 orders at a time and the distribution of averages is close to a symmetric bell centred on 3 with SD 3 ÷ √30 ≈ 0.55.

You can check this yourself in a few lines, and you should, because simulation is the fastest way to build intuition for statistics:

~~~python
import numpy as np
rng = np.random.default_rng(1)
pop = rng.exponential(scale=3, size=100_000)     # skewed: mean 3, SD 3
for n in (1, 5, 30):
    means = rng.choice(pop, size=(5000, n)).mean(axis=1)   # 5,000 samples of size n
    print(n, round(means.mean(), 2), round(means.std(), 2), round(pop.std() / np.sqrt(n), 2))
# 1 3.0 3.01 2.97
# 5 2.98 1.31 1.33
# 30 2.98 0.54 0.54
~~~

The simulated standard deviation of the means matches σ ÷ √n closely in every row.

How large must n be? There is no universal number. For mildly skewed data, 30 is a common rule of thumb; for very skewed data (insurance claims, with rare enormous values) you may need hundreds. The CLT also needs the observations to be roughly independent: thirty readings from the same patient on the same morning are not thirty independent samples.

Why does this matter? Because once you know the sampling distribution is approximately normal with a known standard error, you can say how far your estimate is likely to be from the truth. That is exactly what a confidence interval does.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><polygon points="30.0,230 30.4,80.0 31.9,84.1 33.4,88.2 34.9,92.1 36.4,95.9 37.9,99.6 39.4,103.2 40.9,106.7 42.4,110.1 43.9,113.4 45.5,116.6 47.0,119.7 48.5,122.7 50.0,125.7 51.5,128.6 53.0,131.4 54.5,134.1 56.0,136.7 57.5,139.3 59.0,141.8 60.6,144.2 62.1,146.6 63.6,148.9 65.1,151.1 66.6,153.3 68.1,155.4 69.6,157.5 71.1,159.5 72.6,161.4 74.1,163.3 75.6,165.2 77.2,166.9 78.7,168.7 80.2,170.4 81.7,172.0 83.2,173.6 84.7,175.2 86.2,176.7 87.7,178.2 89.2,179.6 90.7,181.0 92.3,182.3 93.8,183.6 95.3,184.9 96.8,186.2 98.3,187.4 99.8,188.5 101.3,189.7 102.8,190.8 104.3,191.9 105.8,192.9 107.3,193.9 108.9,194.9 110.4,195.9 111.9,196.8 113.4,197.8 114.9,198.7 116.4,199.5 117.9,200.4 119.4,201.2 120.9,202.0 122.4,202.7 124.0,203.5 125.5,204.2 127.0,204.9 128.5,205.6 130.0,206.3 131.5,207.0 133.0,207.6 134.5,208.2 136.0,208.8 137.5,209.4 139.0,210.0 140.6,210.5 142.1,211.0 143.6,211.6 145.1,212.1 146.6,212.6 148.1,213.1 149.6,213.5 151.1,214.0 152.6,214.4 154.1,214.8 155.7,215.3 157.2,215.7 158.7,216.1 160.2,216.4 161.7,216.8 163.2,217.2 164.7,217.5 166.2,217.9 167.7,218.2 169.2,218.5 170.8,218.9 172.3,219.2 173.8,219.5 175.3,219.8 176.8,220.0 178.3,220.3 179.8,220.6 181.3,220.8 182.8,221.1 184.3,221.3 185.8,221.6 187.4,221.8 188.9,222.0 190.4,222.3 191.9,222.5 193.4,222.7 194.9,222.9 196.4,223.1 197.9,223.3 199.4,223.4 200.9,223.6 202.5,223.8 204.0,224.0 205.5,224.1 207.0,224.3 208.5,224.5 210.0,224.6 210.0,230" fill="var(--fig-accent)" fill-opacity="0.3" stroke="currentColor"/><path d="M30 230L210 230"/><path d="M30.0 230L30.0 235"/><text x="30.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">0</text><path d="M84.0 230L84.0 235"/><text x="84.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">3</text><path d="M138.0 230L138.0 235"/><text x="138.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">6</text><path d="M192.0 230L192.0 235"/><text x="192.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">9</text><path d="M84.0 70L84.0 230" stroke="var(--fig-accent-2)" stroke-width="2" stroke-dasharray="5 3"/><text x="120.0" y="40" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Population (skewed)</text><text x="120.0" y="58" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">SD 3.00</text><polygon points="235.0,230 235.4,230.0 236.9,230.0 238.4,229.8 239.9,229.1 241.4,227.8 242.9,225.6 244.4,222.3 245.9,217.8 247.4,212.2 248.9,205.5 250.5,197.9 252.0,189.5 253.5,180.5 255.0,171.0 256.5,161.4 258.0,151.7 259.5,142.2 261.0,133.1 262.5,124.4 264.0,116.3 265.6,108.9 267.1,102.3 268.6,96.5 270.1,91.6 271.6,87.6 273.1,84.4 274.6,82.1 276.1,80.7 277.6,80.0 279.1,80.1 280.6,80.9 282.2,82.3 283.7,84.3 285.2,86.9 286.7,89.9 288.2,93.3 289.7,97.0 291.2,101.1 292.7,105.4 294.2,109.8 295.7,114.4 297.3,119.1 298.8,123.9 300.3,128.7 301.8,133.5 303.3,138.2 304.8,142.9 306.3,147.5 307.8,152.0 309.3,156.4 310.8,160.6 312.3,164.7 313.9,168.7 315.4,172.5 316.9,176.1 318.4,179.6 319.9,182.9 321.4,186.0 322.9,189.0 324.4,191.9 325.9,194.5 327.4,197.1 329.0,199.4 330.5,201.7 332.0,203.8 333.5,205.8 335.0,207.6 336.5,209.3 338.0,210.9 339.5,212.4 341.0,213.8 342.5,215.1 344.0,216.3 345.6,217.4 347.1,218.4 348.6,219.4 350.1,220.3 351.6,221.1 353.1,221.8 354.6,222.5 356.1,223.2 357.6,223.8 359.1,224.3 360.7,224.8 362.2,225.3 363.7,225.7 365.2,226.1 366.7,226.4 368.2,226.7 369.7,227.0 371.2,227.3 372.7,227.6 374.2,227.8 375.8,228.0 377.3,228.2 378.8,228.3 380.3,228.5 381.8,228.6 383.3,228.8 384.8,228.9 386.3,229.0 387.8,229.1 389.3,229.2 390.8,229.2 392.4,229.3 393.9,229.4 395.4,229.4 396.9,229.5 398.4,229.5 399.9,229.6 401.4,229.6 402.9,229.7 404.4,229.7 405.9,229.7 407.5,229.8 409.0,229.8 410.5,229.8 412.0,229.8 413.5,229.8 415.0,229.9 415.0,230" fill="var(--fig-accent)" fill-opacity="0.3" stroke="currentColor"/><path d="M235 230L415 230"/><path d="M235.0 230L235.0 235"/><text x="235.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">0</text><path d="M289.0 230L289.0 235"/><text x="289.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">3</text><path d="M343.0 230L343.0 235"/><text x="343.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">6</text><path d="M397.0 230L397.0 235"/><text x="397.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">9</text><path d="M289.0 70L289.0 230" stroke="var(--fig-accent-2)" stroke-width="2" stroke-dasharray="5 3"/><text x="325.0" y="40" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Means of n = 5</text><text x="325.0" y="58" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">SD 1.34</text><polygon points="440.0,230 440.4,230.0 441.9,230.0 443.4,230.0 444.9,230.0 446.4,230.0 447.9,230.0 449.4,230.0 450.9,230.0 452.4,230.0 453.9,230.0 455.5,230.0 457.0,230.0 458.5,230.0 460.0,230.0 461.5,230.0 463.0,229.9 464.5,229.8 466.0,229.5 467.5,228.8 469.0,227.6 470.6,225.5 472.1,222.1 473.6,217.1 475.1,210.0 476.6,200.6 478.1,189.0 479.6,175.3 481.1,160.0 482.6,143.9 484.1,127.9 485.6,113.0 487.2,100.0 488.7,89.9 490.2,83.1 491.7,80.0 493.2,80.6 494.7,84.6 496.2,91.6 497.7,100.9 499.2,112.0 500.7,124.2 502.3,136.8 503.8,149.3 505.3,161.2 506.8,172.3 508.3,182.3 509.8,191.1 511.3,198.8 512.8,205.2 514.3,210.6 515.8,214.9 517.3,218.5 518.9,221.3 520.4,223.5 521.9,225.2 523.4,226.4 524.9,227.4 526.4,228.1 527.9,228.7 529.4,229.1 530.9,229.3 532.4,229.5 534.0,229.7 535.5,229.8 537.0,229.9 538.5,229.9 540.0,229.9 541.5,230.0 543.0,230.0 544.5,230.0 546.0,230.0 547.5,230.0 549.0,230.0 550.6,230.0 552.1,230.0 553.6,230.0 555.1,230.0 556.6,230.0 558.1,230.0 559.6,230.0 561.1,230.0 562.6,230.0 564.1,230.0 565.7,230.0 567.2,230.0 568.7,230.0 570.2,230.0 571.7,230.0 573.2,230.0 574.7,230.0 576.2,230.0 577.7,230.0 579.2,230.0 580.8,230.0 582.3,230.0 583.8,230.0 585.3,230.0 586.8,230.0 588.3,230.0 589.8,230.0 591.3,230.0 592.8,230.0 594.3,230.0 595.8,230.0 597.4,230.0 598.9,230.0 600.4,230.0 601.9,230.0 603.4,230.0 604.9,230.0 606.4,230.0 607.9,230.0 609.4,230.0 610.9,230.0 612.5,230.0 614.0,230.0 615.5,230.0 617.0,230.0 618.5,230.0 620.0,230.0 620.0,230" fill="var(--fig-accent)" fill-opacity="0.3" stroke="currentColor"/><path d="M440 230L620 230"/><path d="M440.0 230L440.0 235"/><text x="440.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">0</text><path d="M494.0 230L494.0 235"/><text x="494.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">3</text><path d="M548.0 230L548.0 235"/><text x="548.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">6</text><path d="M602.0 230L602.0 235"/><text x="602.0" y="249" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">9</text><path d="M494.0 70L494.0 230" stroke="var(--fig-accent-2)" stroke-width="2" stroke-dasharray="5 3"/><text x="530.0" y="40" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Means of n = 30</text><text x="530.0" y="58" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">SD 0.55</text><text x="320" y="285" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">delivery time in days; dashed line = mean of 3 in every panel</text></svg>', caption: 'The central limit theorem, simulated. Left: individual delivery times are strongly right-skewed (mean 3, SD 3). Middle: averages of 5 orders are narrower and less skewed. Right: averages of 30 orders are close to a normal curve centred on 3 with SD 3 ÷ √30 ≈ 0.55. Each curve is scaled to the same height.' },
        check: { q: 'Which statement about the central limit theorem is correct?', options: ['With enough data, individual values become normally distributed', 'The distribution of the sample mean becomes approximately normal as the sample size grows, even if individual values are skewed', 'It only applies when the population is normal', 'It means the sample mean always equals the population mean'], answer: 1, why: 'The CLT is about the distribution of averages across repeated samples. Individual values keep whatever shape they have.' } },

      { h: 'Confidence intervals for a mean', md: `A **confidence interval** (CI) gives a range of plausible values for a parameter, based on your sample. The common 95% interval for a mean is

x̄ ± t × s ÷ √n

where x̄ is the sample mean, s ÷ √n is the estimated standard error, and t is a critical value from the t distribution with n − 1 degrees of freedom. For large samples t is very close to 1.96, the normal value that captures 95%. For small samples t is larger, widening the interval to account for the extra uncertainty from estimating σ with s. With n = 10, t ≈ 2.262.

Work an example. Ten patients try a new blood pressure medication; their reductions in systolic pressure (mmHg) are 12, 8, 15, 5, 10, 9, 14, 7, 11, 9.

- Mean: 100 ÷ 10 = 10.
- Deviations from 10: 2, −2, 5, −5, 0, −1, 4, −3, 1, −1. Squares: 4, 4, 25, 25, 0, 1, 16, 9, 1, 1, summing to 86.
- Sample variance: 86 ÷ 9 ≈ 9.56, so s ≈ 3.09.
- Standard error: 3.09 ÷ √10 ≈ 0.978.
- Margin: 2.262 × 0.978 ≈ 2.21.
- 95% CI: 10 ± 2.21, roughly **7.8 to 12.2 mmHg**.

**What the 95% means.** It is a statement about the procedure: if you repeated the study many times and built an interval each time in this way, about 95% of those intervals would contain the true average reduction. It is not quite right to say "there is a 95% probability the true value is in this particular interval"; in the classical framework the true value is fixed and the interval is what varies. In practice, read it as "values between 7.8 and 12.2 are consistent with the data; values far outside are not".

**What it does not mean.** It is not the range where 95% of individual patients fall. Individual reductions ranged from 5 to 15, much wider than the interval for the mean. It also says nothing about bias: if the ten patients were unusually motivated volunteers, the interval is precisely wrong. And with no control group, a 10-point drop could partly reflect patients being measured on a calm day or regression to the mean, which is why trials compare against a placebo group.`,
        check: { q: 'A 95% CI for average basket value is £41 to £45. Which interpretation is correct?', options: ['95% of customers spend between £41 and £45', 'The procedure that produced this interval captures the true average in about 95% of repeated samples', 'The true average is definitely £43', 'There is a 5% chance the data are wrong'], answer: 1, why: 'A confidence interval describes uncertainty about the population average, and its 95% refers to the long-run success rate of the method. Individual baskets vary far more widely.' } },

      { h: 'Proportions, differences and the bootstrap', md: `Many business and clinical metrics are **proportions**: readmission rate, conversion rate, response rate. For a proportion p̂ (the sample share) from n independent cases, the standard error is

SE = √( p̂ × (1 − p̂) ÷ n )

and the approximate 95% interval is p̂ ± 1.96 × SE. Suppose 48 of 400 discharged patients were readmitted within 30 days: p̂ = 0.12, SE = √(0.12 × 0.88 ÷ 400) ≈ 0.0162, margin ≈ 0.032. The interval is about **8.8% to 15.2%**. A hospital that reports "12% readmissions" from 400 patients should know that the true rate could plausibly be anywhere in that range, which matters when it is compared with a national target. The approximation works well when both n × p̂ and n × (1 − p̂) are at least about 10; for rarer events use more exact methods.

For a **difference between two independent proportions** (treatment versus control, variant versus control), the standard errors combine as SE = √( SE₁² + SE₂² ). You will use this in the case study.

**The bootstrap** is a general, simulation-based way to get an interval for almost any statistic (a median, a ratio, a 90th percentile) without a formula. The idea, due to Bradley Efron (1979): treat your sample as a stand-in for the population, draw many **resamples** of the same size **with replacement** from it, compute the statistic on each, and use the middle 95% of those values as the interval.

~~~python
import numpy as np
x = np.array([12, 8, 15, 5, 10, 9, 14, 7, 11, 9])
rng = np.random.default_rng(0)
boot = rng.choice(x, size=(5000, len(x)), replace=True).mean(axis=1)
print(np.percentile(boot, [2.5, 97.5]))    # about [8.2 11.8]
~~~

Compare with the t interval of 7.8 to 12.2. The bootstrap interval is narrower, and that is a known weakness: with very small samples, a simple percentile bootstrap tends to understate uncertainty, because the resamples are, on average, slightly less variable than the one sample you have, and that sample itself rarely shows the population's full tails. With hundreds of observations the two methods usually agree closely, and the bootstrap's flexibility makes it a workhorse in industry, where you often need an interval for a median delivery time or a revenue-per-visitor ratio that has no simple formula.`,
        check: { q: 'Why does the bootstrap resample with replacement?', options: ['To make the code faster', 'So each resample differs from the original sample, mimicking the variation of drawing new samples from the population', 'Because sampling without replacement is biased', 'To remove outliers'], answer: 1, why: 'Sampling n values without replacement from n values just reproduces the original sample. With replacement, some values repeat and others are left out, so each resample varies the way fresh samples would.' } },

      { h: 'Pitfalls and where this is used', md: `**Pitfalls to watch for.**

- **Ignoring dependence.** Standard errors assume independent observations. Ten visits by the same customer, repeated measurements on the same patient, or patients clustered within hospitals all carry less information than the same number of independent cases. Analyse at the right unit (customer, patient) or use methods built for clustered data.
- **Treating overlapping intervals as "no difference".** Two 95% intervals can overlap slightly even when the difference between the groups is clearly non-zero. Compute an interval for the difference itself.
- **Equating "statistically significant" with "important".** With a million users, a 0.1-point difference in conversion (5.0% against 5.1%, half a million users per group) can be statistically clear and still too small to pay for the change. With 40 patients, a clinically large effect can have an interval that includes zero. Always look at the size of the effect and its interval, not only whether the interval excludes zero.
- **Peeking.** Checking an A/B test every day and stopping the moment the interval excludes zero inflates false positives considerably. Decide the sample size in advance, or use methods designed for continuous monitoring.
- **Forgetting the base rate.** As the screening example showed, P(evidence | hypothesis) is not P(hypothesis | evidence).

**Where you will use this.** In medicine: interpreting diagnostic test performance, reporting outcome rates with intervals for audit and quality comparisons, planning trial sizes, and reading the confidence intervals that every clinical paper reports. In business: A/B tests of web pages, prices and emails; survey estimates of customer satisfaction; demand forecasts with prediction ranges; quality control in manufacturing; and fraud and risk alerts where base rates dominate. In machine learning, the same ideas reappear when you ask whether model A really beats model B on a test set of 2,000 cases, or whether the difference is within sampling error.

The next lesson in this track, ds-2-1, builds on these foundations with hypothesis tests, p-values, power and experiment design.`,
      },
    ],
    caseStudy: { title: 'Reading an A/B test honestly', domain: 'business', md: `An online retailer tests a redesigned checkout page. Visitors are randomly assigned to the current page (control) or the new one (variant), and the metric is conversion: the share of visitors who complete a purchase.

**First test.** After a week, each arm has 4,000 visitors. Control converts 200 (5.0%) and the variant 240 (6.0%). The difference is 1.0 percentage point. Its standard error combines the two arms:

SE = √( 0.05 × 0.95 ÷ 4,000 + 0.06 × 0.94 ÷ 4,000 ) = √( 0.00001188 + 0.00001410 ) ≈ 0.0051.

The 95% interval for the difference is 0.010 ± 1.96 × 0.0051 = 0.010 ± 0.010, roughly **0.0 to 2.0 percentage points**. The lower end touches zero. The data are consistent with a useful improvement, but also with almost none.

**Planning a proper test.** The product manager had said that a 1-point lift would justify the engineering cost of the new page. A standard sample-size approximation for detecting a difference between 5% and 6% with 95% confidence and 80% power is n ≈ (1.96 + 0.84)² × (0.05 × 0.95 + 0.06 × 0.94) ÷ 0.01² ≈ 8,150 visitors per arm. The first test had less than half that, so its inconclusive interval was predictable. The team agreed in advance to run until each arm reached 8,200 visitors and not to stop early.

**Second test.** With 8,200 per arm, control converts 410 (5.0%) and the variant 492 (6.0%). The standard error is now about 0.0036, and the 95% interval for the difference is 0.010 ± 0.007, roughly **0.3 to 1.7 percentage points**. The interval excludes zero, and its whole range is positive.

**Turning it into a decision.** The site gets about 200,000 visitors a month with an average order value of £40. At the point estimate, 1 extra percentage point means about 2,000 extra orders, roughly £80,000 more revenue per month. At the cautious lower bound of 0.3 points it is about 600 orders, roughly £24,000. Both exceed the one-off cost of the redesign, so the decision is robust to the uncertainty. The team shipped the new page and kept monitoring conversion for the next quarter to confirm the effect held.

The lesson is not that the second test "worked" and the first "failed". Both were read correctly: the first said "not enough evidence yet", the second said "a positive effect of between about 0.3 and 1.7 points".`,
    },
    mistakes: [
      'Confusing P(positive | disease) with P(disease | positive). Use natural frequencies (imagine 10,000 people) and include the base rate.',
      'Assuming raw data are normal because "statistics needs normality". Look at the distribution; the normal approximation usually applies to averages, via the CLT, not to individual values.',
      'Mixing up standard deviation and standard error. SD describes individuals; SE describes the precision of an estimate and shrinks with √n.',
      'Reading a 95% confidence interval as the range of 95% of individual values, or as a guarantee. It is a range of plausible values for the parameter under the assumptions, and it ignores bias.',
      'Stopping an A/B test as soon as it looks significant. Fix the sample size in advance from the smallest effect worth detecting.',
      'Treating many observations from the same person or site as independent, which makes intervals far too narrow. Analyse at the level of the independent unit.',
    ],
    interview: [
      { q: 'A test has 99% sensitivity and 99% specificity for a condition with 0.1% prevalence. A person tests positive. What is the probability they have the condition?', a: 'Out of 100,000 people, 100 have it and 99 test positive. Of the 99,900 without it, 1% (999) test positive. So P(condition | positive) = 99 ÷ (99 + 999) ≈ 9%. Despite an excellent test, most positives are false because the condition is rare, which is why confirmatory testing matters.' },
      { q: 'Explain the central limit theorem to a product manager.', a: 'If you average enough independent observations, the average behaves predictably: across repeated samples it follows a bell curve around the true value, and its spread shrinks with the square root of the sample size. That holds even if individual values, like order sizes, are very skewed. It is why we can put a margin of error on an average conversion rate or basket size.' },
      { q: 'What is the difference between standard deviation and standard error?', a: 'Standard deviation measures how spread out individual observations are. Standard error measures how much an estimate, such as a sample mean, would vary between repeated samples; for a mean it is SD ÷ √n. Collecting more data does not change the SD of individuals, but it does shrink the SE.' },
      { q: 'How would you interpret a 95% confidence interval of [-0.2%, 1.8%] for the lift in an A/B test?', a: 'The data are consistent with anything from a small loss to a lift of nearly 2 points, so we cannot rule out no effect. I would check whether the test reached its planned sample size; if it did, the honest summary is that any effect is likely below 2 points. The decision then depends on whether a lift in that range would be worth the cost, and on whether a larger test is affordable.' },
      { q: 'When would you use a bootstrap instead of a formula-based interval?', a: 'When the statistic has no convenient standard-error formula, such as a median, a percentile or a ratio of two means, or when the distribution is awkward. It needs a reasonably large sample that represents the population, and independent observations, or a resampling scheme that respects clusters, such as resampling whole customers rather than individual orders.' },
    ],
    keyPoints: [
      'Conditional probability is directional; Bayes\' rule, or natural frequencies, links P(evidence | condition) to P(condition | evidence), and base rates dominate for rare events.',
      'The binomial distribution counts successes in independent trials; the normal distribution is described by mean and SD, with the 68-95-99.7 rule.',
      'Bias does not shrink with more data; sampling error does, and the standard error σ ÷ √n measures it.',
      'The central limit theorem makes sample means approximately normal for large enough n, whatever the shape of individual values.',
      'A 95% CI for a mean is x̄ ± t × s ÷ √n; for a proportion p̂ ± 1.96 × √(p̂(1 − p̂) ÷ n); for a difference, combine the SEs.',
      'The bootstrap gives intervals for almost any statistic by resampling with replacement, but understates uncertainty in very small samples.',
      'Judge results by effect size and interval, not by "significant or not", and plan sample sizes before running experiments.',
    ],
    quiz: [
      { q: 'P(A) = 0.3 and P(B) = 0.5, and A and B are independent. What is P(A and B)?', options: ['0.8', '0.15', '0.2', '0.65'], answer: 1, why: 'For independent events P(A and B) = P(A) × P(B) = 0.3 × 0.5 = 0.15.' },
      { q: 'A clinic has 10 appointments, each with an independent 20% no-show chance. What is the expected number of no-shows?', options: ['1', '2', '5', '0.2'], answer: 1, why: 'For a binomial distribution the mean is n × p = 10 × 0.2 = 2.' },
      { q: 'You quadruple the sample size. What happens to the standard error of the mean?', options: ['It is divided by 4', 'It is halved', 'It stays the same', 'It doubles'], answer: 1, why: 'SE = σ ÷ √n, and √4 = 2, so the SE is halved.' },
      { q: 'A survey of 1 million app users finds high satisfaction, but only users who opened the app last week were asked. What is the main problem?', options: ['Sampling error is too large', 'Selection bias that a larger sample cannot fix', 'The CLT does not apply', 'The confidence interval is too narrow to compute'], answer: 1, why: 'Users who left or rarely open the app were excluded. That is bias in who was sampled; more responses from the same group would not remove it.' },
      { q: 'A sample of 100 has mean 50 and SD 20. What is an approximate 95% CI for the population mean?', options: ['50 ± 39.2', '50 ± 3.92', '50 ± 0.39', '50 ± 20'], answer: 1, why: 'SE = 20 ÷ √100 = 2. The margin is about 1.96 × 2 = 3.92, so roughly 46.1 to 53.9.' },
      { q: '30 of 200 surveyed patients report a side effect. What is the approximate standard error of the proportion?', options: ['0.025', '0.15', '0.0013', '0.25'], answer: 0, why: 'p̂ = 0.15, SE = √(0.15 × 0.85 ÷ 200) = √0.0006375 ≈ 0.025.' },
      { q: 'Two groups\' 95% confidence intervals overlap slightly. What can you conclude?', options: ['There is definitely no difference', 'The difference might still be clearly non-zero; compute an interval for the difference itself', 'The groups are identical', 'The study is invalid'], answer: 1, why: 'Overlap of separate intervals is a conservative check. The interval for the difference, which combines the SEs, is the correct comparison.' },
      { q: 'Why can a percentile bootstrap interval be too narrow for a sample of 8 values?', options: ['Because it uses the normal distribution', 'Because resamples are on average a little less variable than the small sample, which itself misses the tails', 'Because it samples without replacement', 'Because it ignores the mean'], answer: 1, why: 'The bootstrap treats the sample as the population. With very few values, that stand-in misses the tails of the real population, so the resampled spread underestimates the true uncertainty.' },
    ],
    practice: { type: 'code',
      prompt: `Write three functions for confidence intervals with NumPy. Each returns a tuple (low, high) of floats.

1. **mean_ci(x, crit=1.96)**: interval for the mean, x̄ ± crit × s ÷ √n, where s is the **sample** standard deviation (np.std with ddof=1). Pass crit=2.262 for the lesson's ten blood pressure patients.
2. **prop_ci(successes, n, z=1.96)**: interval for a proportion, p̂ ± z × √(p̂(1 − p̂) ÷ n).
3. **bootstrap_mean_ci(x, n_boot=2000, seed=0)**: create rng = np.random.default_rng(seed), draw rng.choice(x, size=(n_boot, len(x)), replace=True), take the mean of each row, and return the 2.5th and 97.5th percentiles (np.percentile).

The tests use the lesson's numbers (expect about 7.79 to 12.21 for the patients, and 8.8% to 15.2% for 48 readmissions out of 400) and check that on a large skewed sample the bootstrap and formula intervals agree.`,
      starter: `import numpy as np

def mean_ci(x, crit=1.96):
    pass

def prop_ci(successes, n, z=1.96):
    pass

def bootstrap_mean_ci(x, n_boot=2000, seed=0):
    pass
`,
      tests: `import numpy as np
x = np.array([12, 8, 15, 5, 10, 9, 14, 7, 11, 9])
lo, hi = mean_ci(x, crit=2.262)
assert abs(lo - 7.789) < 0.01 and abs(hi - 12.211) < 0.01, (lo, hi)
lo2, hi2 = mean_ci(x)
assert hi2 - lo2 < hi - lo, "a smaller critical value must give a narrower interval"
pl, ph = prop_ci(48, 400)
assert abs(pl - 0.0882) < 0.001 and abs(ph - 0.1518) < 0.001, (pl, ph)
assert prop_ci(0, 50) == (0.0, 0.0)
b1 = bootstrap_mean_ci(x, seed=0); b2 = bootstrap_mean_ci(x, seed=0)
assert b1 == b2, "same seed must give the same interval"
assert b1[0] < x.mean() < b1[1]
big = np.random.default_rng(5).exponential(3, size=2000)
f = mean_ci(big); b = bootstrap_mean_ci(big, n_boot=2000, seed=1)
assert abs(f[0] - b[0]) < 0.05 and abs(f[1] - b[1]) < 0.05, (f, b)
assert all(isinstance(v, float) for v in (lo, hi, pl, ph, b1[0], b1[1]))
print('All tests passed!')`,
    },
    reading: [
      { title: 'The Art of Statistics: Learning from Data', by: 'David Spiegelhalter', note: 'Probability, sampling, the bootstrap and confidence intervals explained through real medical and social examples, with almost no algebra.' },
      { title: 'Naked Statistics', by: 'Charles Wheelan', note: 'An entertaining, non-technical introduction to the central limit theorem, sampling and inference.' },
      { title: 'OpenIntro Statistics', by: 'David Diez, Mine Çetinkaya-Rundel and Christopher Barr', note: 'A free, rigorous introductory textbook; the chapters on distributions and foundations for inference match this lesson.' },
      { title: 'Practical Statistics for Data Scientists', by: 'Peter Bruce, Andrew Bruce and Peter Gedeck', note: 'Short, applied chapters on sampling distributions, the bootstrap and A/B testing with Python examples.' },
    ],
  },
};
