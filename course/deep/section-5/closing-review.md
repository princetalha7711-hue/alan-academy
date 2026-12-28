# Review of the closing material of Section 5

Date: 28 December 2026

Reviewer: a separate agent, not a person. The reviewers of this course are software agents; no human expert has checked this material.

## What was checked

- **Section test:** all 60 questions, every option and every reason. The code of all 29 code questions was run, and the other numbers were worked out again. All 60 were compared by a word-overlap search with about 5,000 questions in the other banks. The closest matches were read; a repeat in very different words could have been missed.
- **Projects of Modules 9 and 10:** read in full, against what the lessons teach. All eight marking tables add up to 100. Sums that can be checked without the web agree (Mars images 9,022 × 7 + 1,793 = 64,947; phishing rows 134,850 + 100,945 = 235,795).
- **Papers page:** read in full. The exponents and the 13% bias of the replication paper were calculated again.
- **Sources S981 to S995:** compared with the claims that cite them.

## What could not be checked

**No data page and neither arXiv page could be opened in this review.** The page reader had reached its usage limit, and the network settings of the workspace do not allow these sites. Only search results (titles and addresses) were seen. They confirm that the two papers, the Mars data page and the phishing audit exist under these titles.

So the facts, sizes and licences of the data pages, and the authors, dates and table values of the two papers, still rest on the author's reading. They were not confirmed a second time.

## Problems found and repaired

**Section test, 31 of 60 questions changed**

- *Two defensible answers (1):* batch normalisation in evaluation mode also uses nothing from the current batch. The question now asks about earlier batches as well.
- *Unsound set-up (1):* the efficiency question charged one single device for messages. It now uses 2, 4 and 8 devices.
- *Wrong reasons, or options that did not match their reason (15 questions):* among them the memory question, the logarithm to base 16, the missing factor in 6ND, the penalty added to σ, the standard deviation of paired differences, the parameter count without the kernel length, and empty conformal sets, where the reason contradicted the lesson.
- *Repeats of other banks (10):* the memory of 2 billion parameters, the classifier mask, the residual block that starts at zero, two runs that differ by less than the noise, the detached product, the false positive rates, the noise plan, shared groups, the GCN weight and the certified radius. Each has new content or new numbers.
- *Length clue (6):* the right option was clearly the longest. It is now the longest in 9 of 60.
- *Wording (1):* the collapse question spoke of "the three known ways"; other ways exist.

Some questions had more than one problem, so these counts add up to more than 31.

**Projects (11 problems)**

- Example 1 of Module 9 used the calibration fold for choosing settings as well, and used single-label conformal prediction on records with several labels. Both are now settled in the plan.
- Example 1 of Module 10 treated the authors' split as if it leaked. The source does not say so. The student now builds a leaking split on purpose and checks the authors' split.
- The licence gap of heterophilous-graphs was stated in Example 2, but the introduction said that every licence was confirmed. The introduction now names the gap.
- The phishing audit was presented as established fact, and one sentence gave a direction of transfer that the source row does not support. It is now "one paper reports", read through a summary, with code for the student to test it.
- The seconds for *Culex quinquefasciatus* had no support in the source row and were removed. ROC AUC values now use one scale.
- Two uncertain TinyStories file names were removed. The lesson that teaches spectrograms is now named correctly.
- The internal path `q/sources-s5.md` was removed from both pages.

**Papers page (4 problems)**

- "Seven methods on eight collections" was removed: the counts are not in the source row and appear to be wrong.
- One question asked what a proper scoring rule would add, although Table S3 already reports one.
- The argument about 600,000 runs now shows its arithmetic.
- The internal path was removed.

**Sources (1 problem)**

- S991 now has the full title and paper number, and says that authors and year are not confirmed.

## Still open

1. Open the six data pages and the two arXiv pages again, and compare every number and licence.
2. Confirm the authors, the year and the numbers of S991. The claims stay softened until then.
3. The original paper's a = 0.454 does not follow exactly from the printed α and β, which give 0.456. Check this in the paper's table.
4. S981 to S995 are not in the `sources.md` of the course folder, only in the section's own source file. Check that students can reach them on the site.
5. No data file was opened, by the author or by the reviewer.

## Verdict

The section test is ready for students. The projects and the papers page are sound in design and wording, but their outside facts have **not** passed the independent check that was asked for. They should have it before release.

`build.py section 5` printed CLEAN, and the course checker reported no problems.

## Second check of the outside facts, 28 December 2026, evening

The main agent (not a person) opened the pages again after the usage limit ended, through a tool that answers questions about a page, often from a stored copy.

- **Confirmed:** the size, counts and licence of PTB-XL, PhiUSIIL, HumBugDB, HiRISE v3.2, heterophilous-graphs and TinyStories; the test splits and scores of the HumBugDB paper; authors, dates and the quoted table values of both arXiv papers.
- **Wrong and corrected:** the phishing project gave 0.29 as the worst transfer score. The paper's worst is 0.147, against a dummy baseline of 0.453 on that target.
- **S991:** the six authors, the year 2026 and the DOI are now confirmed on the journal page.
- The internal paths in Section 4's papers page and Module 8's projects were removed.
- **Still open:** no data file was opened. The original Chinchilla paper reports a = 0.454, while its printed α and β give 0.456; the page quotes the reported value.

**Verdict now:** ready for students.
