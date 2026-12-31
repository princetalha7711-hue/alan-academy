# DS + AI + ML (v61 + v62 + v63) deployment manifest — deployed live 31 Dec 2026

Built locally 2026-12-30 in `~/workspace/alan-academy-live`; pushed to
main and deployed live 2026-12-31 (alan-v63) after the owner's go.
Remote `main` before the push was alan-v60 (`1d7aaf5`).
Question banks for all three courses are already uploaded encrypted to
Supabase and verified (594 rows / 23,760 questions in total); no bank
upload is part of deployment. Owner review and a real-student pilot are
still pending for all three courses; the course pages say so honestly,
with no job/certificate promise. ML placement cut scores are undefined,
so its placement lesson labels the result advisory only.

## Files that differ from remote main (v60)

| Batch | Files | Bytes |
|---|---:|---:|
| Data Science lessons/data (52 x2) | 104 | 1,874,406 |
| Data Science figures + quiz pictures | 104 | 3,784,084 |
| Artificial Intelligence lessons/data (52 x2) | 104 | 1,383,412 |
| Artificial Intelligence figures + quiz pictures | 87 | 1,327,035 |
| Machine Learning lessons/data (52 x2) | 104 | 1,476,534 |
| Machine Learning figures + quiz pictures | 108 | 7,422,850 |
| Shared: app/API/sw/courses.json/pf-lesson/lesson.js, builders, upload tool, tests, HANDOVER/CLAUDE | 16 | 478,064 |
| This manifest | 1 | (this file) |
| **Total** | **628** | **17,746,385 + manifest** |

## Approval cards: size forces a split

A previous snapshot push of about 9.2 MB / 379 files was rejected
(HTTP 413); the 2.43 MB MLE push succeeded. At 17.7 MB this change will
not fit one snapshot push, so expect several snapshot pushes plus one
Vercel deploy, batched into one owner ask. Safe order (figures before
the lessons/shared files that link to them, shared files last so no
intermediate state points at missing files):

1. DS figures (104 files, 3.78 MB) + AI figures (87 files, 1.33 MB) — 5.11 MB, or split if rejected.
2. ML figures (108 files, 7.42 MB) — split per-module vs `preview/ml/img/` if rejected.
3. DS + AI + ML lessons/data (312 files, 4.73 MB).
4. Shared files + this manifest (17 files, ~0.48 MB) — flips `preview/courses.json`, `js/app.js`, `api/course.js`, `sw.js` (alan-v63).
5. One Vercel production deploy, then verify live: course pages for ds/ai/ml, one lesson each, one server-bank test start/submit, old-slug redirects.

That is 4 snapshot pushes + 1 deploy = 5 approval cards in the safe
plan (3 pushes + 1 deploy if the larger batches are accepted).

## What snapshot push cannot delete

Old preview files stay in the repo until a deletion-capable cleanup:
44 old Data Science files (`preview/ds-<old-slug>.html` + `-data.js`,
22 lessons) and 50 old Machine Learning files (25 lessons). AI had no
old full lessons. Old slugs redirect in `js/app.js` (`OLD_DS`, `OLD_ML`)
and old progress rows are recognised, never deleted. The older
`js/ncourse.js` + `content/nc/` + `img/nc/` orphans from v59 also remain.
