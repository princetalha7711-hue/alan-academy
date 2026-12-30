# ML Engineering (v60) deployment manifest — DO NOT EXECUTE from the integration task

Built locally 2026-12-29 in `~/workspace/alan-academy-live` (v59 working tree).
Nothing here has been pushed, deployed, or uploaded. The coordinator owns
deployment after council. Owner review and a real-student pilot are still
pending; the course page says so honestly, with no job/certificate promise.
Audit of the old material: `course/review/audit-mle-2026-12-29.md`.

## What changed

- New ML Engineering course in the Deep Learning / Python / Spark display:
  52 lessons (`preview/mle-start`, `mle-m<M>-t<T>` x40, `mle-m<M>-end` x10,
  `mle-glossary`, 207 terms), 10 levels in `preview/courses.json` (only the
  `mle` entry changed; ds/ml/dl/python/spark entries byte-identical).
- Builder: `tools/build_mle.py` wrapping the generalised
  `tools/build_python_spark.py`. Rebuild with `python3 tools/build_mle.py`
  (needs `pip install markdown`). Do not rebuild python/spark in this
  deployment, and do not use `course/build.py` (it overwrites courses.json).
- `tools/upload_banks.py`: now knows `mle` (`"mle": "ml-engineering"`,
  expected 3,980) with a repeatable `--course` option; see Bank upload below.
- `api/course.js`: bank-id regex and titles accept `mle`; encryption, shuffle,
  scoring, pass mark 80% and sitting counts unchanged.
- `js/app.js`: `mle` is a server-bank course (course page/catalogue/search/
  continue/next, placement + glossary links, no short-lessons tab); the 17 old
  roadmap slugs redirect to the nearest new lesson (`OLD_MLE`); old
  `#/ncourse/mle/...` links redirect; `study:mle-lifecycle` progress counts as
  `mle-m1-t1` completed. No progress rows are deleted.
- `sw.js`: cache `alan-v59` -> `alan-v60`.
- Tests extended: `tests/nc_test.py`, `tests/course_api_test.mjs`.
- Docs: `HANDOVER.md`, `CLAUDE.md`, this manifest.
- Not changed/deleted: other courses' files, `preview/pf-lesson.js` (builder
  copies it; content identical), old `preview/mle-lifecycle.*`, untrusted
  drafts `course/lessons/mle-*`, short MLE modules in `content/courses.js`
  (hidden by the new course page, still reachable by direct lesson links).

## Files to push (snapshot batches)

A previous all-files snapshot push of about 9.2 MB / 379 files was rejected
(HTTP 413). This change is 212 files / about 2.43 MB
including this manifest, so it should fit in one snapshot push; the grouped
batches below are the safe fallback (each far under the rejected size).
Push in this order so no intermediate state links to missing files:
(1) lesson pages/data + figures, (2) builder/app/API/sw/tests/docs/courses.json
+ this manifest. Or simply one push of everything listed.

| Batch | Files | Bytes |
|---|---:|---:|
| Builder, app, API, service worker, tests, docs (modified/new) | 11 | 371,249 |
| MLE lesson pages and data (new, 52 lessons x2) | 104 | 1,520,997 |
| MLE figures, per-module (new) | 48 | 267,262 |
| MLE quiz pictures, flat (new) | 48 | 267,262 |
| This manifest (`course/review/mle-deploy-manifest.md`) | 1 | (this file) |
| **Total** | **212** | **2,426,770 + manifest** |

### Builder, app, API, service worker, tests, docs (modified/new)

| File | Bytes |
|---|---:|
| `tools/build_python_spark.py` | 29,501 |
| `tools/build_mle.py` | 1,063 |
| `tools/upload_banks.py` | 16,298 |
| `api/course.js` | 8,582 |
| `js/app.js` | 182,785 |
| `sw.js` | 2,682 |
| `tests/nc_test.py` | 8,951 |
| `tests/course_api_test.mjs` | 7,792 |
| `HANDOVER.md` | 40,169 |
| `CLAUDE.md` | 45,865 |
| `preview/courses.json` | 27,561 |
| **Subtotal** | **371,249** |

### MLE lesson pages and data (new, 52 lessons x2)

| File | Bytes |
|---|---:|
| `preview/mle-glossary-data.js` | 402 |
| `preview/mle-glossary.html` | 41,752 |
| `preview/mle-m1-end-data.js` | 737 |
| `preview/mle-m1-end.html` | 18,830 |
| `preview/mle-m1-t1-data.js` | 1,329 |
| `preview/mle-m1-t1.html` | 30,857 |
| `preview/mle-m1-t2-data.js` | 1,330 |
| `preview/mle-m1-t2.html` | 30,258 |
| `preview/mle-m1-t3-data.js` | 1,342 |
| `preview/mle-m1-t3.html` | 29,024 |
| `preview/mle-m1-t4-data.js` | 1,398 |
| `preview/mle-m1-t4.html` | 29,553 |
| `preview/mle-m10-end-data.js` | 1,177 |
| `preview/mle-m10-end.html` | 21,992 |
| `preview/mle-m10-t1-data.js` | 1,497 |
| `preview/mle-m10-t1.html` | 34,739 |
| `preview/mle-m10-t2-data.js` | 1,440 |
| `preview/mle-m10-t2.html` | 30,066 |
| `preview/mle-m10-t3-data.js` | 1,374 |
| `preview/mle-m10-t3.html` | 32,405 |
| `preview/mle-m10-t4-data.js` | 1,333 |
| `preview/mle-m10-t4.html` | 25,985 |
| `preview/mle-m2-end-data.js` | 1,147 |
| `preview/mle-m2-end.html` | 29,384 |
| `preview/mle-m2-t1-data.js` | 1,856 |
| `preview/mle-m2-t1.html` | 31,232 |
| `preview/mle-m2-t2-data.js` | 1,535 |
| `preview/mle-m2-t2.html` | 28,475 |
| `preview/mle-m2-t3-data.js` | 1,564 |
| `preview/mle-m2-t3.html` | 26,945 |
| `preview/mle-m2-t4-data.js` | 1,627 |
| `preview/mle-m2-t4.html` | 32,786 |
| `preview/mle-m3-end-data.js` | 737 |
| `preview/mle-m3-end.html` | 12,678 |
| `preview/mle-m3-t1-data.js` | 1,566 |
| `preview/mle-m3-t1.html` | 31,166 |
| `preview/mle-m3-t2-data.js` | 1,580 |
| `preview/mle-m3-t2.html` | 29,044 |
| `preview/mle-m3-t3-data.js` | 1,473 |
| `preview/mle-m3-t3.html` | 30,275 |
| `preview/mle-m3-t4-data.js` | 1,479 |
| `preview/mle-m3-t4.html` | 30,760 |
| `preview/mle-m4-end-data.js` | 1,173 |
| `preview/mle-m4-end.html` | 30,721 |
| `preview/mle-m4-t1-data.js` | 1,855 |
| `preview/mle-m4-t1.html` | 31,926 |
| `preview/mle-m4-t2-data.js` | 1,602 |
| `preview/mle-m4-t2.html` | 36,150 |
| `preview/mle-m4-t3-data.js` | 1,557 |
| `preview/mle-m4-t3.html` | 30,055 |
| `preview/mle-m4-t4-data.js` | 1,602 |
| `preview/mle-m4-t4.html` | 31,367 |
| `preview/mle-m5-end-data.js` | 737 |
| `preview/mle-m5-end.html` | 12,962 |
| `preview/mle-m5-t1-data.js` | 1,498 |
| `preview/mle-m5-t1.html` | 25,931 |
| `preview/mle-m5-t2-data.js` | 1,514 |
| `preview/mle-m5-t2.html` | 24,817 |
| `preview/mle-m5-t3-data.js` | 1,441 |
| `preview/mle-m5-t3.html` | 22,674 |
| `preview/mle-m5-t4-data.js` | 1,391 |
| `preview/mle-m5-t4.html` | 25,531 |
| `preview/mle-m6-end-data.js` | 1,173 |
| `preview/mle-m6-end.html` | 25,228 |
| `preview/mle-m6-t1-data.js` | 1,709 |
| `preview/mle-m6-t1.html` | 28,663 |
| `preview/mle-m6-t2-data.js` | 1,977 |
| `preview/mle-m6-t2.html` | 30,115 |
| `preview/mle-m6-t3-data.js` | 1,775 |
| `preview/mle-m6-t3.html` | 30,040 |
| `preview/mle-m6-t4-data.js` | 2,243 |
| `preview/mle-m6-t4.html` | 31,041 |
| `preview/mle-m7-end-data.js` | 737 |
| `preview/mle-m7-end.html` | 13,327 |
| `preview/mle-m7-t1-data.js` | 1,718 |
| `preview/mle-m7-t1.html` | 30,761 |
| `preview/mle-m7-t2-data.js` | 1,573 |
| `preview/mle-m7-t2.html` | 29,461 |
| `preview/mle-m7-t3-data.js` | 1,827 |
| `preview/mle-m7-t3.html` | 31,185 |
| `preview/mle-m7-t4-data.js` | 1,839 |
| `preview/mle-m7-t4.html` | 30,850 |
| `preview/mle-m8-end-data.js` | 1,173 |
| `preview/mle-m8-end.html` | 23,285 |
| `preview/mle-m8-t1-data.js` | 1,957 |
| `preview/mle-m8-t1.html` | 32,557 |
| `preview/mle-m8-t2-data.js` | 1,516 |
| `preview/mle-m8-t2.html` | 26,071 |
| `preview/mle-m8-t3-data.js` | 1,417 |
| `preview/mle-m8-t3.html` | 25,187 |
| `preview/mle-m8-t4-data.js` | 1,417 |
| `preview/mle-m8-t4.html` | 24,937 |
| `preview/mle-m9-end-data.js` | 737 |
| `preview/mle-m9-end.html` | 13,012 |
| `preview/mle-m9-t1-data.js` | 1,609 |
| `preview/mle-m9-t1.html` | 32,225 |
| `preview/mle-m9-t2-data.js` | 1,368 |
| `preview/mle-m9-t2.html` | 31,644 |
| `preview/mle-m9-t3-data.js` | 1,477 |
| `preview/mle-m9-t3.html` | 29,065 |
| `preview/mle-m9-t4-data.js` | 1,524 |
| `preview/mle-m9-t4.html` | 29,801 |
| `preview/mle-start-data.js` | 1,862 |
| `preview/mle-start.html` | 17,281 |
| **Subtotal** | **1,520,997** |

### MLE figures, per-module (new)

| File | Bytes |
|---|---:|
| `preview/mle/m1/latency-percentiles.svg` | 2,816 |
| `preview/mle/m1/ml-lifecycle.svg` | 3,516 |
| `preview/mle/m1/run-manifest.svg` | 3,085 |
| `preview/mle/m1/seeds-config.svg` | 2,823 |
| `preview/mle/m10/calibration-bins.svg` | 5,039 |
| `preview/mle/m10/capstone-system.svg` | 3,487 |
| `preview/mle/m10/psi-shares.svg` | 4,764 |
| `preview/mle/m10/review-portfolio.svg` | 3,262 |
| `preview/mle/m10/rollout-drift.svg` | 3,449 |
| `preview/mle/m10/threshold-flags.svg` | 3,162 |
| `preview/mle/m10/threshold-ppv.svg` | 3,167 |
| `preview/mle/m10/validation-flow.svg` | 3,366 |
| `preview/mle/m2/column-transformer.svg` | 2,631 |
| `preview/mle/m2/pipeline-flow.svg` | 2,373 |
| `preview/mle/m2/schema-gate.svg` | 2,373 |
| `preview/mle/m2/value-checks.svg` | 2,385 |
| `preview/mle/m3/topic-1-paired-folds.svg` | 2,930 |
| `preview/mle/m3/topic-2-threshold-cost.svg` | 1,449 |
| `preview/mle/m3/topic-3-artefact-package.svg` | 2,535 |
| `preview/mle/m3/topic-4-registry-aliases.svg` | 1,747 |
| `preview/mle/m4/batch-vs-online.svg` | 2,982 |
| `preview/mle/m4/quality-gate.svg` | 2,899 |
| `preview/mle/m4/request-validation.svg` | 2,975 |
| `preview/mle/m4/testing-layers.svg` | 2,948 |
| `preview/mle/m5/ci-cd-flow.svg` | 3,396 |
| `preview/mle/m5/container-layers.svg` | 3,457 |
| `preview/mle/m5/drift-bins.svg` | 5,447 |
| `preview/mle/m5/late-labels.svg` | 3,454 |
| `preview/mle/m6/accuracy-cost.svg` | 1,990 |
| `preview/mle/m6/latency-budget.svg` | 1,845 |
| `preview/mle/m6/retraining-loop.svg` | 2,799 |
| `preview/mle/m6/rollout-stages.svg` | 2,754 |
| `preview/mle/m7/feature-store.svg` | 28,905 |
| `preview/mle/m7/group-metrics.svg` | 36,896 |
| `preview/mle/m7/lineage.svg` | 28,861 |
| `preview/mle/m7/point-in-time.svg` | 39,280 |
| `preview/mle/m8/design-flow.svg` | 2,840 |
| `preview/mle/m8/guarded-call.svg` | 2,845 |
| `preview/mle/m8/llm-wrapper.svg` | 2,978 |
| `preview/mle/m8/three-services.svg` | 2,865 |
| `preview/mle/m9/distributed-flow.svg` | 2,192 |
| `preview/mle/m9/edge-rollout.svg` | 2,173 |
| `preview/mle/m9/error-budget-burn.svg` | 6,936 |
| `preview/mle/m9/error-budget.svg` | 2,144 |
| `preview/mle/m9/platform-paths.svg` | 2,180 |
| `preview/mle/m9/platform-payback.svg` | 2,753 |
| `preview/mle/m9/quantisation-error.svg` | 2,851 |
| `preview/mle/m9/scaling-efficiency.svg` | 3,258 |
| **Subtotal** | **267,262** |

### MLE quiz pictures, flat (new)

| File | Bytes |
|---|---:|
| `preview/mle/img/accuracy-cost.svg` | 1,990 |
| `preview/mle/img/batch-vs-online.svg` | 2,982 |
| `preview/mle/img/calibration-bins.svg` | 5,039 |
| `preview/mle/img/capstone-system.svg` | 3,487 |
| `preview/mle/img/ci-cd-flow.svg` | 3,396 |
| `preview/mle/img/column-transformer.svg` | 2,631 |
| `preview/mle/img/container-layers.svg` | 3,457 |
| `preview/mle/img/design-flow.svg` | 2,840 |
| `preview/mle/img/distributed-flow.svg` | 2,192 |
| `preview/mle/img/drift-bins.svg` | 5,447 |
| `preview/mle/img/edge-rollout.svg` | 2,173 |
| `preview/mle/img/error-budget-burn.svg` | 6,936 |
| `preview/mle/img/error-budget.svg` | 2,144 |
| `preview/mle/img/feature-store.svg` | 28,905 |
| `preview/mle/img/group-metrics.svg` | 36,896 |
| `preview/mle/img/guarded-call.svg` | 2,845 |
| `preview/mle/img/late-labels.svg` | 3,454 |
| `preview/mle/img/latency-budget.svg` | 1,845 |
| `preview/mle/img/latency-percentiles.svg` | 2,816 |
| `preview/mle/img/lineage.svg` | 28,861 |
| `preview/mle/img/llm-wrapper.svg` | 2,978 |
| `preview/mle/img/ml-lifecycle.svg` | 3,516 |
| `preview/mle/img/pipeline-flow.svg` | 2,373 |
| `preview/mle/img/platform-paths.svg` | 2,180 |
| `preview/mle/img/platform-payback.svg` | 2,753 |
| `preview/mle/img/point-in-time.svg` | 39,280 |
| `preview/mle/img/psi-shares.svg` | 4,764 |
| `preview/mle/img/quality-gate.svg` | 2,899 |
| `preview/mle/img/quantisation-error.svg` | 2,851 |
| `preview/mle/img/request-validation.svg` | 2,975 |
| `preview/mle/img/retraining-loop.svg` | 2,799 |
| `preview/mle/img/review-portfolio.svg` | 3,262 |
| `preview/mle/img/rollout-drift.svg` | 3,449 |
| `preview/mle/img/rollout-stages.svg` | 2,754 |
| `preview/mle/img/run-manifest.svg` | 3,085 |
| `preview/mle/img/scaling-efficiency.svg` | 3,258 |
| `preview/mle/img/schema-gate.svg` | 2,373 |
| `preview/mle/img/seeds-config.svg` | 2,823 |
| `preview/mle/img/testing-layers.svg` | 2,948 |
| `preview/mle/img/three-services.svg` | 2,865 |
| `preview/mle/img/threshold-flags.svg` | 3,162 |
| `preview/mle/img/threshold-ppv.svg` | 3,167 |
| `preview/mle/img/topic-1-paired-folds.svg` | 2,930 |
| `preview/mle/img/topic-2-threshold-cost.svg` | 1,449 |
| `preview/mle/img/topic-3-artefact-package.svg` | 2,535 |
| `preview/mle/img/topic-4-registry-aliases.svg` | 1,747 |
| `preview/mle/img/validation-flow.svg` | 3,366 |
| `preview/mle/img/value-checks.svg` | 2,385 |
| **Subtotal** | **267,262** |

## Bank upload (before deploying, or tests return "bank not found")

99 new encrypted rows, 3,980 questions. Row format (from
`tools/upload_banks.py`, unchanged): Supabase `generated_lessons` upsert on
`lesson_id`, each row `{"lesson_id": "bank:<bankId>", "body": {"v": 1,
"course": "mle", "bank": "<bankId>", "count": <n>, "iv": "<base64>",
"tag": "<base64>", "cipher": "<base64>"}}`, AES-256-GCM with the existing
COURSE_BANK_KEY (the gitignored local key file; never print or commit it, and
the Vercel env value must stay the same key or Python/Spark banks break).

`tools/upload_banks.py` has been extended (2026-12-29, local tooling task):
`COURSES` includes `"mle": "ml-engineering"`, `EXPECTED` includes
`"mle": 3980`, and a repeatable `--course` option uploads only the named
course(s) (default: all three, as before for python/spark, whose bank ids and
counts are unchanged: 99 banks each, python 3,980, spark 3,860). Placement ids
`mle-placement-m<1-4>-NN` split into 4x20 by the existing `placement_parts`;
the 96 MLE bank files (40 topic test, 40 topic review, 10 module, 5 section,
1 placement) become the 99 rows below. Verify expects 297 `bank:*` rows
totalling python 3,980 + spark 3,860 + mle 3,980 = 11,820 questions, even on
a `--course mle` run. Re-running re-encrypts and upserts the same lesson ids
(idempotent). Answer keys must never be committed to the public repo; check
`git status --short | grep -ci answers` is 0 before pushing.

KEY FILE: `.course-bank-key` is ABSENT from this tree
(`~/workspace/alan-academy-live`) and present only at
`~/workspace/alan-academy/.course-bank-key` (45 bytes, mode 600; value never
read/printed by the tooling task). The tool is load-or-create, so running it
here without `--key-file` would silently generate a NEW key and orphan the
198 existing Python/Spark banks. Always pass `--key-file` as below (the tool
reads it programmatically; never print or commit it). `bank-rows.json` is
gitignored and must stay out of the push set.

Exact coordinator commands (run from `~/workspace/alan-academy-live`, after
the M2/M3/M6 bank style/position fixer has finished — counts/ids are
unchanged by that fixer, but the dry run below was only a tooling proof, so
re-run both commands after it lands so the uploaded payload is final):

```sh
python3 tools/upload_banks.py --course mle --dry-run \
  --key-file ~/workspace/alan-academy/.course-bank-key
python3 tools/upload_banks.py --course mle \
  --key-file ~/workspace/alan-academy/.course-bank-key
```

Dry run already proven locally with that command: collected 99 banks, 3,980
questions, wrote 99 encrypted rows to gitignored `bank-rows.json`, decrypt
probe (`mle:m1:t1:test`) matched source; row ids/counts match both
`preview/mle-*-data.js` bank ids and the table below exactly.

Upload route/approvals: the tool uploads through the local Supabase helper
(`~/workspace/custom-connectors/custom.supabase/bin`, override
`SUPABASE_HELPER_DIR`) as REST upserts on `generated_lessons`
(`on_conflict=lesson_id`, merge-duplicates), in batches of 20: 99 rows =
5 POSTs, then read-back verify GETs (pages of 50; 297 rows = 6 GETs). Expect
approval cards for those Supabase POST/GET calls (batch them where possible,
per owner preference); owner approval for processing repo code and deploying
live is already on record (2026-12-29).

| Bank id | Questions | Row lesson_id |
|---|---:|---|
| `mle:m10:module` | 60 | `bank:mle:m10:module` |
| `mle:m10:t1:review` | 15 | `bank:mle:m10:t1:review` |
| `mle:m10:t1:test` | 60 | `bank:mle:m10:t1:test` |
| `mle:m10:t2:review` | 15 | `bank:mle:m10:t2:review` |
| `mle:m10:t2:test` | 60 | `bank:mle:m10:t2:test` |
| `mle:m10:t3:review` | 15 | `bank:mle:m10:t3:review` |
| `mle:m10:t3:test` | 60 | `bank:mle:m10:t3:test` |
| `mle:m10:t4:review` | 15 | `bank:mle:m10:t4:review` |
| `mle:m10:t4:test` | 60 | `bank:mle:m10:t4:test` |
| `mle:m1:module` | 60 | `bank:mle:m1:module` |
| `mle:m1:t1:review` | 15 | `bank:mle:m1:t1:review` |
| `mle:m1:t1:test` | 60 | `bank:mle:m1:t1:test` |
| `mle:m1:t2:review` | 15 | `bank:mle:m1:t2:review` |
| `mle:m1:t2:test` | 60 | `bank:mle:m1:t2:test` |
| `mle:m1:t3:review` | 15 | `bank:mle:m1:t3:review` |
| `mle:m1:t3:test` | 60 | `bank:mle:m1:t3:test` |
| `mle:m1:t4:review` | 15 | `bank:mle:m1:t4:review` |
| `mle:m1:t4:test` | 60 | `bank:mle:m1:t4:test` |
| `mle:m2:module` | 60 | `bank:mle:m2:module` |
| `mle:m2:t1:review` | 15 | `bank:mle:m2:t1:review` |
| `mle:m2:t1:test` | 60 | `bank:mle:m2:t1:test` |
| `mle:m2:t2:review` | 15 | `bank:mle:m2:t2:review` |
| `mle:m2:t2:test` | 60 | `bank:mle:m2:t2:test` |
| `mle:m2:t3:review` | 15 | `bank:mle:m2:t3:review` |
| `mle:m2:t3:test` | 60 | `bank:mle:m2:t3:test` |
| `mle:m2:t4:review` | 15 | `bank:mle:m2:t4:review` |
| `mle:m2:t4:test` | 60 | `bank:mle:m2:t4:test` |
| `mle:m3:module` | 60 | `bank:mle:m3:module` |
| `mle:m3:t1:review` | 15 | `bank:mle:m3:t1:review` |
| `mle:m3:t1:test` | 60 | `bank:mle:m3:t1:test` |
| `mle:m3:t2:review` | 15 | `bank:mle:m3:t2:review` |
| `mle:m3:t2:test` | 60 | `bank:mle:m3:t2:test` |
| `mle:m3:t3:review` | 15 | `bank:mle:m3:t3:review` |
| `mle:m3:t3:test` | 60 | `bank:mle:m3:t3:test` |
| `mle:m3:t4:review` | 15 | `bank:mle:m3:t4:review` |
| `mle:m3:t4:test` | 60 | `bank:mle:m3:t4:test` |
| `mle:m4:module` | 60 | `bank:mle:m4:module` |
| `mle:m4:t1:review` | 15 | `bank:mle:m4:t1:review` |
| `mle:m4:t1:test` | 60 | `bank:mle:m4:t1:test` |
| `mle:m4:t2:review` | 15 | `bank:mle:m4:t2:review` |
| `mle:m4:t2:test` | 60 | `bank:mle:m4:t2:test` |
| `mle:m4:t3:review` | 15 | `bank:mle:m4:t3:review` |
| `mle:m4:t3:test` | 60 | `bank:mle:m4:t3:test` |
| `mle:m4:t4:review` | 15 | `bank:mle:m4:t4:review` |
| `mle:m4:t4:test` | 60 | `bank:mle:m4:t4:test` |
| `mle:m5:module` | 60 | `bank:mle:m5:module` |
| `mle:m5:t1:review` | 15 | `bank:mle:m5:t1:review` |
| `mle:m5:t1:test` | 60 | `bank:mle:m5:t1:test` |
| `mle:m5:t2:review` | 15 | `bank:mle:m5:t2:review` |
| `mle:m5:t2:test` | 60 | `bank:mle:m5:t2:test` |
| `mle:m5:t3:review` | 15 | `bank:mle:m5:t3:review` |
| `mle:m5:t3:test` | 60 | `bank:mle:m5:t3:test` |
| `mle:m5:t4:review` | 15 | `bank:mle:m5:t4:review` |
| `mle:m5:t4:test` | 60 | `bank:mle:m5:t4:test` |
| `mle:m6:module` | 60 | `bank:mle:m6:module` |
| `mle:m6:t1:review` | 15 | `bank:mle:m6:t1:review` |
| `mle:m6:t1:test` | 60 | `bank:mle:m6:t1:test` |
| `mle:m6:t2:review` | 15 | `bank:mle:m6:t2:review` |
| `mle:m6:t2:test` | 60 | `bank:mle:m6:t2:test` |
| `mle:m6:t3:review` | 15 | `bank:mle:m6:t3:review` |
| `mle:m6:t3:test` | 60 | `bank:mle:m6:t3:test` |
| `mle:m6:t4:review` | 15 | `bank:mle:m6:t4:review` |
| `mle:m6:t4:test` | 60 | `bank:mle:m6:t4:test` |
| `mle:m7:module` | 60 | `bank:mle:m7:module` |
| `mle:m7:t1:review` | 15 | `bank:mle:m7:t1:review` |
| `mle:m7:t1:test` | 60 | `bank:mle:m7:t1:test` |
| `mle:m7:t2:review` | 15 | `bank:mle:m7:t2:review` |
| `mle:m7:t2:test` | 60 | `bank:mle:m7:t2:test` |
| `mle:m7:t3:review` | 15 | `bank:mle:m7:t3:review` |
| `mle:m7:t3:test` | 60 | `bank:mle:m7:t3:test` |
| `mle:m7:t4:review` | 15 | `bank:mle:m7:t4:review` |
| `mle:m7:t4:test` | 60 | `bank:mle:m7:t4:test` |
| `mle:m8:module` | 60 | `bank:mle:m8:module` |
| `mle:m8:t1:review` | 15 | `bank:mle:m8:t1:review` |
| `mle:m8:t1:test` | 60 | `bank:mle:m8:t1:test` |
| `mle:m8:t2:review` | 15 | `bank:mle:m8:t2:review` |
| `mle:m8:t2:test` | 60 | `bank:mle:m8:t2:test` |
| `mle:m8:t3:review` | 15 | `bank:mle:m8:t3:review` |
| `mle:m8:t3:test` | 60 | `bank:mle:m8:t3:test` |
| `mle:m8:t4:review` | 15 | `bank:mle:m8:t4:review` |
| `mle:m8:t4:test` | 60 | `bank:mle:m8:t4:test` |
| `mle:m9:module` | 60 | `bank:mle:m9:module` |
| `mle:m9:t1:review` | 15 | `bank:mle:m9:t1:review` |
| `mle:m9:t1:test` | 60 | `bank:mle:m9:t1:test` |
| `mle:m9:t2:review` | 15 | `bank:mle:m9:t2:review` |
| `mle:m9:t2:test` | 60 | `bank:mle:m9:t2:test` |
| `mle:m9:t3:review` | 15 | `bank:mle:m9:t3:review` |
| `mle:m9:t3:test` | 60 | `bank:mle:m9:t3:test` |
| `mle:m9:t4:review` | 15 | `bank:mle:m9:t4:review` |
| `mle:m9:t4:test` | 60 | `bank:mle:m9:t4:test` |
| `mle:placement:part1` | 20 | `bank:mle:placement:part1` |
| `mle:placement:part2` | 20 | `bank:mle:placement:part2` |
| `mle:placement:part3` | 20 | `bank:mle:placement:part3` |
| `mle:placement:part4` | 20 | `bank:mle:placement:part4` |
| `mle:s1:section` | 60 | `bank:mle:s1:section` |
| `mle:s2:section` | 60 | `bank:mle:s2:section` |
| `mle:s3:section` | 60 | `bank:mle:s3:section` |
| `mle:s4:section` | 60 | `bank:mle:s4:section` |
| `mle:s5:section` | 60 | `bank:mle:s5:section` |

Total: 99 banks, 3,980 questions (topic review 40x15=600, topic test 40x60=2,400,
module test 10x60=600, section test 5x60=300, placement 4x20=80).

## Deployment order for the coordinator

1. Council pass on the course + this integration.
2. After the M2/M3/M6 bank fixer finishes, re-run the dry run then the upload
   command above (`--course mle --key-file ~/workspace/alan-academy/.course-bank-key`);
   verify 297 rows / 11,820 questions read back.
3. Push the files above to `main` (snapshot batches if needed).
4. Deploy to Vercel production; confirm `alan-v60` is serving.
5. Live checks with a real student account: `#/course/mle` shows 10 levels and
   the honest pending-review status; placement part 1, a topic quick review
   (15) and topic test, a module-end test and the glossary load; a Run button
   works in a topic (first run loads Pyodide packages); an old link such as
   `#/study/mle-lifecycle` lands on `#/study/mle-m1-t1`; Python, Spark and
   Deep Learning lessons still open.
6. Still pending after deployment: owner review, real-student pilot feedback,
   freshness check by 2027-06-29.
