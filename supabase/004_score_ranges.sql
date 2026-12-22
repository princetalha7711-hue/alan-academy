-- 004: run once, after 003.

-- Scores still come from the browser, so treat them as self-reported. These limits only stop impossible values
-- (999 out of 7) from reaching the teacher's page. NOT VALID keeps old rows; new rows are checked.
alter table public.quiz_attempts drop constraint if exists quiz_score_range;
alter table public.quiz_attempts add constraint quiz_score_range check (total between 1 and 100 and score between 0 and total) not valid;
alter table public.progress drop constraint if exists progress_score_range;
alter table public.progress add constraint progress_score_range check (score is null or score between 0 and 100) not valid;
