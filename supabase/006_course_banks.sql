-- 006: course question banks (new Python / Apache Spark courses).
--
-- Current approach (live): banks are stored AES-256-GCM encrypted as rows in
-- public.generated_lessons with lesson_id 'bank:<bankId>' (e.g.
-- 'bank:python:m1:t1:test'), written by tools/upload_banks.py. Encryption is
-- required there because the gen_read policy lets any signed-in student read
-- generated_lessons: students can fetch ciphertext, never answer keys. The
-- key lives only in the Vercel env var COURSE_BANK_KEY, and api/course.js
-- decrypts server-side, serves shuffled questions without answers, and
-- scores submissions server-side.
--
-- This file creates the proper home for a future migration: a dedicated
-- table with RLS enabled and NO student policies, so only the service role
-- (which bypasses RLS) can read or write it. It is safe to run as-is; the
-- API keeps reading the encrypted generated_lessons rows until a migration
-- copies them here and api/course.js is pointed at this table. Even after
-- migrating, keep the bodies encrypted: defence in depth if a policy is
-- ever added by mistake.
--
-- Do NOT add a select policy for authenticated/anon on this table. That
-- would hand every student the banks (ciphertext today, but one key leak
-- or one plaintext row away from full answer keys).

create table if not exists public.course_banks (
  bank_id text primary key,            -- e.g. 'python:m1:t1:test'
  course text not null,                -- 'python' | 'spark'
  question_count int not null check (question_count > 0),
  body jsonb not null,                 -- {v, course, bank, count, iv, tag, cipher}
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

alter table public.course_banks enable row level security;

-- No policies on purpose: RLS with no policy denies anon/authenticated
-- entirely; the service role used by api/course.js bypasses RLS.
revoke all on public.course_banks from anon, authenticated;

-- Future migration sketch (run manually, then update api/course.js and
-- tools/upload_banks.py to use course_banks, then delete the old rows):
--   insert into public.course_banks (bank_id, course, question_count, body)
--   select substring(lesson_id from 6), body->>'course',
--          (body->>'count')::int, body
--   from public.generated_lessons
--   where lesson_id like 'bank:%'
--   on conflict (bank_id) do update
--     set course = excluded.course,
--         question_count = excluded.question_count,
--         body = excluded.body,
--         updated_at = now();
--   -- after the API reads course_banks and is verified:
--   -- delete from public.generated_lessons where lesson_id like 'bank:%';
