-- 003: fixes from the 22 Dec 2026 audit. Safe to run once on top of schema.sql + 002.

-- H8: Alan chats are private. Admins see progress totals, never conversations.
drop policy if exists admin_read on public.chats;

-- H13: an old tab or second device can never turn a completed lesson back into "started".
create or replace function public.keep_completed() returns trigger language plpgsql set search_path = public as $$
begin
  if old.status = 'completed' and new.status <> 'completed' then
    new.status := 'completed';
    new.score := greatest(coalesce(old.score, 0), coalesce(new.score, 0));
  end if;
  return new;
end $$;
drop trigger if exists keep_completed on public.progress;
create trigger keep_completed before update on public.progress for each row execute function public.keep_completed();

-- H3 / H5 / M3: lesson and project code lives with the student's account, not one browser.
create table if not exists public.user_code (
  user_id uuid references auth.users on delete cascade default auth.uid(),
  ref text not null check (length(ref) <= 120),
  code text not null check (length(code) <= 100000),
  updated_at timestamptz not null default now(),
  primary key (user_id, ref)
);
alter table public.user_code enable row level security;
drop policy if exists own_code on public.user_code;
create policy own_code on public.user_code for all using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));

-- M22: students may change only their name, level and interests; names cannot pose as staff.
revoke update on public.profiles from authenticated, anon;
grant update (display_name, level, interests) on public.profiles to authenticated;
alter table public.profiles drop constraint if exists display_name_not_staff;
alter table public.profiles add constraint display_name_not_staff check (display_name !~* '(admin|official|moderator|alan academy)') not valid;

-- M7: deleting a student who happened to trigger a lesson draft no longer fails.
alter table public.generated_lessons drop constraint if exists generated_lessons_created_by_fkey;
alter table public.generated_lessons add constraint generated_lessons_created_by_fkey foreign key (created_by) references auth.users on delete set null;

-- M6: the teacher's quiz average counts quizzes only, like the student's own page.
create or replace view public.student_overview with (security_invoker = true) as
select p.id, p.username, p.display_name, p.created_at,
  (select count(*) from progress g where g.user_id = p.id and g.status = 'completed') as lessons_done,
  (select count(*) * 30 from events e where e.user_id = p.id and e.type = 'heartbeat') as active_seconds,
  (select round(avg(100.0 * score / nullif(total, 0))) from quiz_attempts q where q.user_id = p.id and q.kind <> 'practice') as avg_quiz,
  (select max(created_at) from events e where e.user_id = p.id) as last_seen
from profiles p;

-- Low: indexes for the per-student lookups the app makes on every page.
create index if not exists quiz_attempts_user_idx on public.quiz_attempts (user_id, created_at);
create index if not exists chats_user_ctx_idx on public.chats (user_id, context);
