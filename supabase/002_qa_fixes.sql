-- QA review fixes (2026-12-21). Applied to the live project on 2026-12-21. Apply after schema.sql.

-- Shared content is written only by the server (service role bypasses RLS).
drop policy if exists gen_write on generated_lessons;
create policy gen_admin_update on generated_lessons for update using (is_admin()) with check (is_admin());
create policy gen_admin_delete on generated_lessons for delete using (is_admin());
drop policy if exists lib_obj_add on storage.objects;

-- Tracking integrity: students can add and read their own events and quiz results, not edit or delete them.
drop policy if exists own_rows on events;
drop policy if exists own_rows on quiz_attempts;
create policy own_insert on events for insert with check (user_id = auth.uid());
create policy own_select on events for select using (user_id = auth.uid());
create policy own_insert on quiz_attempts for insert with check (user_id = auth.uid());
create policy own_select on quiz_attempts for select using (user_id = auth.uid());

-- Per-user AI usage counter (no direct table access).
create table if not exists public.api_usage (id bigint generated always as identity primary key, user_id uuid not null, kind text not null, created_at timestamptz not null default now());
create index if not exists api_usage_user_time on public.api_usage (user_id, created_at);
alter table public.api_usage enable row level security;
create or replace function public.bump_usage(p_kind text) returns int
language plpgsql security definer set search_path = public as $$
declare n int;
begin
  if auth.uid() is null then raise exception 'not signed in'; end if;
  insert into api_usage (user_id, kind) values (auth.uid(), left(p_kind, 20));
  select count(*) into n from api_usage where user_id = auth.uid() and created_at > now() - interval '1 hour';
  return n;
end $$;
revoke all on function public.bump_usage(text) from public, anon;
grant execute on function public.bump_usage(text) to authenticated;

-- Global sign-up throttle (100 new accounts/hour). ponytail: per-IP limits need an edge function or captcha.
create or replace function public.app_signup_throttle() returns trigger language plpgsql as $$
begin
  if (select count(*) from profiles where created_at > now() - interval '1 hour') >= 100 then
    raise exception 'Too many new accounts right now, please try again later';
  end if;
  return new;
end $$;
drop trigger if exists signup_throttle on profiles;
create trigger signup_throttle before insert on profiles for each row execute function public.app_signup_throttle();
