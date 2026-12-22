-- Alan Academy database. Apply once to a fresh Supabase project.
create extension if not exists pgcrypto;

-- ---------- profiles ----------
create table public.profiles (
  id uuid primary key references auth.users on delete cascade,
  username text unique not null check (username ~ '^[a-z0-9_]{3,24}$'),
  display_name text not null default '',
  interests text[] not null default '{}',
  role text not null default 'student' check (role in ('student','admin')),
  level text not null default 'beginner' check (level in ('beginner','intermediate','advanced','expert')),
  created_at timestamptz not null default now()
);

create or replace function public.is_admin() returns boolean
language sql stable security definer set search_path = public as
$$ select exists (select 1 from profiles where id = auth.uid() and role = 'admin') $$;

-- Username + password sign-up without email. The login email is synthetic:
-- <username>@users.alan-academy.app (never mailed). Confirmed at creation.
-- ponytail: no rate limit on sign-up; add a captcha / edge rate limit if abused.
create or replace function public.app_signup(p_username text, p_password text, p_name text, p_interests text[])
returns void language plpgsql security definer set search_path = public, auth, extensions as $$
declare uid uuid := gen_random_uuid(); em text;
begin
  p_username := lower(trim(p_username));
  if p_username !~ '^[a-z0-9_]{3,24}$' then raise exception 'Username must be 3-24 letters, numbers or _'; end if;
  if length(p_password) < 8 then raise exception 'Password must be at least 8 characters'; end if;
  if exists (select 1 from profiles where username = p_username) then raise exception 'Username already taken'; end if;
  em := p_username || '@users.alan-academy.app';
  insert into auth.users (instance_id, id, aud, role, email, encrypted_password, email_confirmed_at,
    raw_app_meta_data, raw_user_meta_data, created_at, updated_at,
    confirmation_token, recovery_token, email_change, email_change_token_new)
  values ('00000000-0000-0000-0000-000000000000', uid, 'authenticated', 'authenticated', em,
    crypt(p_password, gen_salt('bf')), now(),
    '{"provider":"email","providers":["email"]}', jsonb_build_object('username', p_username),
    now(), now(), '', '', '', '');
  insert into auth.identities (id, user_id, provider_id, identity_data, provider, last_sign_in_at, created_at, updated_at)
  values (gen_random_uuid(), uid, uid::text, jsonb_build_object('sub', uid::text, 'email', em, 'email_verified', true),
    'email', now(), now(), now());
  insert into profiles (id, username, display_name, interests)
  values (uid, p_username, coalesce(nullif(trim(p_name), ''), p_username), coalesce(p_interests, '{}'));
end $$;
revoke all on function public.app_signup from public;
grant execute on function public.app_signup to anon, authenticated;

-- ---------- learning data ----------
create table public.progress (
  user_id uuid references auth.users on delete cascade default auth.uid(),
  lesson_id text not null,
  status text not null default 'started' check (status in ('started','completed')),
  score int,
  updated_at timestamptz not null default now(),
  primary key (user_id, lesson_id)
);

create table public.quiz_attempts (
  id bigint generated always as identity primary key,
  user_id uuid references auth.users on delete cascade default auth.uid(),
  ref text not null,          -- lesson id, doc id, or 'session'
  kind text not null,         -- lesson | page-check | session | practice
  score int not null, total int not null,
  details jsonb not null default '{}',
  created_at timestamptz not null default now()
);

-- Activity tracking. Every signal is one row, so new trackers (e.g. webcam
-- attention later) only add a new `type`, no schema change.
create table public.events (
  id bigint generated always as identity primary key,
  user_id uuid references auth.users on delete cascade default auth.uid(),
  type text not null,         -- heartbeat | page_view | page_read | lesson_open | idle | ...
  ref text,
  data jsonb not null default '{}',
  created_at timestamptz not null default now()
);
create index on public.events (user_id, created_at);

create table public.reading (
  user_id uuid references auth.users on delete cascade default auth.uid(),
  doc_id text not null,
  page int not null default 1,
  pages_read int[] not null default '{}',
  total_pages int,
  updated_at timestamptz not null default now(),
  primary key (user_id, doc_id)
);

create table public.chats (
  id bigint generated always as identity primary key,
  user_id uuid references auth.users on delete cascade default auth.uid(),
  context text not null default 'general',
  messages jsonb not null default '[]',
  updated_at timestamptz not null default now()
);

-- Library: uploads by users. Admin uploads are public to all students.
create table public.library_items (
  id uuid primary key default gen_random_uuid(),
  owner uuid references auth.users on delete cascade default auth.uid(),
  title text not null,
  kind text not null check (kind in ('book','paper','article')),
  course text, level int check (level between 1 and 5),
  storage_path text not null,
  is_public boolean not null default false,
  created_at timestamptz not null default now()
);

-- Lessons Alan drafts for syllabus topics that have no hand-written lesson yet.
create table public.generated_lessons (
  lesson_id text primary key,
  body jsonb not null,
  created_by uuid references auth.users default auth.uid(),
  created_at timestamptz not null default now()
);

-- ---------- row level security ----------
alter table profiles enable row level security;
alter table progress enable row level security;
alter table quiz_attempts enable row level security;
alter table events enable row level security;
alter table reading enable row level security;
alter table chats enable row level security;
alter table library_items enable row level security;
alter table generated_lessons enable row level security;

create policy own_profile on profiles for select using (id = auth.uid() or is_admin());
create policy edit_profile on profiles for update using (id = auth.uid()) with check (id = auth.uid() and role = (select role from profiles where id = auth.uid()));

do $$ declare t text; begin
  foreach t in array array['progress','quiz_attempts','events','reading','chats'] loop
    execute format('create policy own_rows on %I for all using (user_id = auth.uid()) with check (user_id = auth.uid())', t);
    execute format('create policy admin_read on %I for select using (is_admin())', t);
  end loop;
end $$;

create policy lib_read on library_items for select using (is_public or owner = auth.uid());
create policy lib_write on library_items for insert with check (owner = auth.uid() and (not is_public or is_admin()));
create policy lib_delete on library_items for delete using (owner = auth.uid() or is_admin());

create policy gen_read on generated_lessons for select using (auth.uid() is not null);
create policy gen_write on generated_lessons for insert with check (auth.uid() is not null);

-- ---------- storage ----------
-- 'library' = shared cache of open-licensed PDFs (arXiv) fetched by /api/import.
-- 'uploads' = user uploads, stored under <user_id>/...
insert into storage.buckets (id, name, public, file_size_limit) values
  ('library', 'library', false, 52428800), ('uploads', 'uploads', false, 52428800)
on conflict do nothing;

create policy lib_obj_read on storage.objects for select using (bucket_id = 'library' and auth.uid() is not null);
create policy lib_obj_add on storage.objects for insert with check (bucket_id = 'library' and auth.uid() is not null);
create policy up_obj_read on storage.objects for select using (
  bucket_id = 'uploads' and ((storage.foldername(name))[1] = auth.uid()::text
    or exists (select 1 from library_items li where li.storage_path = name and li.is_public)));
create policy up_obj_add on storage.objects for insert with check (
  bucket_id = 'uploads' and (storage.foldername(name))[1] = auth.uid()::text);
create policy up_obj_del on storage.objects for delete using (
  bucket_id = 'uploads' and ((storage.foldername(name))[1] = auth.uid()::text or is_admin()));

-- Seconds of active study per local day (one heartbeat = 30 active seconds).
create or replace function public.my_activity(p_days int, p_tz text)
returns table(day date, seconds bigint) language sql stable as $$
  select (created_at at time zone p_tz)::date, count(*) * 30
  from events where user_id = auth.uid() and type = 'heartbeat'
    and created_at > now() - make_interval(days => p_days)
  group by 1 order by 1
$$;

-- Admin overview: one row per student.
create or replace view public.student_overview with (security_invoker = true) as
select p.id, p.username, p.display_name, p.created_at,
  (select count(*) from progress g where g.user_id = p.id and g.status = 'completed') as lessons_done,
  (select count(*) * 30 from events e where e.user_id = p.id and e.type = 'heartbeat') as active_seconds,
  (select round(avg(100.0 * score / nullif(total, 0))) from quiz_attempts q where q.user_id = p.id) as avg_quiz,
  (select max(created_at) from events e where e.user_id = p.id) as last_seen
from profiles p;

-- Hardening (advisor findings): fixed search_path; only signed-in users may call is_admin().
alter function public.my_activity(int, text) set search_path = public;
revoke execute on function public.is_admin() from anon, public;
grant execute on function public.is_admin() to authenticated;
