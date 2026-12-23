-- 005: book access. Shared books are either "open" (free editions: any signed-in student may read them) or
-- "restricted" (commercial books: listed and searchable for everyone, readable only by people the admin allows).
-- Students ask for a restricted book; the admin approves or declines, optionally with a note the student sees.
-- Run once in the Supabase SQL editor. Safe to re-run.

alter table public.library_items add column if not exists access text not null default 'open';
do $$ begin
  alter table public.library_items add constraint library_items_access_check check (access in ('open', 'restricted'));
exception when duplicate_object then null; end $$;

-- Deleting the admin's account must not delete the school library (audit, 23 Dec 2026).
alter table public.library_items drop constraint if exists library_items_owner_fkey;
alter table public.library_items add constraint library_items_owner_fkey foreign key (owner) references auth.users(id) on delete set null;

-- Only admins change a book after it is uploaded (title, track, level, open/restricted, shared or not).
drop policy if exists lib_admin_update on public.library_items;
create policy lib_admin_update on public.library_items for update using (is_admin()) with check (is_admin());

create table if not exists public.book_grants (
  item_id uuid not null references public.library_items(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  granted_by uuid references auth.users(id) on delete set null,
  created_at timestamptz not null default now(),
  primary key (item_id, user_id)
);
alter table public.book_grants enable row level security;
drop policy if exists grants_read on public.book_grants;
create policy grants_read on public.book_grants for select using (user_id = auth.uid() or is_admin());
drop policy if exists grants_admin_add on public.book_grants;
create policy grants_admin_add on public.book_grants for insert with check (is_admin());
drop policy if exists grants_admin_remove on public.book_grants;
create policy grants_admin_remove on public.book_grants for delete using (is_admin());

create table if not exists public.book_requests (
  id uuid primary key default gen_random_uuid(),
  item_id uuid not null references public.library_items(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  message text check (char_length(message) <= 500),
  status text not null default 'pending' check (status in ('pending', 'approved', 'declined')),
  note text check (char_length(note) <= 500),
  decided_by uuid references auth.users(id) on delete set null,
  decided_at timestamptz,
  created_at timestamptz not null default now()
);
create unique index if not exists book_requests_one_pending on public.book_requests (item_id, user_id) where status = 'pending';
create index if not exists book_requests_status on public.book_requests (status, created_at desc);
alter table public.book_requests enable row level security;
drop policy if exists req_read on public.book_requests;
create policy req_read on public.book_requests for select using (user_id = auth.uid() or is_admin());
drop policy if exists req_add on public.book_requests;
create policy req_add on public.book_requests for insert with check (
  user_id = auth.uid() and status = 'pending' and note is null and decided_by is null
  and exists (select 1 from public.library_items li where li.id = item_id and li.is_public and li.access = 'restricted'));
drop policy if exists req_decide on public.book_requests;
create policy req_decide on public.book_requests for update using (is_admin()) with check (is_admin());

-- Approving a request gives access; declining one that was approved takes it away. Records who decided and when.
create or replace function public.book_request_decided() returns trigger language plpgsql security definer set search_path = public as $$
begin
  if new.status <> old.status then
    new.decided_by := auth.uid(); new.decided_at := now();
    if new.status = 'approved' then
      insert into public.book_grants (item_id, user_id, granted_by) values (new.item_id, new.user_id, auth.uid()) on conflict do nothing;
    elsif new.status = 'declined' then
      delete from public.book_grants where item_id = new.item_id and user_id = new.user_id;
    end if;
  end if;
  return new;
end $$;
drop trigger if exists book_request_decided on public.book_requests;
create trigger book_request_decided before update on public.book_requests for each row execute function public.book_request_decided();

-- Who may open a shared file: its uploader, an admin, anyone for an open book, and people granted a restricted one.
create or replace function public.can_read_upload(p_name text) returns boolean language sql stable security definer set search_path = public as $$
  select exists (
    select 1 from public.library_items li
    where li.storage_path = p_name and li.is_public
      and (li.access = 'open' or (select is_admin()) or exists (select 1 from public.book_grants g where g.item_id = li.id and g.user_id = auth.uid())));
$$;
drop policy if exists up_obj_read on storage.objects;
create policy up_obj_read on storage.objects for select using (
  bucket_id = 'uploads' and ((storage.foldername(name))[1] = auth.uid()::text or public.can_read_upload(name)));
