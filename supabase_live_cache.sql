-- MacroMatch live nutrition cache (Supabase / Postgres)
-- Run this in the Supabase SQL Editor.
--
-- Purpose:
--   Cache live nutrition lookups per (city, query) so the backend can reuse
--   fresh results for 48 hours and avoid repeated external API calls.
--
-- Notes:
--   - The backend upserts on (city, query), so a unique constraint is required.
--   - `product_json` stores the normalized MacroMatch product dicts as JSONB.
--   - RLS is enabled. Policies below allow anon/authenticated read/write for
--     this cache table (no user PII). Tighten if you only use service-role.

create table if not exists public.live_city_products (
    id bigserial primary key,
    city text not null,
    query text not null,
    product_json jsonb not null default '[]'::jsonb,
    data_source text,
    availability_note text,
    updated_at timestamptz not null default timezone('utc', now()),
    constraint live_city_products_city_query_key unique (city, query)
);

-- Helpful index for freshness checks / cleanup.
create index if not exists idx_live_city_products_updated_at
    on public.live_city_products (updated_at desc);

-- Optional: keep city/query lookups fast (unique constraint already indexes this,
-- but this explicit index name is harmless if the constraint exists).
-- create index if not exists idx_live_city_products_city_query
--     on public.live_city_products (city, query);

-- Enable Row Level Security.
alter table public.live_city_products enable row level security;

-- Policies (idempotent: drop-if-exists then create).
drop policy if exists "live_city_products_select_public" on public.live_city_products;
create policy "live_city_products_select_public"
    on public.live_city_products
    for select
    to anon, authenticated
    using (true);

drop policy if exists "live_city_products_insert_public" on public.live_city_products;
create policy "live_city_products_insert_public"
    on public.live_city_products
    for insert
    to anon, authenticated
    with check (true);

drop policy if exists "live_city_products_update_public" on public.live_city_products;
create policy "live_city_products_update_public"
    on public.live_city_products
    for update
    to anon, authenticated
    using (true)
    with check (true);

-- (Optional) Allow deletes for maintenance/cleanup by anon/authenticated.
-- Comment out if you don't want client-side deletes.
drop policy if exists "live_city_products_delete_public" on public.live_city_products;
create policy "live_city_products_delete_public"
    on public.live_city_products
    for delete
    to anon, authenticated
    using (true);

-- Optional manual cleanup query (run periodically if desired):
-- delete from public.live_city_products
-- where updated_at < timezone('utc', now()) - interval '48 hours';
