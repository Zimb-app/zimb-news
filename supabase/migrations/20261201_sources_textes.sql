-- Sources des textes publiés : pour chaque résumé de nouvelle histoire, nouveau titre ou évolution, les articles
-- d'où il vient, dans l'ordre d'affichage ([1], [2]… en exposant sur le site, chacun relié à l'article).
-- Migration additive : nouvelle table, nouvelle fonction d'écriture ; aucune fonction existante n'est remplacée.

create table if not exists public.texte_sources (
  id          bigserial primary key,
  thread_id   bigint not null references public.threads(id) on delete cascade,
  update_id   bigint references public.thread_updates(id) on delete cascade,   -- évolution ; null pour résumé et titre
  champ       text not null check (champ in ('resume', 'titre', 'evolution')),
  run_id      bigint,
  rang        smallint not null check (rang between 1 and 20),                  -- numéro affiché : [rang]
  article_url text not null references public.articles(url) on delete cascade,
  cree_le     timestamptz not null default now()
);
create unique index if not exists texte_sources_unique
  on public.texte_sources (thread_id, champ, coalesce(update_id, 0), coalesce(run_id, 0), rang);
create index if not exists texte_sources_thread on public.texte_sources (thread_id);
create index if not exists texte_sources_update on public.texte_sources (update_id) where update_id is not null;

-- Lecture publique, comme thread_updates (les adresses d'articles sont déjà publiques) ; écriture par la fonction seule
alter table public.texte_sources enable row level security;
drop policy if exists "public read texte_sources" on public.texte_sources;
create policy "public read texte_sources" on public.texte_sources for select using (true);
revoke all on table public.texte_sources from anon, authenticated;
grant select on table public.texte_sources to anon, authenticated;

-- payload : {run_id, textes: [{champ, texte, membre (adresse d'un article du groupe, pour retrouver l'histoire),
--                              sources: [adresses, dans l'ordre d'affichage]}]}
-- Appelée par le worker après ingest_run_v2 : l'histoire est retrouvée par thread_articles, l'évolution par
-- thread_updates (même histoire, même passage, même texte). Retourne le nombre de sources enregistrées.
create or replace function public.news_sources_textes(payload jsonb)
returns integer
language plpgsql security definer set search_path to ''
as $function$
declare
  v_run bigint := nullif(payload->>'run_id', '')::bigint;
  t jsonb;
  v_thread bigint;
  v_update bigint;
  v_n integer := 0;
  v_k integer;
begin
  for t in select * from jsonb_array_elements(coalesce(payload->'textes', '[]'::jsonb)) loop
    select ta.thread_id into v_thread from public.thread_articles ta where ta.article_url = t->>'membre';
    continue when v_thread is null or (t->>'champ') not in ('resume', 'titre', 'evolution');
    v_update := null;
    if t->>'champ' = 'evolution' then
      select u.id into v_update from public.thread_updates u
       where u.thread_id = v_thread and u.run_id is not distinct from v_run and u.text = btrim(t->>'texte')
       order by u.id desc limit 1;
      continue when v_update is null;
    end if;
    insert into public.texte_sources (thread_id, update_id, champ, run_id, rang, article_url)
    select v_thread, v_update, t->>'champ', v_run, s.rang::smallint, s.url
    from jsonb_array_elements_text(coalesce(t->'sources', '[]'::jsonb)) with ordinality as s(url, rang)
    where s.rang <= 20 and exists (select 1 from public.articles a where a.url = s.url)
    on conflict do nothing;
    get diagnostics v_k = row_count;
    v_n := v_n + v_k;
  end loop;
  return v_n;
end;
$function$;
revoke all on function public.news_sources_textes(jsonb) from public, anon, authenticated;
grant execute on function public.news_sources_textes(jsonb) to service_role;

-- Lecture pour le site, par exemple :
--   texte_sources?thread_id=in.(1,2)&select=thread_id,update_id,champ,rang,article_url,articles(domain,title_guess)&order=rang
-- puis, pour chaque texte, des liens [rang] en exposant vers article_url (titre au survol : domaine — titre).
