-- API v1 des actus : ce qu'il faut à l'application pour afficher le fil comme le site.
-- - details.evolutions dans api_v1_catalogue et api_v1_changements : les 10 dernières évolutions de l'histoire
--   ([{texte, le}], la plus récente d'abord). Champ ajouté : la forme existante ne change pas.
-- - api_v1_a_la_une (nouvelle) : « En ce moment », le classement de top_stories (médias différents sur les
--   `heures` dernières heures, les plus récents comptant davantage), dans la forme commune, avec
--   details.rang, details.score, details.nb_sources_fenetre et details.nb_articles_fenetre.

create or replace function public.api_v1_catalogue(lim integer default 50, cat text default null, tag text default null)
returns jsonb
language sql stable
set search_path to 'public'
as $function$
  select jsonb_build_object(
    'version', 1,
    'projet', 'news',
    'maj', (select max(r.finished_at) from public.runs r where r.status in ('ok', 'no_data')),
    'elements', coalesce(jsonb_agg(jsonb_build_object(
      'id', 'news:' || f.id,
      'type', 'histoire',
      'titre', f.title,
      'sous_titre', f.category || ' · ' || f.n_sources_total || case when f.n_sources_total > 1 then ' sources' else ' source' end,
      'description', f.summary,
      'image', null,
      'url', f.sources -> 0 ->> 'url',
      'etiquettes', to_jsonb(array[f.category] || coalesce(f.tags, '{}'::text[])),
      'dispo_nc', null,
      'date', f.last_seen,
      'note', null,
      'details', jsonb_build_object(
        'categorie', f.category,
        'premiere_vue', f.first_seen,
        'derniere_vue', f.last_seen,
        'maj', f.updated_at,
        'nb_sources', f.n_sources_total,
        'nb_articles', f.n_articles_total,
        'nb_versions', f.n_versions,
        'tags', coalesce(f.tags, '{}'::text[]),
        'sources', f.sources,
        'evolutions', (select coalesce(jsonb_agg(jsonb_build_object('texte', u.text, 'le', u.created_at) order by u.created_at desc), '[]'::jsonb)
                       from (select text, created_at from public.thread_updates
                             where thread_id = f.id order by created_at desc limit 10) u)
      )
    ) order by f.ordinality), '[]'::jsonb)
  )
  from public.feed(null, null, least(greatest(coalesce(lim, 50), 1), 200), cat, tag) with ordinality f;
$function$;

create or replace function public.api_v1_changements(depuis timestamp with time zone default null, apres_id bigint default 0, lim integer default 100)
returns jsonb
language sql stable
set search_path to 'public'
as $function$
  with cible as (
    select t.*, greatest(t.updated_at, t.last_seen) as change
    from public.threads t
    where (greatest(t.updated_at, t.last_seen), t.id) >
          (coalesce(depuis, now() - interval '48 hours'), coalesce(apres_id, 0))
    order by greatest(t.updated_at, t.last_seen), t.id
    limit least(greatest(coalesce(lim, 100), 1), 200) + 1
  ),
  lot as (
    select * from cible order by change, id limit least(greatest(coalesce(lim, 100), 1), 200)
  ),
  enrichi as (
    select l.*,
      (select count(distinct a.domain)::int from public.thread_articles ta join public.articles a on a.url = ta.article_url where ta.thread_id = l.id) as n_sources,
      (select count(*)::int from public.thread_articles ta where ta.thread_id = l.id and not ta.is_mirror) as n_articles,
      (select count(*)::int from public.thread_versions v where v.thread_id = l.id) as n_versions,
      (select jsonb_agg(jsonb_build_object('url', x.url, 'domain', x.domain, 'title', x.title_guess, 'at', x.at) order by x.at desc)
         from (select a.url, a.domain, a.title_guess, coalesce(a.observed_at, ta.added_at) as at
               from public.thread_articles ta join public.articles a on a.url = ta.article_url
               where ta.thread_id = l.id order by 4 desc limit 15) x) as sources,
      (select coalesce(jsonb_agg(jsonb_build_object('texte', u.text, 'le', u.created_at) order by u.created_at desc), '[]'::jsonb)
         from (select text, created_at from public.thread_updates
               where thread_id = l.id order by created_at desc limit 10) u) as evolutions
    from lot l
  )
  select jsonb_build_object(
    'version', 1,
    'projet', 'news',
    'maj', now(),
    'elements', coalesce((select jsonb_agg(jsonb_build_object(
      'id', 'news:' || e.id,
      'type', 'histoire',
      'titre', e.title,
      'sous_titre', e.category || ' · ' || e.n_sources || case when e.n_sources > 1 then ' sources' else ' source' end,
      'description', e.summary,
      'image', null,
      'url', e.sources -> 0 ->> 'url',
      'etiquettes', to_jsonb(array[e.category] || coalesce(e.tags, '{}'::text[])),
      'dispo_nc', null,
      'date', e.last_seen,
      'note', null,
      'details', jsonb_build_object(
        'categorie', e.category, 'premiere_vue', e.first_seen, 'derniere_vue', e.last_seen, 'maj', e.updated_at,
        'nb_sources', e.n_sources, 'nb_articles', e.n_articles, 'nb_versions', e.n_versions,
        'tags', coalesce(e.tags, '{}'::text[]), 'sources', e.sources, 'evolutions', e.evolutions)
    ) order by e.change, e.id) from enrichi e), '[]'::jsonb),
    'curseur', (select jsonb_build_object('depuis', l.change, 'apres_id', l.id) from lot l order by l.change desc, l.id desc limit 1),
    'suite', (select count(*) from cible) > (select count(*) from lot)
  );
$function$;

create or replace function public.api_v1_a_la_une(heures integer default 3, lim integer default 10, cat text default null, tag text default null)
returns jsonb
language sql stable
set search_path to 'public'
as $function$
  select jsonb_build_object(
    'version', 1,
    'projet', 'news',
    'maj', (select max(r.finished_at) from public.runs r where r.status in ('ok', 'no_data')),
    'heures', least(greatest(coalesce(heures, 3), 1), 24),
    'elements', coalesce(jsonb_agg(jsonb_build_object(
      'id', 'news:' || s.id,
      'type', 'histoire',
      'titre', s.title,
      'sous_titre', s.category || ' · ' || s.n_sources_total || case when s.n_sources_total > 1 then ' sources' else ' source' end,
      'description', s.summary,
      'image', null,
      'url', s.sources -> 0 ->> 'url',
      'etiquettes', to_jsonb(array[s.category] || coalesce(s.tags, '{}'::text[])),
      'dispo_nc', null,
      'date', s.last_seen,
      'note', null,
      'details', jsonb_build_object(
        'categorie', s.category,
        'premiere_vue', s.first_seen,
        'derniere_vue', s.last_seen,
        'maj', s.updated_at,
        'nb_sources', s.n_sources_total,
        'nb_articles', s.n_articles_total,
        'nb_versions', s.n_versions,
        'tags', coalesce(s.tags, '{}'::text[]),
        'sources', s.sources,
        'evolutions', (select coalesce(jsonb_agg(jsonb_build_object('texte', u.text, 'le', u.created_at) order by u.created_at desc), '[]'::jsonb)
                       from (select text, created_at from public.thread_updates
                             where thread_id = s.id order by created_at desc limit 10) u),
        'rang', s.rang,
        'score', s.score,
        'nb_sources_fenetre', s.n_sources_window,
        'nb_articles_fenetre', s.n_articles_window
      )
    ) order by s.rang), '[]'::jsonb)
  )
  from (
    select t.*, row_number() over (order by t.score desc, t.n_sources_window desc, t.last_seen desc, t.id desc) as rang
    from public.top_stories(least(greatest(coalesce(heures, 3), 1), 24), least(greatest(coalesce(lim, 10), 1), 30), cat, tag) t
  ) s;
$function$;
grant execute on function public.api_v1_a_la_une(integer, integer, text, text) to anon, authenticated, service_role;
