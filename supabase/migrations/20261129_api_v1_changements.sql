-- Synchronisation incrémentale de l'API v1 (news.zimb.app) : les histoires nouvelles ou modifiées
-- depuis un curseur (date, id), dans la forme commune des catalogues zimb.
-- Première synchronisation : depuis = null → les histoires des dernières 48 h.
-- Réponse : { version, projet, maj, elements[], curseur: {depuis, apres_id}, suite }
-- Tant que « suite » vaut true, rappeler avec le curseur renvoyé.
-- Appel : GET https://rtygalgkixjttiezdcym.supabase.co/rest/v1/rpc/api_v1_changements?depuis=…&apres_id=…&lim=100&apikey=<clé publique>
-- (définition complète appliquée le 29/11/2026 ; voir la base pour la version en vigueur)
create or replace function public.api_v1_changements(depuis timestamptz default null, apres_id bigint default 0, lim integer default 100)
returns jsonb
language sql
stable
security invoker
set search_path = public
as $$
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
               where ta.thread_id = l.id order by 4 desc limit 15) x) as sources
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
        'tags', coalesce(e.tags, '{}'::text[]), 'sources', e.sources)
    ) order by e.change, e.id) from enrichi e), '[]'::jsonb),
    'curseur', (select jsonb_build_object('depuis', l.change, 'apres_id', l.id) from lot l order by l.change desc, l.id desc limit 1),
    'suite', (select count(*) from cible) > (select count(*) from lot)
  );
$$;

revoke all on function public.api_v1_changements(timestamptz, bigint, integer) from public;
grant execute on function public.api_v1_changements(timestamptz, bigint, integer) to anon, authenticated, service_role;
