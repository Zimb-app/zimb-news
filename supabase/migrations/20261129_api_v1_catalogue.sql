-- API publique v1 de news.zimb.app : histoires récentes au format commun des projets zimb
-- (id, type, titre, sous_titre, description, image, url, etiquettes, dispo_nc, date, note, details).
-- Lecture seule, droits de l'appelant (RLS appliquée), 200 histoires au plus par appel.
-- Appel : GET https://rtygalgkixjttiezdcym.supabase.co/rest/v1/rpc/api_v1_catalogue?lim=50&cat=…&tag=…&apikey=<clé publique>
create or replace function public.api_v1_catalogue(lim integer default 50, cat text default null, tag text default null)
returns jsonb
language sql
stable
security invoker
set search_path = public
as $$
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
        'sources', f.sources
      )
    ) order by f.ordinality), '[]'::jsonb)
  )
  from public.feed(null, null, least(greatest(coalesce(lim, 50), 1), 200), cat, tag) with ordinality f;
$$;

revoke all on function public.api_v1_catalogue(integer, text, text) from public;
grant execute on function public.api_v1_catalogue(integer, text, text) to anon, authenticated, service_role;
