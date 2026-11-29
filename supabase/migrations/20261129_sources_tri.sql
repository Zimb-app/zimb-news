-- Filtre par source et premier tri par Haiku (worker zimb-news). Additif pour les tables ;
-- news_apres_run (créée le même jour, migrations 20261129_empreintes_*) est remplacée pour tenir les statistiques.
--
-- news_sources : par domaine, nombre d'articles dont le sort a été décidé (analysés par Claude, Haiku ou les
--   embeddings, reprises, copies de textes déjà écartés) et nombre de ceux qui ont été gardés dans une histoire.
--   Un domaine avec au moins 30 articles décidés et aucun gardé n'est plus analysé (sauf un article sur dix,
--   pour qu'une source qui change puisse revenir). Amorcé sur l'historique de seen_urls.

create table if not exists public.news_sources (
  domaine  text primary key,
  analyses integer not null default 0,
  gardes   integer not null default 0,
  maj      timestamptz not null default now()
);
alter table public.news_sources enable row level security;
revoke all on table public.news_sources from anon, authenticated;

-- amorçage : tout article vu jusqu'ici a été décidé (envoyé à Claude ou rattaché automatiquement)
insert into public.news_sources (domaine, analyses, gardes)
select d.dom, count(*), count(*) filter (where d.kept)
from (
  select lower(split_part(split_part(regexp_replace(s.url, '^https?://(www\.)?', '', 'i'), '/', 1), ':', 1)) as dom,
         exists (select 1 from public.thread_articles ta where ta.article_url = s.url) as kept
  from public.seen_urls s
) d
where d.dom <> ''
group by d.dom
on conflict (domaine) do nothing;

-- consommation du premier tri (Haiku)
alter table public.runs add column if not exists tri_input_tokens integer;
alter table public.runs add column if not exists tri_output_tokens integer;

create or replace function public.news_sources_ignorees(min_analyses integer default 30)
returns setof text
language sql stable security definer set search_path to ''
as $function$
  select s.domaine from public.news_sources s
  where s.gardes = 0 and s.analyses >= greatest(min_analyses, 1)
$function$;
revoke all on function public.news_sources_ignorees(integer) from public, anon, authenticated;
grant execute on function public.news_sources_ignorees(integer) to service_role;

-- payload.empreintes : [{u: url, e: empreinte, s: slug, d: domaine, a: analysé à ce passage}]
create or replace function public.news_apres_run(payload jsonb)
returns jsonb
language plpgsql security definer set search_path to ''
as $function$
declare
  v_run bigint := nullif(payload->>'run_id', '')::bigint;
  v_m   jsonb  := payload->'manifeste';
  v_id  bigint;
  v_n   integer := 0;
begin
  if v_run is not null then
    update public.runs
       set cache_read_tokens  = nullif(payload->>'cache_read_tokens', '')::int,
           cache_write_tokens = nullif(payload->>'cache_write_tokens', '')::int,
           tri_input_tokens   = nullif(payload->>'tri_input_tokens', '')::int,
           tri_output_tokens  = nullif(payload->>'tri_output_tokens', '')::int
     where id = v_run;
  end if;

  if jsonb_typeof(payload->'empreintes') = 'array' then
    with l as (
      select x->>'e' as e, coalesce(x->>'s', '') as s, x->>'u' as u, coalesce((x->>'a')::boolean, true) as a
      from jsonb_array_elements(payload->'empreintes') x
      where coalesce(x->>'e', '') <> ''
    ), r as (
      select l.e, min(l.s) as s, count(distinct l.u)::int as k, bool_or(l.a) as a,
             min(ta.thread_id) as tid, count(distinct ta.thread_id) > 1 as plusieurs
      from l left join public.thread_articles ta on ta.article_url = l.u
      group by l.e
    )
    -- n_analyse inséré à 0 quand le texte n'a pas été analysé à ce passage (reprise ou texte déjà écarté)
    insert into public.news_empreintes as x (empreinte, slug, thread_id, ambigu, n, n_analyse)
    select r.e, r.s, r.tid, r.plusieurs, r.k, case when r.a then r.k else 0 end from r
    on conflict (empreinte) do update
      -- écarté puis retenu (texte devenu très repris) : il suit désormais l'histoire ; rattaché puis écarté,
      -- ou rattaché à deux histoires différentes : texte d'habillage commun, empreinte inutilisable
      set ambigu    = x.ambigu or excluded.ambigu
                      or (x.thread_id is not null and x.thread_id is distinct from excluded.thread_id),
          thread_id = coalesce(x.thread_id, excluded.thread_id),
          n         = x.n + excluded.n,
          n_analyse = case when excluded.n_analyse > 0 then x.n + excluded.n else x.n_analyse end,
          vu_le     = now();
    get diagnostics v_n = row_count;
    delete from public.news_empreintes where vu_le < now() - interval '7 days';

    -- statistiques par source : chaque adresse décidée une fois
    insert into public.news_sources as s (domaine, analyses, gardes)
    select d.domaine, count(*), count(*) filter (where d.garde)
    from (
      select distinct on (x->>'u') lower(x->>'d') as domaine,
             exists (select 1 from public.thread_articles ta where ta.article_url = x->>'u') as garde
      from jsonb_array_elements(payload->'empreintes') x
      where coalesce(x->>'d', '') <> '' and coalesce(x->>'u', '') <> ''
    ) d
    group by d.domaine
    on conflict (domaine) do update
      set analyses = s.analyses + excluded.analyses,
          gardes   = s.gardes + excluded.gardes,
          maj      = now();
  end if;

  if jsonb_typeof(v_m) = 'object' then
    v_id := nullif(v_m->>'id', '')::bigint;
    if v_id is null then
      insert into public.news_manifestes (modele, texte, etat, journal)
      values (v_m->>'modele', v_m->>'texte', coalesce(v_m->'etat', '{}'::jsonb),
              case when jsonb_typeof(v_m->'ajout') = 'object' then jsonb_build_array(v_m->'ajout') else '[]'::jsonb end)
      returning id into v_id;
      delete from public.news_manifestes where id <> v_id and utilise_le < now() - interval '2 days';
    else
      update public.news_manifestes m
         set etat       = coalesce(v_m->'etat', m.etat),
             journal    = case when jsonb_typeof(v_m->'ajout') = 'object'
                               then m.journal || jsonb_build_array(v_m->'ajout') else m.journal end,
             utilise_le = now()
       where m.id = v_id;
    end if;
  end if;

  return jsonb_build_object('manifeste', v_id, 'empreintes', v_n);
end;
$function$;
revoke all on function public.news_apres_run(jsonb) from public, anon, authenticated;
grant execute on function public.news_apres_run(jsonb) to service_role;
