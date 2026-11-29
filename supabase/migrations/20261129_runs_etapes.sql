-- Relevé par passage et garde-fous sur les empreintes (worker zimb-news). Additif pour les tables ;
-- news_empreintes_connues et news_apres_run (créées le 29/11 par les migrations 20261129_*) sont remplacées.
--
-- runs.etapes : ce que chaque étape a retenu ou écarté et la taille de ce qui part chez Claude (sans les textes),
--   pour savoir où vont les tokens.
-- news_empreintes.domaine : média de la première version d'un texte. Un texte déjà écarté n'est ignoré que s'il
--   reparaît sous le même slug ou chez un autre média (reprise) ; même média et autre slug avec le même début
--   de texte, c'est un habillage commun (bandeau, chapô) : l'article est analysé normalement.
-- news_sources ne compte plus les copies ignorées d'un texte déjà écarté (elles ne disent rien du média).

alter table public.runs add column if not exists etapes jsonb;
alter table public.news_empreintes add column if not exists domaine text not null default '';

drop function if exists public.news_empreintes_connues(text[]);
create function public.news_empreintes_connues(liste text[])
returns table(empreinte text, slug text, domaine text, thread_id bigint, n integer, n_analyse integer)
language sql stable security definer set search_path to ''
as $function$
  select e.empreinte, e.slug, e.domaine, e.thread_id, e.n, e.n_analyse
  from public.news_empreintes e
  where e.empreinte = any(liste) and not e.ambigu and e.vu_le > now() - interval '3 days'
$function$;
revoke all on function public.news_empreintes_connues(text[]) from public, anon, authenticated;
grant execute on function public.news_empreintes_connues(text[]) to service_role;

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
           tri_output_tokens  = nullif(payload->>'tri_output_tokens', '')::int,
           etapes             = case when jsonb_typeof(payload->'etapes') = 'object' then payload->'etapes' else etapes end
     where id = v_run;
  end if;

  if jsonb_typeof(payload->'empreintes') = 'array' then
    with l as (
      select x->>'e' as e, coalesce(x->>'s', '') as s, lower(coalesce(x->>'d', '')) as d, x->>'u' as u,
             coalesce((x->>'a')::boolean, true) as a
      from jsonb_array_elements(payload->'empreintes') x
      where coalesce(x->>'e', '') <> ''
    ), r as (
      select l.e, min(l.s) as s, min(l.d) as d, count(distinct l.u)::int as k, bool_or(l.a) as a,
             min(ta.thread_id) as tid, count(distinct ta.thread_id) > 1 as plusieurs
      from l left join public.thread_articles ta on ta.article_url = l.u
      group by l.e
    )
    -- n_analyse inséré à 0 quand le texte n'a pas été analysé à ce passage (reprise ou texte déjà écarté)
    insert into public.news_empreintes as x (empreinte, slug, domaine, thread_id, ambigu, n, n_analyse)
    select r.e, r.s, r.d, r.tid, r.plusieurs, r.k, case when r.a then r.k else 0 end from r
    on conflict (empreinte) do update
      -- écarté puis retenu (texte devenu très repris) : il suit désormais l'histoire ; rattaché puis écarté,
      -- ou rattaché à deux histoires différentes : texte d'habillage commun, empreinte inutilisable
      set ambigu    = x.ambigu or excluded.ambigu
                      or (x.thread_id is not null and x.thread_id is distinct from excluded.thread_id),
          thread_id = coalesce(x.thread_id, excluded.thread_id),
          domaine   = case when x.domaine = '' then excluded.domaine else x.domaine end,
          n         = x.n + excluded.n,
          n_analyse = case when excluded.n_analyse > 0 then x.n + excluded.n else x.n_analyse end,
          vu_le     = now();
    get diagnostics v_n = row_count;
    delete from public.news_empreintes where vu_le < now() - interval '7 days';

    -- statistiques par source : chaque adresse décidée une fois (analysée à ce passage, ou rattachée)
    insert into public.news_sources as s (domaine, analyses, gardes)
    select d.domaine, count(*), count(*) filter (where d.garde)
    from (
      select distinct on (x->>'u') lower(x->>'d') as domaine, coalesce((x->>'a')::boolean, true) as a,
             exists (select 1 from public.thread_articles ta where ta.article_url = x->>'u') as garde
      from jsonb_array_elements(payload->'empreintes') x
      where coalesce(x->>'d', '') <> '' and coalesce(x->>'u', '') <> ''
    ) d
    where d.a or d.garde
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
