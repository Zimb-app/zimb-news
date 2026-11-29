-- Empreintes : un texte écarté par Claude n'est plus réanalysé, sauf s'il est beaucoup repris.
-- n         : nombre d'adresses où ce texte est paru (toutes, même celles qui n'ont pas été renvoyées à Claude)
-- n_analyse : valeur de n lors de la dernière analyse par Claude (le worker ne le renvoie que si n a au moins
--             doublé depuis, et au moins 3 fois en tout)
-- Additif pour la table ; les deux fonctions remplacées datent de la migration 20261129_empreintes_manifeste.

alter table public.news_empreintes add column if not exists n_analyse integer not null default 1;

drop function if exists public.news_empreintes_connues(text[]);
create function public.news_empreintes_connues(liste text[])
returns table(empreinte text, slug text, thread_id bigint, n integer, n_analyse integer)
language sql stable security definer set search_path to ''
as $function$
  select e.empreinte, e.slug, e.thread_id, e.n, e.n_analyse
  from public.news_empreintes e
  where e.empreinte = any(liste) and not e.ambigu and e.vu_le > now() - interval '3 days'
$function$;
revoke all on function public.news_empreintes_connues(text[]) from public, anon, authenticated;
grant execute on function public.news_empreintes_connues(text[]) to service_role;

-- payload.empreintes : [{u: url, e: empreinte, s: slug, a: analysé par Claude (ou les embeddings) à ce passage}]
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
           cache_write_tokens = nullif(payload->>'cache_write_tokens', '')::int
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
