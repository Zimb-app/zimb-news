-- Empreintes et manifeste : réduire les tokens envoyés à Claude à chaque passage du worker.
-- Migration additive : deux tables, trois fonctions, deux colonnes facultatives sur runs.
-- Aucune fonction existante n'est remplacée (ingest_run_v2 reste telle quelle).
--
-- news_empreintes  : empreinte du début du texte de chaque article déjà traité → histoire obtenue
--                    (thread_id nul : écarté par Claude). Une reprise du même texte sous une autre
--                    adresse, à un passage suivant, est rattachée sans repasser par Claude.
--                    Une empreinte qui a donné deux résultats différents (texte d'habillage commun,
--                    par exemple un bandeau de lettre d'information) devient « ambiguë » et n'est plus utilisée.
-- news_manifestes  : texte figé des histoires suivies (le « manifeste ») et journal des changements
--                    ajoutés depuis. Le worker renvoie à Claude exactement les mêmes octets d'un passage
--                    à l'autre, ce qui permet la mise en cache du prompt (lecture facturée ~5 % du prix).
--                    « etat » : ce que le manifeste et son journal disent de chaque histoire (empreintes),
--                    pour n'ajouter au journal que ce qui a changé.

-- ---------------------------------------------------------------- tables
create table if not exists public.news_empreintes (
  empreinte text primary key,
  slug      text not null default '',
  thread_id bigint,
  ambigu    boolean not null default false,
  n         integer not null default 1,
  cree_le   timestamptz not null default now(),
  vu_le     timestamptz not null default now()
);
create index if not exists news_empreintes_vu_le on public.news_empreintes (vu_le);
alter table public.news_empreintes enable row level security;
revoke all on table public.news_empreintes from anon, authenticated;

create table if not exists public.news_manifestes (
  id         bigserial primary key,
  cree_le    timestamptz not null default now(),
  utilise_le timestamptz not null default now(),
  modele     text,
  texte      text not null,
  etat       jsonb not null default '{}'::jsonb,
  journal    jsonb not null default '[]'::jsonb
);
alter table public.news_manifestes enable row level security;
revoke all on table public.news_manifestes from anon, authenticated;
revoke all on sequence public.news_manifestes_id_seq from anon, authenticated;

-- tokens servis par le cache / écrits dans le cache (input_tokens ne compte que le reste, au plein tarif)
alter table public.runs add column if not exists cache_read_tokens integer;
alter table public.runs add column if not exists cache_write_tokens integer;

-- ---------------------------------------------------------------- lecture (worker uniquement)
create or replace function public.news_empreintes_connues(liste text[])
returns table(empreinte text, slug text, thread_id bigint)
language sql stable security definer set search_path to ''
as $function$
  select e.empreinte, e.slug, e.thread_id
  from public.news_empreintes e
  where e.empreinte = any(liste) and not e.ambigu and e.vu_le > now() - interval '3 days'
$function$;
revoke all on function public.news_empreintes_connues(text[]) from public, anon, authenticated;
grant execute on function public.news_empreintes_connues(text[]) to service_role;

create or replace function public.news_manifeste_courant()
returns table(id bigint, cree_le timestamptz, utilise_le timestamptz, modele text, texte text, etat jsonb, journal jsonb)
language sql stable security definer set search_path to ''
as $function$
  select m.id, m.cree_le, m.utilise_le, m.modele, m.texte, m.etat, m.journal
  from public.news_manifestes m
  order by m.id desc
  limit 1
$function$;
revoke all on function public.news_manifeste_courant() from public, anon, authenticated;
grant execute on function public.news_manifeste_courant() to service_role;

-- ---------------------------------------------------------------- écriture, après ingest_run_v2
-- payload : {
--   run_id, cache_read_tokens, cache_write_tokens,
--   empreintes : [{u: url, e: empreinte, s: slug}]   (l'histoire est retrouvée par l'adresse dans thread_articles),
--   manifeste  : {id: null (nouveau) | id, modele, texte, etat, ajout: {le, texte} | null}
-- }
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
    insert into public.news_empreintes as x (empreinte, slug, thread_id)
    select distinct on (l->>'e') l->>'e', coalesce(l->>'s', ''), ta.thread_id
    from jsonb_array_elements(payload->'empreintes') l
    left join public.thread_articles ta on ta.article_url = l->>'u'
    where coalesce(l->>'e', '') <> ''
    order by l->>'e', ta.thread_id nulls last
    on conflict (empreinte) do update
      set ambigu = x.ambigu or x.thread_id is distinct from excluded.thread_id,
          n      = x.n + 1,
          vu_le  = now();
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
