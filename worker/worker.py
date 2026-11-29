"""Worker zimb-news.

Toutes les 15 min (GitHub Actions) :
1. liste les derniers fichiers GDELT publiés sur Hugging Face (openalphalab/gdelt-news)
2. lit les articles en français avec DuckDB et écarte les adresses déjà traitées
3. regroupe les reprises d'un même article (titres d'un même groupe de presse)
4. empreintes : un texte déjà traité lors d'un passage précédent (même début de texte sous une autre
   adresse) suit l'histoire de sa première version sans repasser par Claude
5. embeddings : rattachement automatique des articles évidents
6. envoie à Claude le reste des articles avec le MANIFESTE des histoires suivies et son JOURNAL :
   le manifeste et le journal sont renvoyés à l'identique d'un passage à l'autre (seul le journal
   s'allonge de ce qui a changé), ce qui permet la mise en cache du prompt ; Claude rattache chaque
   article à une histoire existante (en notant l'évolution) ou crée une nouvelle histoire
7. enregistre le résultat dans Supabase (fonctions ingest_run_v2 puis news_apres_run)

Variables d'environnement :
  SUPABASE_URL, SUPABASE_SECRET_KEY   (obligatoires)
  ANTHROPIC_API_KEY                   (obligatoire sauf DRY_RUN=1)
  HF_TOKEN                            (facultatif, évite les limites de débit Hugging Face)
  CLAUDE_MODEL   (défaut claude-opus-5-5)   CLAUDE_EFFORT (défaut medium)
  WINDOW_MINUTES (défaut 15)                ACTIVE_HOURS (défaut 6 : histoires proposées au rattachement)
  MANIFESTE_HEURES (défaut 6 : durée de vie d'un manifeste avant reconstruction)
  DRY_RUN=1 : lit GDELT et les histoires actives, affiche le prompt, n'appelle pas Claude et n'écrit rien
"""

from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import anthropic
import duckdb
import httpx
import numpy as np

REPO = "openalphalab/gdelt-news"
HF_API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/data"
HF_FILE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"

MODEL = os.environ.get("CLAUDE_MODEL") or "claude-opus-5-5"
EFFORT = os.environ.get("CLAUDE_EFFORT") or "medium"
WINDOW = dt.timedelta(minutes=int(os.environ.get("WINDOW_MINUTES") or 15))   # premier passage seulement
LOT = dt.timedelta(minutes=30)   # au plus 30 min de fichiers GDELT par passage (2 publications de 15 min)
RATTRAPAGE = dt.timedelta(hours=float(os.environ.get("RATTRAPAGE_HEURES") or 6))   # au-delà, trop ancien
ACTIVE_HOURS = int(os.environ.get("ACTIVE_HOURS") or 6)
DRY_RUN = os.environ.get("DRY_RUN") == "1"
MAX_ARTICLES = 400
MAX_THREADS = 120       # histoires actives lues : rattachement automatique et manifeste (mis en cache, donc peu coûteux)
SNIPPET_CHARS = 320

# Manifeste et mise en cache du prompt (cache d'une heure : un passage toutes les 15 min le garde chaud ;
# lecture facturée ~5 % du prix normal, écriture 2 fois le prix normal)
MANIFESTE_HEURES = float(os.environ.get("MANIFESTE_HEURES") or 6)   # au-delà, manifeste reconstruit
CACHE_MINUTES = 55       # sans appel depuis plus longtemps, le cache a expiré : autant repartir d'un manifeste neuf
JOURNAL_MAX = 40         # entrées de journal avant reconstruction
CACHE = {"type": "ephemeral", "ttl": "1h"}

# Embeddings (modèle libre, exécuté dans le worker) — seuils calibrés sur les histoires réelles :
# article ↔ bonne histoire ≈ 0,68 (médiane), article ↔ meilleure mauvaise histoire ≈ 0,36
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBED_CACHE = os.environ.get("EMBED_CACHE") or None
AUTO_ATTACH = float(os.environ.get("AUTO_ATTACH") or 0.65)   # rattachement sans Claude au-dessus de ce score…
AUTO_MARGIN = 0.10                                           # …et avec cette avance sur la 2e histoire
EMPREINTE_SIM = 0.45     # texte déjà vu sous un autre slug : rattaché à la même histoire si l'article lui ressemble assez
# Texte déjà écarté par Claude : plus jamais réanalysé, sauf s'il devient très repris — au moins REPRISES_SEUIL
# parutions en tout, et deux fois plus qu'à sa dernière analyse (on le revoit à 3, 6, 12… parutions, pas à chaque copie)
REPRISES_SEUIL = 3
ECHECS_MAX = 4          # échecs de suite sur un même lot avant de le sauter

# Sources jamais gardées : au moins SOURCES_MIN articles décidés et aucun gardé → plus analysées,
# sauf un article sur SOURCES_EXPLORATION (une source qui change peut revenir)
SOURCES_MIN = int(os.environ.get("SOURCES_MIN") or 30)
SOURCES_EXPLORATION = 10

# Premier tri par un modèle peu coûteux (Haiku 5.5, ~20 fois moins cher en entrée que Sonnet 5.5) :
# il écarte ce qui n'est manifestement pas de l'actualité avant l'appel principal. TRI_MODEL=aucun pour désactiver.
TRI_MODEL = os.environ.get("TRI_MODEL") or "claude-haiku-5-5"

CATEGORIES = ["politique", "international", "économie", "société", "faits divers",
              "sport", "culture", "sciences et tech", "santé", "environnement", "autre"]
MAX_TAGS = 3
KNOWN_TAGS = 80   # sujets de la semaine rappelés à Claude pour qu'il les réutilise à l'identique


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def empreinte(*parts) -> str:
    """Empreinte courte et stable (même calcul d'un passage à l'autre)."""
    brut = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(brut.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- Hugging Face

def hf_headers() -> dict:
    token = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def parse_stamp(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)


def list_recent_files(http: httpx.Client, now: dt.datetime) -> list[tuple[str, dt.datetime, dt.datetime]]:
    """Fichiers Parquet des dossiers du jour et de la veille (UTC) : (chemin, début, fin)."""
    files = []
    for day in (now, now - dt.timedelta(days=1)):
        r = http.get(f"{HF_API}/{day:%Y/%m/%d}", headers=hf_headers())
        if r.status_code == 404:
            continue
        r.raise_for_status()
        for entry in r.json():
            m = re.search(r"(\d{14})-(\d{14})\.parquet$", entry.get("path", ""))
            if m:
                files.append((entry["path"], parse_stamp(m.group(1)), parse_stamp(m.group(2))))
    return sorted(files, key=lambda f: f[2])


def choisir_fichiers(files: list[tuple[str, dt.datetime, dt.datetime]], previous: dt.datetime | None,
                     lot: dt.timedelta = LOT):
    """Fichiers à lire : reprise là où le dernier passage réussi s'est arrêté (rien n'est sauté après un retard
    du cron, une panne ou une erreur), par lots d'au plus LOT — un retard se rattrape en quelques passages.
    Retourne (début de fenêtre, fichiers choisis, nombre de fichiers laissés aux passages suivants)."""
    dernier = files[-1][2]
    debut = previous or dernier - WINDOW
    plancher = dernier - RATTRAPAGE
    if debut < plancher:
        log(f"Retard de {(dernier - debut).total_seconds() / 3600:.1f} h : fichiers antérieurs à "
            f"{plancher:%d/%m %H:%M} UTC ignorés (trop anciens pour l'actualité du moment).")
        debut = plancher
    pending = [f for f in files if f[2] > debut]
    selected = [f for f in pending if f[2] < pending[0][2] + lot]
    return debut, selected, len(pending) - len(selected)


def download(http: httpx.Client, path: str, dest: Path) -> Path:
    out = dest / Path(path).name
    with http.stream("GET", HF_FILE + path, headers=hf_headers(), follow_redirects=True) as r:
        r.raise_for_status()
        with out.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    return out


# --------------------------------------------------------------------------- Articles

def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def domain_of(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _nettoyer_slug(s: str) -> str:
    s = re.sub(r"\.(php|html?|aspx?)$", "", s.lower())
    for _ in range(3):  # plusieurs identifiants peuvent s'enchaîner (4265337-20261125-…)
        s = re.sub(r"[_.-]?\d{5,}[_.-]?$", "", s)   # identifiant final (…-13669313, .3000531.)
        s = re.sub(r"^\d{5,}[_.-]?", "", s)         # identifiant initial (4265337-…)
        s = re.sub(r"[_-][a-z0-9]{20,}$", "", s)    # identifiant opaque (…-6FKAWUKAX…)
    return s.strip("-_.")


def slug_of(url: str) -> str:
    """Dernier segment d'URL, sans extension ni identifiant numérique. S'il est trop court (…/titre-de-l-article/
    actualite/61234), le segment le plus proche de la fin qui ressemble à un titre (au moins 15 caractères et un tiret)."""
    seg = [p for p in urlparse(url).path.split("/") if p]
    if not seg:
        return ""
    s = _nettoyer_slug(seg[-1])
    if len(s) < 15:
        for p in reversed(seg[:-1]):
            c = _nettoyer_slug(p)
            if len(c) >= 15 and re.search(r"[-_]", c):
                return c
    return s


def title_from_slug(slug: str) -> str:
    words = re.sub(r"[-_]+", " ", slug).strip()
    return (words[:1].upper() + words[1:])[:160] if words else ""


# Mentions de service sans information (paywall, temps de lecture) retirées des extraits
SERVICE = re.compile(
    r"(?:\S+ )?tronqué\. Abonnez-vous pour lire l'article complet\.?|Abonnez-vous pour lire l'article complet\.?"
    r"|(?:\S+ )?Déjà abonné \? Je me connecte|Article réservé aux abonnés\.?|Cet article (?:vous est offert|est réservé aux abonnés)\.?"
    r"|(?:Temps de )?lecture ?: ?\d+ ?min\.?", re.I)
DEBUT_PHRASE = re.compile(r"[.!?»…]\s+(?=[A-ZÀ-ÖØ-Ý«\"“])")
ARCHIVE_JOURS = 60   # adresse datée (…/2019/07/…) de plus de 60 jours : page d'archive recrawlée, ignorée


def extrait(clean: str) -> str:
    """Extrait envoyé à Claude, pris dans les SNIPPET_CHARS premiers caractères du texte : sans mentions de
    service, et sans le bout de phrase initial (le texte reconstitué commence souvent au milieu d'une phrase :
    on repart du début de la phrase suivante s'il est dans les 120 premiers caractères)."""
    s = re.sub(r"\s+", " ", SERVICE.sub(" ", clean[:SNIPPET_CHARS])).strip()
    if s and not re.match(r"[A-ZÀ-ÖØ-Ý«\"“]", s):
        m = DEBUT_PHRASE.search(s[:120])
        if m:
            s = s[m.end():]
    return s


def adresse_archive(url: str, maintenant: dt.datetime) -> bool:
    m = re.search(r"/((?:19|20)\d{2})/(\d{1,2})/", urlparse(url).path)
    if not m or not 1 <= int(m.group(2)) <= 12:
        return False
    return dt.datetime(int(m.group(1)), int(m.group(2)), 1, tzinfo=dt.timezone.utc) \
        < maintenant - dt.timedelta(days=ARCHIVE_JOURS + 31)


def load_rows(paths: list[Path]) -> list[dict]:
    """Articles en français des fichiers, une ligne par adresse (sans regroupement)."""
    rows = duckdb.connect().execute(
        """
        SELECT source_url, date, text
        FROM read_parquet(?)
        WHERE language = 'fr' AND length(text) > 500
        QUALIFY row_number() OVER (PARTITION BY source_url ORDER BY length(text) DESC) = 1
        """,
        [[str(p) for p in paths]],
    ).fetchall()
    out, maintenant, courts, archives = [], dt.datetime.now(dt.timezone.utc), collections.Counter(), 0
    for url, date, text in rows:
        slug = slug_of(url)
        if len(slug) < 15:          # page d'accueil, rubrique, tag, forum, page de service
            courts[domain_of(url)] += 1
            continue
        if adresse_archive(url, maintenant):
            archives += 1
            continue
        clean = re.sub(r"\s+", " ", text).strip()
        out.append({
            "url": url,
            "domain": domain_of(url).split(":")[0],
            "title_guess": title_from_slug(slug),
            "snippet": extrait(clean),
            "observed_at": date,
            "_slug": slug,
            # empreinte du texte : regroupe les reprises dans le passage et, enregistrée en base, d'un passage à l'autre
            "_fp": hashlib.sha1(strip_accents(clean[:400].lower()).encode()).hexdigest()[:16],
        })
    if courts or archives:
        log(f"Ignorés : {sum(courts.values())} adresse(s) sans titre exploitable ("
            + ", ".join(f"{d} {n}" for d, n in courts.most_common(5)) + f"), {archives} page(s) d'archive datée(s)")
    return out


def group_mirrors(rows: list[dict]) -> list[dict]:
    """Regroupe les reprises syndiquées : même slug, ou même début de texte chez un autre média (chez le même
    média avec un autre slug, un début identique est un habillage commun : bandeau, chapô de rubrique)."""
    articles, index, habillages = [], {}, set()
    for art in rows:
        key = index.get(art["_slug"])
        if key is None and art["_fp"] not in habillages:
            key = index.get(art["_fp"])
            if key is not None and articles[key]["domain"] == art["domain"]:
                habillages.add(art["_fp"])   # début de texte commun à deux articles du même média : inutilisable
                index.pop(art["_fp"], None)
                key = None
        if key is not None:
            articles[key]["mirrors"].append(art)
            continue
        art["mirrors"] = []
        index[art["_slug"]] = len(articles)
        if art["_fp"] not in habillages:
            index[art["_fp"]] = len(articles)
        articles.append(art)
    return articles   # la limite MAX_ARTICLES s'applique à l'appel principal, après filtres et tri


_embedder = None


def embed(texts: list[str]) -> np.ndarray:
    """Vecteurs normalisés (similarité cosinus = produit scalaire)."""
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(EMBED_MODEL, cache_dir=EMBED_CACHE)
    m = np.array(list(_embedder.embed(texts)), dtype=np.float32)
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)


def filtrer_sources(articles: list[dict], ignorees: set[str]) -> tuple[list[dict], list[dict]]:
    """Retire les articles dont toutes les versions (article et reprises) viennent de sources jamais gardées,
    sauf un sur SOURCES_EXPLORATION (choisi par l'adresse : stable d'un passage à l'autre)."""
    gardes, filtres = [], []
    for a in articles:
        if ignorees and all(m["domain"] in ignorees for m in [a] + a["mirrors"]) \
                and int(hashlib.sha1(a["url"].encode()).hexdigest()[:8], 16) % SOURCES_EXPLORATION:
            filtres.append(a)
        else:
            gardes.append(a)
    return gardes, filtres


def empreinte_connue(art: dict, connues: dict) -> tuple[dict | None, bool, bool]:
    """Résultat d'un passage précédent pour ce texte (l'article ou l'une de ses reprises),
    puis : même slug ? autre média (reprise) ? — un média connu inconnu ('') ne compte pas comme autre."""
    for m in [art] + art["mirrors"]:
        hit = connues.get(m["_fp"])
        if hit:
            d = hit.get("domaine") or ""
            return hit, hit["slug"] == m["_slug"], bool(d) and d != m["domain"]
    return None, False, False


def route_articles(articles: list[dict], threads: list[dict], connues: dict | None = None) -> dict:
    """Répartit les articles :
    - reprises : texte déjà traité lors d'un passage précédent → même histoire, sans Claude ;
    - ecartes  : texte déjà écarté par Claude → ignoré, sauf s'il est devenu très repris
                 (il est alors renvoyé à Claude, avec son nombre de parutions : deja_vus) ;
    - auto     : rattachement automatique par embeddings ;
    - to_claude (dont les sondes) : décision par Claude."""
    connues = connues or {}
    S = None
    if articles and threads:
        A = embed([f"{a['title_guess']}. {a['snippet']}" for a in articles])
        T = embed([f"{t['title']}. {t['summary']}" for t in threads])
        S = A @ T.T
    col = {t["id"]: j for j, t in enumerate(threads)}

    reprises: dict[int, list[int]] = {}
    ecartes: list[int] = []
    deja_vus: dict[int, int] = {}
    auto: dict[int, list[int]] = {}
    rest = []
    for k, art in enumerate(articles):
        hit, meme_slug, autre_media = empreinte_connue(art, connues)
        if hit:
            tid = hit["thread_id"]
            # déjà écarté : ignoré s'il reparaît sous le même slug ou chez un autre média ; chez le même média
            # sous un autre slug, le début commun est un habillage (bandeau, chapô) : analysé normalement
            if tid is None and (meme_slug or autre_media):
                n_avant = hit.get("n") or 1
                total = n_avant + 1 + len(art["mirrors"])
                if total < max(REPRISES_SEUIL, 2 * (hit.get("n_analyse") or 1)):
                    ecartes.append(k)
                    continue
                deja_vus[k] = n_avant
            # histoire encore suivie, et même slug ou article assez proche d'elle (évite les textes d'habillage communs)
            if tid in col and (meme_slug or (S is not None and S[k, col[tid]] >= EMPREINTE_SIM)):
                reprises.setdefault(tid, []).append(k)
                continue
        if S is not None:
            order = np.argsort(-S[k])
            best = S[k, order[0]]
            second = S[k, order[1]] if len(order) > 1 else 0.0
            if best >= AUTO_ATTACH and best - second >= AUTO_MARGIN:
                auto.setdefault(int(order[0]), []).append(k)
                continue
        rest.append(k)

    # Une sonde par histoire complétée automatiquement : l'article le plus éloigné du résumé,
    # le plus susceptible d'apporter un fait nouveau (Claude rédige alors l'évolution)
    probes = {min(ks, key=lambda k: S[k, j]): j for j, ks in auto.items()}
    return {
        "reprises": reprises,
        "ecartes": ecartes,
        "deja_vus": deja_vus,
        "auto": {threads[j]["id"]: ks for j, ks in auto.items()},
        "probes": {k: threads[j]["id"] for k, j in probes.items()},
        "to_claude": sorted(rest + list(probes)),
    }


def public_fields(a: dict) -> dict:
    return {k: a[k] for k in ("url", "domain", "title_guess", "snippet", "observed_at")}


# --------------------------------------------------------------------------- Claude

SYSTEM = f"""Tu es secrétaire de rédaction pour un site qui suit les histoires dont la presse francophone parle le plus en ce moment.

On te donne :
- le MANIFESTE, établi il y a quelques heures au plus : les SUJETS DÉJÀ UTILISÉS CETTE SEMAINE, avec le nombre d'histoires qui les portent, puis les HISTOIRES DÉJÀ SUIVIES (identifiant, catégorie, sujets, titre, résumé abrégé, évolutions déjà connues) ;
- le JOURNAL, éventuellement vide : dans l'ordre, les histoires créées depuis le manifeste et les changements survenus depuis sur les histoires suivies. Une histoire du journal est une histoire déjà suivie, au même titre que celles du manifeste. Un nouveau titre, une catégorie ou des sujets indiqués dans le journal remplacent ceux du manifeste ; une évolution s'ajoute aux évolutions déjà connues ;
- les NOUVEAUX ARTICLES repérés par GDELT ces 15 dernières minutes : identifiant, média, titre déduit de l'URL, début du texte. Le texte est reconstitué automatiquement : il peut commencer au milieu d'une phrase, être dans le désordre ou contenir des répétitions.

Ta tâche :
1. Pour chaque nouvel article d'actualité, décide s'il traite d'une histoire déjà suivie (même événement précis, ou sa suite directe) ou d'une nouvelle histoire. Rattache-le à l'histoire existante dès que c'est le cas : il ne faut jamais créer de doublon d'une histoire déjà suivie, même si l'angle ou la formulation diffère.
2. Regroupe entre eux les nouveaux articles qui parlent d'une même nouvelle histoire. Un regroupement porte sur un événement précis, pas seulement sur un thème général.
3. Écarte ce qui n'est pas de l'actualité : programmes TV, horoscopes, jeux, promotions, recettes, conseils pratiques intemporels, pages de service. Un article peut n'appartenir à aucun groupe.
4. Pour une NOUVELLE histoire (existing_story_id = 0), donne en français :
   - title : titre factuel de 90 caractères maximum ;
   - summary : résumé neutre de 2 à 3 phrases, fondé uniquement sur les extraits, sans rien inventer ni extrapoler ;
   - update : chaîne vide ;
   - category : parmi {", ".join(CATEGORIES)} ;
   - tags : les sujets de l'histoire (voir point 7) ;
   - article_ids : les identifiants des nouveaux articles du groupe.
5. Pour une histoire DÉJÀ SUIVIE (existing_story_id = son identifiant), ne réécris pas le résumé :
   - title : chaîne vide, sauf si un fait nouveau change la nature de l'histoire (bilan, décision, dénouement) ; alors un nouveau titre ;
   - summary : chaîne vide ;
   - update : UNE phrase courte (25 mots maximum) avec le fait nouveau apporté par les nouveaux articles, seulement s'il n'est ni dans le résumé ni dans les évolutions déjà connues ; sinon chaîne vide ;
   - category : la catégorie actuelle ;
   - tags : les sujets actuels, complétés ou corrigés si besoin ;
   - article_ids : les identifiants des nouveaux articles rattachés.
6. Une nouvelle histoire couverte par un seul article n'est retenue que si elle est manifestement importante. N'inclus une histoire existante que si au moins un nouvel article s'y rattache.
7. Les sujets (tags) relient entre elles des histoires différentes qui relèvent d'un même dossier au fil de la semaine : 1 à {MAX_TAGS} expressions en minuscules, de 1 à 4 mots, qui nomment le dossier de fond plutôt que l'événement du jour (par exemple « droits de douane », « guerre en ukraine », « budget de l'état », « présidentielle 2027 », « intempéries », « sénégal »).
   - Réutilise À L'IDENTIQUE un sujet déjà utilisé cette semaine dès qu'il s'applique : c'est ce qui permet de voir qu'un même dossier revient d'un jour à l'autre. N'en crée un nouveau que si aucun ne convient.
   - Un nom de personne n'est un sujet que si elle est elle-même le dossier (par exemple « donald trump » pour sa politique commerciale), pas pour une simple déclaration.
   - Pas de sujet générique qui ne relie rien (« politique », « actualité », « décès », « faits divers », « justice »), ni de reprise de la catégorie."""

SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "existing_story_id": {"type": "integer"},
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "update": {"type": "string"},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "article_ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["existing_story_id", "title", "summary", "update", "category", "tags", "article_ids"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["groups"],
    "additionalProperties": False,
}


def thread_line(t: dict) -> str:
    tags = f" [sujets : {', '.join(t['tags'])}]" if t.get("tags") else ""
    line = f"[#{t['id']}] ({t['category']}){tags} {t['title']} — {t['summary']}"
    if t.get("updates"):
        line += "\n    Évolutions déjà connues : " + " | ".join(t["updates"])
    return line


def etat_histoire(t: dict) -> dict:
    """Ce que le manifeste (ou le journal) dit d'une histoire, sous forme d'empreintes."""
    return {"titre": empreinte(t["title"]), "cat": t["category"], "sujets": sorted(t.get("tags") or []),
            "evol": sorted({empreinte(u) for u in t.get("updates") or []})}


def construire_manifeste(threads: list[dict], known_tags: list[dict], quand: dt.datetime) -> tuple[str, dict]:
    """Texte figé du manifeste (histoires par identifiant croissant) et état correspondant.
    known_tags : sujets de la semaine ({tag, n_threads}), à réutiliser à l'identique."""
    ordre = sorted(threads, key=lambda t: t["id"])
    tags = ", ".join(f"{k['tag']} ({k['n_threads']})" for k in known_tags) or "(aucun)"
    texte = (f"MANIFESTE DU {quand:%d/%m/%Y %H:%M} UTC\n\nSUJETS DÉJÀ UTILISÉS CETTE SEMAINE :\n{tags}\n\n"
             "HISTOIRES DÉJÀ SUIVIES :\n" + ("\n".join(thread_line(t) for t in ordre) or "(aucune)"))
    return texte, {str(t["id"]): etat_histoire(t) for t in ordre}


def journal_depuis(etat: dict, threads: list[dict], quand: dt.datetime) -> tuple[str, dict]:
    """Entrée de journal : ce qui a changé depuis l'état connu (nouvelles histoires, titre, catégorie,
    sujets, évolutions). Chaîne vide si rien n'a changé. Retourne aussi le nouvel état."""
    etat = dict(etat)
    lignes = []
    for t in sorted(threads, key=lambda t: t["id"]):
        k, apres = str(t["id"]), etat_histoire(t)
        avant = etat.get(k)
        if avant is None:
            lignes.append(thread_line(t))
        else:
            parts = []
            if avant.get("titre") != apres["titre"]:
                parts.append(f"nouveau titre : {t['title']}")
            if avant.get("cat") != apres["cat"]:
                parts.append(f"catégorie : {t['category']}")
            if avant.get("sujets") != apres["sujets"]:
                parts.append("sujets : " + (", ".join(t.get("tags") or []) or "(aucun)"))
            connues = set(avant.get("evol") or [])
            # les évolutions arrivent de la plus récente à la plus ancienne : on les note dans l'ordre chronologique
            parts += [f"évolution : {u}" for u in reversed(t.get("updates") or []) if empreinte(u) not in connues]
            if parts:
                lignes.append(f"[#{t['id']}] " + " ; ".join(parts))
            apres["evol"] = sorted(connues | set(apres["evol"]))
        etat[k] = apres
    if not lignes:
        return "", etat
    return f"JOURNAL DU {quand:%d/%m/%Y %H:%M} UTC :\n" + "\n".join(lignes), etat


def articles_texte(articles: list[dict], probe_of: dict[int, int] | None = None,
                   deja_vus: dict[int, int] | None = None) -> str:
    """probe_of : index dans `articles` → histoire à laquelle l'article est déjà rattaché.
    deja_vus : index → nombre de parutions antérieures d'un texte écarté jusqu'ici, devenu très repris."""
    probe_of, deja_vus = probe_of or {}, deja_vus or {}
    lines = []
    for i, a in enumerate(articles):
        extra = f" (+{len(a['mirrors'])} reprises)" if a["mirrors"] else ""
        if i in deja_vus:
            extra += f" (même texte déjà paru {deja_vus[i]} fois, écarté jusqu'ici)"
        if i in probe_of:
            extra += f" (déjà rattaché à #{probe_of[i]} : indique seulement s'il apporte un fait nouveau)"
        lines.append(f"[{i}] {a['domain']}{extra} | {a['title_guess']} | {a['snippet']}")
    return "NOUVEAUX ARTICLES :\n" + "\n".join(lines)


def prompt_blocks(manifeste: str, journal: list[str], articles: str, cache: bool) -> list[dict]:
    """Manifeste puis journal (identiques au passage précédent, plus l'entrée du jour), puis les articles.
    Deux points de cache : fin du manifeste (toujours relu) et fin du journal (relu au passage suivant)."""
    blocks = [{"type": "text", "text": manifeste}] + [{"type": "text", "text": j} for j in journal]
    if cache:
        blocks[0]["cache_control"] = CACHE
        blocks[-1]["cache_control"] = CACHE
    return blocks + [{"type": "text", "text": articles}]


def ask_claude(content: list[dict]) -> tuple[list[dict], dict]:
    client = anthropic.Anthropic()
    params = dict(
        model=MODEL,
        max_tokens=16000,
        system=[{"type": "text", "text": SYSTEM}],
        messages=[{"role": "user", "content": content}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    try:
        # Repli automatique sur un autre modèle si le modèle principal refuse la requête
        resp = client.beta.messages.create(
            **params, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
        )
    except anthropic.BadRequestError as e:
        log(f"Repli serveur non accepté pour {MODEL} ({e.message}) : appel standard.")
        resp = client.messages.create(**params)

    u = resp.usage
    # input_tokens : tokens au plein tarif ; le reste du prompt est lu dans le cache ou y est écrit
    usage = {"model": resp.model, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "cache_read_tokens": getattr(u, "cache_read_input_tokens", None) or 0,
             "cache_write_tokens": getattr(u, "cache_creation_input_tokens", None) or 0}
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude a refusé la requête")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("Réponse tronquée (max_tokens atteint)")
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)["groups"], usage


SYSTEM_TRI = """Tu fais le premier tri des articles pour un site qui suit les histoires dont la presse francophone parle le plus en ce moment. Un second modèle, plus coûteux, regroupera ensuite en histoires les articles que tu n'écartes pas : écarter un article d'actualité est bien plus grave que d'en laisser passer un sans intérêt.

On te donne les titres des HISTOIRES DÉJÀ SUIVIES, puis les NOUVEAUX ARTICLES : identifiant, média, titre déduit de l'adresse, début du texte. Le texte est reconstitué automatiquement : il peut commencer au milieu d'une phrase ou contenir des répétitions.

Écarte seulement les articles qui ne sont manifestement pas de l'actualité d'intérêt général :
- programmes TV, horoscopes, jeux, promotions, pages d'achat ou de produit, petites annonces, recettes, conseils pratiques intemporels, guides, pages de service ou de rubrique ;
- archives anciennes, directs et résultats sportifs de niveau local ou amateur ;
- vie locale sans portée au-delà de la commune : fête, marché de Noël, exposition, spectacle, association, portrait, travaux, conseil municipal ordinaire.

Ne l'écarte pas s'il se rapporte à une histoire déjà suivie, s'il rapporte un fait marquant (même local : accident grave, crime, catastrophe, décision de justice, grève), ou s'il relève de la politique, de l'international, de l'économie, des sciences, de la santé, de l'environnement ou du sport de haut niveau. Dans le doute, ne l'écarte pas.

Réponds avec la liste des identifiants des articles à écarter (liste vide si aucun)."""

SCHEMA_TRI = {
    "type": "object",
    "properties": {"ecarter": {"type": "array", "items": {"type": "integer"}}},
    "required": ["ecarter"],
    "additionalProperties": False,
}


def trier(articles: list[dict], threads: list[dict]) -> tuple[set[int], dict]:
    """Premier tri par Haiku : indices (dans `articles`) à écarter, et consommation.
    En cas d'échec, rien n'est écarté (tout part au modèle principal)."""
    vide = {"tri_input_tokens": 0, "tri_output_tokens": 0}
    if TRI_MODEL == "aucun" or not articles:
        return set(), vide
    suivies = "\n".join(f"- {t['title']}" for t in sorted(threads, key=lambda t: t["id"])) or "(aucune)"
    prompt = f"HISTOIRES DÉJÀ SUIVIES :\n{suivies}\n\n{articles_texte(articles)}"
    try:
        resp = anthropic.Anthropic().messages.create(
            model=TRI_MODEL,
            max_tokens=8000,
            system=SYSTEM_TRI,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA_TRI}},
        )
        usage = {"tri_input_tokens": resp.usage.input_tokens, "tri_output_tokens": resp.usage.output_tokens}
        if resp.stop_reason in ("refusal", "max_tokens"):
            log(f"Tri {TRI_MODEL} sans résultat ({resp.stop_reason}) : rien d'écarté.")
            return set(), usage
        text = next(b.text for b in resp.content if b.type == "text")
        ecarter = {i for i in json.loads(text)["ecarter"] if isinstance(i, int) and 0 <= i < len(articles)}
        return ecarter, usage
    except Exception as e:   # le tri n'est qu'une économie : en cas d'erreur, Sonnet voit tout
        log(f"Tri {TRI_MODEL} indisponible ({str(e)[:300]}) : rien d'écarté.")
        return set(), vide


def clean_tags(tags: list[str]) -> list[str]:
    """Minuscules, espaces normalisés, sans doublon, sans catégorie ni sujet trop long."""
    out = []
    for t in tags:
        t = re.sub(r"\s+", " ", str(t)).strip(" .,;:«»\"'").lower()
        if 2 <= len(t) <= 40 and t not in out and t not in CATEGORIES:
            out.append(t)
    return out[:MAX_TAGS]


def build_groups(raw: list[dict], articles: list[dict], known_ids: set[int],
                 ignored: set[int] | None = None) -> list[dict]:
    """Valide la réponse : identifiants connus (manifeste, journal, histoires actives), chaque article
    dans un seul groupe. `ignored` reçoit les articles d'un groupe inexploitable."""
    used, groups = set(), []
    for g in raw:
        ids = [i for i in dict.fromkeys(g["article_ids"]) if 0 <= i < len(articles) and i not in used]
        if not ids:
            continue
        used.update(ids)
        thread_id = g["existing_story_id"] if g["existing_story_id"] in known_ids else 0
        members = []
        for i in ids:
            members.append({"url": articles[i]["url"], "mirror": False, "_a": articles[i]})
            members += [{"url": m["url"], "mirror": True, "_a": m} for m in articles[i]["mirrors"]]
        title, summary, update = g["title"].strip()[:200], g["summary"].strip(), g["update"].strip()[:300]
        if not thread_id and not (title and summary):
            # Nouvelle histoire incomplète : on ne peut pas l'afficher, on l'ignore
            log(f"  ! groupe ignoré (nouvelle histoire sans titre ou résumé) : {g['article_ids']}")
            if ignored is not None:
                ignored.update(ids)
            continue
        groups.append({
            "thread_id": thread_id,
            "title": title,
            "summary": summary if not thread_id else "",   # le résumé d'une histoire suivie n'est jamais réécrit
            "update": update if thread_id else "",
            "category": g["category"],
            "tags": clean_tags(g.get("tags") or []),
            "members": members,
        })
    return groups


def members_of(art: dict) -> list[dict]:
    return [{"url": art["url"], "mirror": False, "_a": art}] + \
           [{"url": m["url"], "mirror": True, "_a": m} for m in art["mirrors"]]


def merge_auto(groups: list[dict], auto: dict[int, list[int]], articles: list[dict], threads: list[dict],
               reprises: dict[int, list[int]] | None = None) -> list[dict]:
    """Ajoute les rattachements automatiques (embeddings) et les reprises (empreinte connue) ; ils priment
    si Claude a placé une sonde ailleurs. Une reprise d'un texte déjà publié est une reprise syndiquée :
    affichée, mais elle ne compte pas dans le score (mirror)."""
    reprises = reprises or {}
    def membres(tid: int, k: int) -> list[dict]:
        ms = members_of(articles[k])
        return [dict(m, mirror=True) for m in ms] if k in reprises.get(tid, []) else ms

    sources = [(tid, ks) for tid, ks in auto.items()] + [(tid, ks) for tid, ks in reprises.items()]
    owner = {m["url"]: tid for tid, ks in sources for k in ks for m in members_of(articles[k])}
    for g in groups:   # retire des autres groupes les articles déjà rattachés automatiquement
        g["members"] = [m for m in g["members"] if owner.get(m["url"], g["thread_id"]) == g["thread_id"]]
    groups = [g for g in groups if g["members"]]
    by_thread = {g["thread_id"]: g for g in groups if g["thread_id"]}
    category = {t["id"]: t["category"] for t in threads}
    for tid, ks in sources:
        g = by_thread.get(tid)
        if g is None:
            # titre, tags et catégorie vides : la base conserve ceux de l'histoire
            g = {"thread_id": tid, "title": "", "summary": "", "update": "", "category": category.get(tid, ""),
                 "tags": [], "members": [], "auto": True}
            groups.append(g)
            by_thread[tid] = g
        present = {m["url"] for m in g["members"]}
        for k in ks:
            for m in membres(tid, k):
                if m["url"] not in present:
                    g["members"].append(m)
                    present.add(m["url"])
    return groups


# --------------------------------------------------------------------------- Supabase

def supabase_headers() -> dict:
    key = os.environ["SUPABASE_SECRET_KEY"]
    h = {"apikey": key, "Content-Type": "application/json"}
    if key.startswith("eyJ"):  # ancienne clé service_role (JWT)
        h["Authorization"] = f"Bearer {key}"
    return h


def rpc(http: httpx.Client, name: str, body: dict):
    r = http.post(f"{os.environ['SUPABASE_URL']}/rest/v1/rpc/{name}", json=body, headers=supabase_headers())
    if r.status_code >= 400:
        raise RuntimeError(f"Supabase {name} {r.status_code}: {r.text[:500]}")
    return r.json()


def etat_passages(http: httpx.Client) -> tuple[dt.datetime | None, int, dt.datetime | None]:
    """(fin de fenêtre du dernier passage réussi, nombre d'échecs qui l'ont suivi, fin du dernier passage)."""
    r = http.get(
        f"{os.environ['SUPABASE_URL']}/rest/v1/runs",
        params={"select": "window_end,finished_at,status", "order": "id.desc", "limit": "20"},
        headers=supabase_headers(),
    )
    r.raise_for_status()
    rows = r.json()
    echecs, previous = 0, None
    for row in rows:
        if row["status"] in ("ok", "no_data"):
            previous = parse_ts(row["window_end"]) if row["window_end"] else None
            break
        if row["status"] == "error":
            echecs += 1
    fin = parse_ts(rows[0]["finished_at"]) if rows and rows[0].get("finished_at") else None
    return previous, echecs, fin


def known_urls(http: httpx.Client, urls: list[str]) -> set[str]:
    known = set()
    for i in range(0, len(urls), 500):
        for row in rpc(http, "known_urls", {"urls": urls[i:i + 500]}):
            known.add(row if isinstance(row, str) else next(iter(row.values())))
    return known


def empreintes_connues(http: httpx.Client, fps: list[str]) -> dict[str, dict]:
    """Empreintes déjà traitées (3 derniers jours, non ambiguës) : {empreinte: {slug, thread_id}}."""
    fps = sorted(set(fps))
    out = {}
    try:
        for i in range(0, len(fps), 500):
            for row in rpc(http, "news_empreintes_connues", {"liste": fps[i:i + 500]}):
                out[row["empreinte"]] = row
    except RuntimeError as e:   # base pas encore migrée : on continue sans empreintes
        log(f"Empreintes indisponibles : {e}")
    return out


def sources_ignorees(http: httpx.Client) -> set[str]:
    """Domaines jamais gardés (au moins SOURCES_MIN articles décidés)."""
    try:
        rows = rpc(http, "news_sources_ignorees", {"min_analyses": SOURCES_MIN})
    except RuntimeError as e:   # base pas encore migrée : pas de filtre
        log(f"Filtre par source indisponible : {e}")
        return set()
    return {r if isinstance(r, str) else next(iter(r.values())) for r in rows}


def parse_ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def preparer_manifeste(http: httpx.Client, threads: list[dict], now: dt.datetime, regulier: bool = True) -> dict:
    """Manifeste à envoyer : le courant, prolongé d'une entrée de journal, ou un nouveau.
    Retourne {id (None si nouveau), texte, journal (textes déjà enregistrés), ajout, etat, cache, persister}."""
    try:
        rows = rpc(http, "news_manifeste_courant", {})
        persister = True
    except RuntimeError as e:   # base pas encore migrée : prompt complet, sans cache
        log(f"Manifeste indisponible ({e}) : prompt sans mise en cache.")
        rows, persister = [], False
    m = rows[0] if rows else None

    raison = None
    if m is None:
        raison = "premier manifeste"
    elif m.get("modele") != MODEL:
        raison = f"modèle changé ({m.get('modele')} → {MODEL})"
    elif now - parse_ts(m["cree_le"]) > dt.timedelta(hours=MANIFESTE_HEURES):
        raison = f"manifeste de plus de {MANIFESTE_HEURES:g} h"
    elif now - parse_ts(m["utilise_le"]) > dt.timedelta(minutes=CACHE_MINUTES):
        raison = "cache expiré"
    elif len(m["journal"] or []) >= JOURNAL_MAX:
        # pas de limite de taille : relire le journal en cache coûte bien moins que réécrire un manifeste
        raison = "journal plein"

    if raison is None:
        ajout, etat = journal_depuis(m["etat"] or {}, threads, now)
        return {"id": m["id"], "texte": m["texte"], "journal": [j["texte"] for j in m["journal"] or []],
                "ajout": ajout, "etat": etat, "cache": True, "persister": persister,
                "info": f"manifeste n°{m['id']} + {len(m['journal'] or [])} entrée(s) de journal"
                        + (" + 1 nouvelle" if ajout else "")}

    try:
        known_tags = rpc(http, "week_topics", {"days": 7, "lim": KNOWN_TAGS, "min_threads": 1})
    except RuntimeError as e:   # base pas encore migrée : on continue sans sujets connus
        log(f"Sujets de la semaine indisponibles : {e}")
        known_tags = []
    texte, etat = construire_manifeste(threads, known_tags, now)
    # Écrire dans le cache coûte 2 fois le prix normal : rentable seulement si un autre appel suit dans l'heure.
    # Passages réguliers (le dernier date de moins de 40 min) : on écrit dès ce passage ; après une interruption
    # du cron, on envoie sans cache, et le passage suivant l'écrira s'il vient vite.
    return {"id": None, "texte": texte, "journal": [], "ajout": "", "etat": etat, "cache": persister and regulier,
            "persister": persister,
            "info": f"nouveau manifeste ({raison}), {len(threads)} histoires" + ("" if regulier else ", sans cache")}


# --------------------------------------------------------------------------- Main

def main() -> int:
    started = dt.datetime.now(dt.timezone.utc)
    required = ["SUPABASE_URL", "SUPABASE_SECRET_KEY"] + ([] if DRY_RUN else ["ANTHROPIC_API_KEY"])
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        log(f"Configuration incomplète, exécution ignorée. Manquant : {', '.join(missing)}")
        return 0
    http = httpx.Client(timeout=60)

    files = list_recent_files(http, started)
    if not files:
        log("Aucun fichier GDELT trouvé.")
        return 0
    dernier = files[-1][2]
    previous, echecs, derniere_fin = (None, 0, None) if DRY_RUN else etat_passages(http)
    regulier = derniere_fin is not None and started - derniere_fin <= dt.timedelta(minutes=40)
    if os.environ.get("REPRENDRE_DEPUIS"):   # lancement manuel : relire des fichiers sautés (dans la limite de RATTRAPAGE)
        previous = parse_ts(os.environ["REPRENDRE_DEPUIS"])
        log(f"Reprise demandée depuis {previous:%d/%m %H:%M} UTC (les adresses déjà vues restent ignorées).")
    if previous and dernier <= previous:
        log(f"Rien de nouveau depuis {previous:%H:%M} UTC.")
        return 0

    # Après des échecs répétés sur le même lot (réponse trop longue, refus…), lot réduit à une publication ;
    # au-delà, lot sauté pour ne pas repayer indéfiniment les mêmes appels
    if echecs >= ECHECS_MAX and previous:
        window_start, selected, _ = choisir_fichiers(files, previous, WINDOW)
        log(f"  ! {echecs} échecs de suite : fenêtre {window_start:%H:%M} → {selected[-1][2]:%H:%M} UTC sautée.")
        rpc(http, "ingest_run_v2", {"payload": {
            "started_at": started.isoformat(), "window_start": window_start.isoformat(),
            "window_end": selected[-1][2].isoformat(), "source_files": [f[0] for f in selected], "n_articles": 0,
            "seen_urls": [], "status": "no_data", "error": f"lot sauté après {echecs} échecs", "groups": []}})
        return 0
    window_start, selected, reste = choisir_fichiers(files, previous, WINDOW if echecs >= 2 else LOT)
    window_end = selected[-1][2]
    log(f"Fenêtre {window_start:%Y-%m-%d %H:%M} → {window_end:%H:%M} UTC, {len(selected)} fichier(s)"
        + (f", {reste} autre(s) en attente pour les passages suivants (rattrapage)" if reste else ""))
    with tempfile.TemporaryDirectory() as tmp:
        rows = load_rows([download(http, f[0], Path(tmp)) for f in selected])
    known = known_urls(http, [r["url"] for r in rows])
    fresh = [r for r in rows if r["url"] not in known]
    articles = group_mirrors(fresh)
    n_distincts = len(articles)
    # Sources jamais gardées : leurs articles sont marqués vus sans être analysés
    articles, filtres = filtrer_sources(articles, sources_ignorees(http))
    threads = rpc(http, "active_threads_v2", {"hours": ACTIVE_HOURS, "lim": MAX_THREADS})
    filtres_txt = f" ({', '.join(sorted({a['domain'] for a in filtres})[:8])})" if filtres else ""
    log(f"{len(rows)} articles en français, {len(known)} déjà vus, {n_distincts} nouveaux articles distincts "
        f"dont {len(filtres)} de sources jamais gardées{filtres_txt}, {len(threads)} histoires actives")

    base = {
        "started_at": started.isoformat(),
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "source_files": [f[0] for f in selected],
        "n_articles": n_distincts,
        "seen_urls": [r["url"] for r in fresh],
    }

    if not articles:
        if not DRY_RUN:
            rpc(http, "ingest_run_v2", {"payload": {**base, "status": "no_data", "groups": []}})
        log("Aucun nouvel article.")
        return 0

    # Empreintes : textes déjà traités lors d'un passage précédent ; embeddings : articles évidents ;
    # Claude pour le reste
    connues = empreintes_connues(http, [m["_fp"] for a in articles for m in [a] + a["mirrors"]])
    routing = route_articles(articles, threads, connues)

    # Premier tri (Haiku) : seulement les articles encore indécis — ni les sondes (déjà rattachées),
    # ni les textes écartés devenus très repris (Sonnet doit les revoir)
    candidats = [k for k in routing["to_claude"] if k not in routing["probes"] and k not in routing["deja_vus"]]
    tri_ecartes, tri_usage = (set(), {"tri_input_tokens": 0, "tri_output_tokens": 0}) if DRY_RUN else \
        trier([articles[k] for k in candidats], threads)
    tri_ecartes = {candidats[i] for i in tri_ecartes}
    if candidats and TRI_MODEL != "aucun" and not DRY_RUN:
        exemples = " | ".join(f"{articles[k]['domain']} : {articles[k]['title_guess'][:60]}" for k in sorted(tri_ecartes)[:12])
        log(f"Tri {TRI_MODEL} : {len(tri_ecartes)}/{len(candidats)} écarté(s), "
            f"{tri_usage['tri_input_tokens']} tokens en entrée, {tri_usage['tri_output_tokens']} en sortie"
            + (f" — {exemples}" if exemples else ""))
    routing["to_claude"] = [k for k in routing["to_claude"] if k not in tri_ecartes]
    if len(routing["to_claude"]) > MAX_ARTICLES:   # ne devrait pas arriver avec des lots de 30 min
        prioritaires = [k for k in routing["to_claude"] if k in routing["probes"] or k in routing["deja_vus"]]
        autres = [k for k in routing["to_claude"] if k not in prioritaires]
        garde = sorted(prioritaires + autres[:max(0, MAX_ARTICLES - len(prioritaires))])
        log(f"  ! {len(routing['to_claude']) - len(garde)} article(s) au-delà de {MAX_ARTICLES} non analysé(s)")
        routing["to_claude"] = garde

    prompt_articles = [articles[k] for k in routing["to_claude"]]
    probe_of = {i: routing["probes"][k] for i, k in enumerate(routing["to_claude"]) if k in routing["probes"]}
    deja_vus = {i: routing["deja_vus"][k] for i, k in enumerate(routing["to_claude"]) if k in routing["deja_vus"]}
    n_auto = sum(len(ks) for ks in routing["auto"].values())
    n_rep = sum(len(ks) for ks in routing["reprises"].values())
    log(f"Empreintes : {n_rep} texte(s) déjà traité(s) rattaché(s) à {len(routing['reprises'])} histoire(s), "
        f"{len(routing['ecartes'])} déjà écarté(s) ignoré(s), {len(deja_vus)} écarté(s) mais très repris renvoyé(s) ; "
        f"embeddings : {n_auto} article(s) rattaché(s) automatiquement "
        f"à {len(routing['auto'])} histoire(s) ; {len(prompt_articles)} envoyé(s) à Claude (dont {len(probe_of)} sonde(s))")

    manif, content = None, []
    if prompt_articles:
        manif = preparer_manifeste(http, threads, started, regulier)
        journal = manif["journal"] + ([manif["ajout"]] if manif["ajout"] else [])
        texte_articles = articles_texte(prompt_articles, probe_of, deja_vus)
        content = prompt_blocks(manif["texte"], journal, texte_articles, manif["cache"])
        log(f"Prompt : {manif['info']} — manifeste {len(manif['texte']):,} car., "
            f"journal {sum(map(len, journal)):,} car. (dont {len(manif['ajout']):,} nouveaux), "
            f"articles {len(texte_articles):,} car.")

    if DRY_RUN:
        if content:
            apercu = "\n\n".join(b["text"] for b in content)
            log(f"DRY_RUN : prompt de {len(apercu):,} caractères. Aperçu :\n{apercu[:2500]}\n…\n{apercu[-1500:]}")
        return 0

    usage = {"model": MODEL, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
    raw = []
    if prompt_articles:
        try:
            raw, usage = ask_claude(content)
        except Exception as e:  # trace de l'échec en base (sans marquer les articles comme vus), puis échec du job
            rpc(http, "ingest_run_v2", {"payload": {**base, "seen_urls": [], "status": "error",
                                                    "error": str(e)[:1000], "model": MODEL, "groups": []}})
            raise
    else:
        log("Tous les articles ont été rattachés sans Claude : aucun appel.")

    known_ids = {t["id"] for t in threads} | ({int(k) for k in manif["etat"]} if manif else set())
    ignored: set[int] = set()
    groups = build_groups(raw, prompt_articles, known_ids, ignored)
    groups = merge_auto(groups, routing["auto"], articles, threads, routing["reprises"])
    payload = {
        **base, **usage, "status": "ok",
        "articles": [public_fields(m["_a"]) for g in groups for m in g["members"]],
        "groups": [{**{k: v for k, v in g.items() if k != "auto"},
                    "members": [{"url": m["url"], "mirror": m["mirror"]} for m in g["members"]]}
                   for g in groups],
    }
    run_id = rpc(http, "ingest_run_v2", {"payload": payload})

    # Après l'enregistrement : empreintes des textes traités (l'histoire est retrouvée en base par l'adresse),
    # consommation du cache, et manifeste tel qu'envoyé (pour renvoyer les mêmes octets au passage suivant)
    # a = analysé à ce passage (Claude ou embeddings) ; les reprises et les textes déjà écartés sont aussi notés,
    # pour compter leurs parutions (un texte écarté très repris est réanalysé)
    # Les textes écartés par le tri le sont comme par Claude : plus réanalysés, sauf s'ils deviennent très repris.
    # d = domaine, pour les statistiques par source (articles décidés / gardés)
    analyses = [a for i, a in enumerate(prompt_articles) if i not in ignored]
    analyses += [articles[k] for ks in routing["auto"].values() for k in ks]
    analyses += [articles[k] for k in tri_ecartes]
    revus = [articles[k] for k in routing["ecartes"]] + [articles[k] for ks in routing["reprises"].values() for k in ks]
    apres = {
        "run_id": run_id,
        "cache_read_tokens": usage.get("cache_read_tokens", 0),
        "cache_write_tokens": usage.get("cache_write_tokens", 0),
        **tri_usage,
        # relevé du passage : ce que chaque étape a retenu ou écarté, et la taille de ce qui est parti chez Claude
        "etapes": {
            "fichiers": len(selected), "lignes": len(rows), "deja_vues": len(known), "distincts": n_distincts,
            "sources_ignorees": len(filtres), "reprises": n_rep, "ecartes_connus": len(routing["ecartes"]),
            "tres_repris": len(deja_vus), "auto": n_auto, "tri_candidats": len(candidats),
            "tri_ecartes": len(tri_ecartes), "envoyes": len(prompt_articles),
            "car_manifeste": len(manif["texte"]) if manif else 0,
            "car_journal": sum(len(j) for j in manif["journal"]) if manif else 0,
            "car_ajout": len(manif["ajout"]) if manif else 0,
            "car_articles": len(texte_articles) if manif else 0,
            "nouveau_manifeste": bool(manif and manif["id"] is None), "cache": bool(manif and manif["cache"]),
            "gardes": sum(1 for g in groups for m in g["members"] if not m["mirror"]),
        },
        "empreintes": [{"u": m["url"], "e": m["_fp"], "s": m["_slug"], "d": m["domain"], "a": flag}
                       for groupe, flag in ((analyses, True), (revus, False))
                       for a in groupe for m in [a] + a["mirrors"]],
    }
    if manif and manif["persister"]:
        apres["manifeste"] = {
            "id": manif["id"], "modele": MODEL, "texte": manif["texte"] if manif["id"] is None else None,
            "etat": manif["etat"],
            "ajout": {"le": started.isoformat(timespec="seconds"), "texte": manif["ajout"]} if manif["ajout"] else None,
        }
    for essai in (1, 2):
        try:
            rpc(http, "news_apres_run", {"payload": apres})
            break
        except (RuntimeError, httpx.HTTPError) as e:   # relevé déjà enregistré : on perd au pire empreintes et cache
            log(f"Empreintes et manifeste non enregistrés (essai {essai}) : {str(e)[:300]}")

    titles = {t["id"]: t["title"] for t in threads}
    n_new = sum(1 for g in groups if not g["thread_id"])
    log(f"Run {run_id} : {len(groups)} groupes ({n_new} nouvelles histoires, {len(groups) - n_new} complétées), "
        f"{usage['input_tokens']} tokens en entrée au plein tarif, {usage['cache_read_tokens']} lus dans le cache, "
        f"{usage['cache_write_tokens']} écrits dans le cache, {usage['output_tokens']} en sortie ({usage['model']})")
    for g in groups:
        n = sum(1 for m in g["members"] if not m["mirror"])
        n_m = len(g["members"]) - n
        reps = f" (+{n_m} reprise(s))" if n_m else ""
        if g["thread_id"]:
            titre = titles.get(g["thread_id"], "(histoire du manifeste)")
            changed = f" (nouveau titre : {g['title']})" if g["title"] and g["title"] != titre else ""
            evo = f" — évolution : {g['update']}" if g["update"] else ""
            how = " [auto]" if g.get("auto") else ""
            log(f"  + #{g['thread_id']}{how} ← {n} article(s){reps} : {titre}{changed}{evo}")
        else:
            tags = f" [{', '.join(g['tags'])}]" if g["tags"] else ""
            log(f"  * nouvelle ← {n} article(s){reps} : {g['title']}{tags}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
