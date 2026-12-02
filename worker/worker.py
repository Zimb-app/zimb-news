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
  LLM_PROVIDER   anthropic (défaut) | openrouter (modèles gratuits, voir « Fournisseur LLM » plus bas)
  ANTHROPIC_API_KEY                   (obligatoire en mode anthropic, sauf DRY_RUN=1)
  OPENROUTER_API_KEY                  (obligatoire en mode openrouter, sauf DRY_RUN=1)
  PREFERES_PRINCIPAL, PREFERES_TRI    (mode openrouter : modèles gratuits acceptés, par ordre de préférence, CSV)
  HF_TOKEN                            (facultatif, évite les limites de débit Hugging Face)
  CLAUDE_MODEL   (défaut claude-opus-5-5)   CLAUDE_EFFORT (défaut medium)
  WINDOW_MINUTES (défaut 15)                ACTIVE_HOURS (défaut 6 : histoires proposées au rattachement)
  MANIFESTE_HEURES (défaut 6 : durée de vie d'un manifeste avant reconstruction)
  DRY_RUN=1 : lit GDELT et les histoires actives, affiche le prompt, n'appelle pas le modèle et n'écrit rien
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
import time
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


def liste_csv(nom: str, defaut: list[str]) -> list[str]:
    """Liste lue dans une variable d'environnement (valeurs séparées par des virgules), sinon la liste par défaut."""
    valeurs = [v.strip() for v in (os.environ.get(nom) or "").split(",") if v.strip()]
    return valeurs or list(defaut)


# Fournisseur LLM (tri et appel principal) :
# - anthropic (défaut) : Claude par l'API Anthropic, avec cache de prompt et repli serveur ;
# - openrouter : modèles gratuits (:free) d'OpenRouter, API compatible OpenAI, sans cache de prompt.
#   On ne prend que des modèles des listes de préférence ci-dessous encore gratuits et compatibles (sortie
#   structurée, contexte d'au moins 128 000 tokens, pas d'expiration dans les 7 jours) ; aucun → échec du job.
#   Les listes par défaut viennent du catalogue d'OpenRouter au 01/12/2026 : les comparer avec
#   tools/compare_models.py et les régler par les variables PREFERES_PRINCIPAL / PREFERES_TRI.
FOURNISSEURS = ("anthropic", "openrouter")
LLM_PROVIDER = (os.environ.get("LLM_PROVIDER") or "anthropic").strip().lower()
OPENROUTER_API = "https://openrouter.ai/api/v1"
PREFERES_PRINCIPAL = liste_csv("PREFERES_PRINCIPAL", [
    "baidu/ernie-5.5-flash-preview:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "particle-ai/particle-1:free",
])
PREFERES_TRI = liste_csv("PREFERES_TRI", [
    "nvidia/nemotron-3.5-super-vl:free",
    "baidu/ernie-5.5-flash-preview:free",
    "particle-ai/particle-1:free",
])
MODELES_PAR_APPEL = 3        # paramètre `models` : OpenRouter passe de lui-même au suivant en cas d'erreur
CONTEXTE_MIN = 128_000
EXPIRATION_MARGE = dt.timedelta(days=7)
CATALOGUE_TTL = 3600         # catalogue des modèles gardé 1 h en mémoire
# Durée TOTALE maximale d'un appel, en secondes (OPENROUTER_TIMEOUT : même valeur pour tous les appels). Appel
# principal : 480 s, car nemotron a déjà mis 461 s en production ; deux essais tiennent dans les 20 min du job.
_DELAI = os.environ.get("OPENROUTER_TIMEOUT")
OPENROUTER_TIMEOUT = {"principal": float(_DELAI or 480), "tri": float(_DELAI or 240),
                      "verification": float(_DELAI or 240)}
# Les modèles gratuits raisonnent souvent avant de répondre, et ce raisonnement compte dans max_tokens : au premier
# essai (01/12/2026), certains ont épuisé 8 000 tokens sur le tri, dont la réponse n'est qu'une liste de numéros.
# D'où une large marge (plafonnée au maximum de sortie des modèles appelés) et, pour le tri, un raisonnement court.
# Effort de raisonnement (low, medium, high…) : envoyé seulement si tous les modèles appelés l'acceptent ; vide = rien.
OPENROUTER_EFFORT = {"principal": os.environ.get("OPENROUTER_EFFORT") or "",
                     "tri": os.environ.get("OPENROUTER_EFFORT_TRI") or "low",
                     "verification": os.environ.get("OPENROUTER_EFFORT_VERIF") or "medium"}
MAX_TOKENS_OPENROUTER = {"principal": 64000, "tri": 32000, "verification": 32000}
# Vérification des textes avant publication (nouvelles histoires, nouveaux titres, évolutions), relus par un autre
# modèle que celui qui les a rédigés : auto (défaut) = en mode openrouter seulement ; 1 = toujours ; 0 = jamais
VERIFICATION = (os.environ.get("VERIFICATION") or "auto").strip().lower()
# Température des appels OpenRouter : 0 par défaut (rédaction la plus collée aux sources) ; « aucune » = valeur du modèle
OPENROUTER_TEMPERATURE = (os.environ.get("OPENROUTER_TEMPERATURE") or "0").strip()
if OPENROUTER_TEMPERATURE.lower() in ("aucune", "none"):
    OPENROUTER_TEMPERATURE = ""
EXTRAIT_CHARS = int(os.environ.get("EXTRAIT_CHARS") or 0)   # 0 = automatique, voir taille_extrait()
MODELES_OPENROUTER: dict[str, list[str]] = {"principal": [], "tri": []}   # rempli par preparer_openrouter()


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


def taille_extrait() -> int:
    """Longueur des extraits envoyés à l'appel principal et à la relecture : EXTRAIT_CHARS, sinon 700 caractères en
    mode openrouter (plus de matière, moins de trous comblés par le modèle) et SNIPPET_CHARS en mode anthropic.
    Seuls SNIPPET_CHARS caractères sont stockés en base, quel que soit ce réglage."""
    return EXTRAIT_CHARS or (700 if LLM_PROVIDER == "openrouter" else SNIPPET_CHARS)


def extrait(clean: str, n: int = SNIPPET_CHARS) -> str:
    """Extrait pris dans les n premiers caractères du texte (SNIPPET_CHARS : extrait stocké) : sans mentions de
    service, et sans le bout de phrase initial (le texte reconstitué commence souvent au milieu d'une phrase :
    on repart du début de la phrase suivante s'il est dans les 120 premiers caractères)."""
    s = re.sub(r"\s+", " ", SERVICE.sub(" ", clean[:n])).strip()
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
            "_extrait": extrait(clean, taille_extrait()),   # envoyé aux modèles, jamais stocké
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
    S = A = None
    if articles:
        A = embed([f"{a['title_guess']}. {a['snippet']}" for a in articles])
    if articles and threads:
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
        "A": A, "S": S,   # vecteurs des articles et similarités article ↔ histoire (rangement des articles)
    }


# Rangement des articles avant l'appel principal (mode openrouter par défaut) : les articles proches entre eux sont
# présentés ensemble, chaque paquet avec ses histoires suivies les plus proches, et le manifeste ne garde que ces
# histoires. Le modèle confirme ou corrige des regroupements au lieu de tout comparer avec tout : moins de raisonnement,
# un prompt plus court. Le rangement n'est qu'une suggestion, que le prompt l'autorise à défaire.
RANGEMENT = (os.environ.get("RANGEMENT") or "auto").strip().lower()   # auto = comme VERIFICATION ; 1 ; 0
# Économies d'entrée (mode openrouter, désactivées par défaut) :
# MANIFESTE_OPENROUTER : « reduit » (défaut) = manifeste limité aux histoires candidates, neuf à chaque passage, jamais
#   en cache ; « fige » = manifeste complet figé + journal, comme en mode anthropic, qui reste identique d'un appel à
#   l'autre et peut donc être lu dans le cache du fournisseur (10 % du prix ou moins chez la plupart).
MANIFESTE_OPENROUTER = (os.environ.get("MANIFESTE_OPENROUTER") or "reduit").strip().lower()
# ISOLES_CHARS : longueur de l'extrait des articles isolés (seuls dans leur paquet, sans reprise ni histoire proche :
#   la plupart sont écartés par l'appel principal) ; 0 (défaut) = extrait normal. ISOLE_SIM : ressemblance maximale avec
#   une histoire suivie pour qu'un article soit jugé isolé.
# FOURNISSEURS_OPENROUTER : fournisseurs préférés par modèle, « modèle=fournisseur|fournisseur ; … », par exemple
#   « openai/gpt-6-luna=openai/flex|openai ». Un même fournisseur à chaque appel garde son cache (chacun a le sien :
#   OpenRouter répartit sinon entre OpenAI, Azure, Vertex, Bedrock) ; « flex » d'OpenAI coûte moitié prix, plus lent.
#   Préférence seulement : si aucun ne répond, OpenRouter passe aux autres.
FOURNISSEURS_OPENROUTER = {m.strip(): [f.strip() for f in fs.split("|") if f.strip()]
                           for m, _, fs in (x.partition("=") for x in
                                            (os.environ.get("FOURNISSEURS_OPENROUTER") or "").split(";"))
                           if m.strip() and fs.strip()}
ISOLES_CHARS = int(os.environ.get("ISOLES_CHARS") or 0)
ISOLE_SIM = float(os.environ.get("ISOLE_SIM") or 0.55)
PAQUET_SIM = float(os.environ.get("PAQUET_SIM") or 0.62)              # ressemblance article ↔ paquet pour les ranger ensemble
CANDIDATES_PAQUET = int(os.environ.get("CANDIDATES_PAQUET") or 6)     # histoires proposées par paquet


def rangement_actif() -> bool:
    if RANGEMENT in ("1", "oui", "true"):
        return True
    if RANGEMENT in ("0", "non", "false"):
        return False
    return verification_active()


def ranger(ks: list[int], A: np.ndarray, S: np.ndarray | None, threads: list[dict],
           probes: dict[int, int] | None = None) -> tuple[list[int], list[dict]]:
    """Range les articles `ks` (indices dans `articles`) en paquets de proximité : chaque article rejoint le paquet
    dont le centre lui ressemble le plus s'il dépasse PAQUET_SIM, sinon en ouvre un. Paquets du plus grand au plus
    petit ; histoires candidates d'un paquet : les CANDIDATES_PAQUET plus proches de ses articles, plus celles
    auxquelles ses sondes sont déjà rattachées. Retourne (nouvel ordre de ks, paquets {ks, candidates})."""
    probes = probes or {}
    paquets: list[dict] = []
    for k in ks:
        v = A[k]
        meilleur = max(paquets, key=lambda p: float(p["centre"] @ v), default=None)
        if meilleur is not None and float(meilleur["centre"] @ v) >= PAQUET_SIM:
            meilleur["ks"].append(k)
            meilleur["somme"] = meilleur["somme"] + v
            meilleur["centre"] = meilleur["somme"] / max(float(np.linalg.norm(meilleur["somme"])), 1e-9)
        else:
            paquets.append({"ks": [k], "somme": v.copy(), "centre": v})
    paquets.sort(key=lambda p: -len(p["ks"]))
    out = []
    for p in paquets:
        candidates = []
        if S is not None and len(threads):
            score = S[p["ks"]].max(axis=0)
            candidates = [threads[j]["id"] for j in np.argsort(-score)[:CANDIDATES_PAQUET]]
        candidates += [probes[k] for k in p["ks"] if k in probes and probes[k] not in candidates]
        out.append({"ks": p["ks"], "candidates": candidates})
    return [k for p in out for k in p["ks"]], out


def articles_isoles(ordre: list[int], paquets_k: list[dict], articles: list[dict], S: np.ndarray | None,
                    probes: dict | None = None, deja_vus: dict | None = None) -> set[int]:
    """Positions (dans `ordre`, l'ordre envoyé au modèle) des articles isolés : seuls dans leur paquet, sans reprise,
    ni sonde ni texte déjà vu, et sans histoire suivie ressemblante (similarité < ISOLE_SIM)."""
    probes, deja_vus = probes or {}, deja_vus or {}
    seuls = {p["ks"][0] for p in paquets_k if len(p["ks"]) == 1}
    position = {k: i for i, k in enumerate(ordre)}
    return {position[k] for k in seuls
            if not articles[k]["mirrors"] and k not in probes and k not in deja_vus
            and (S is None or S.shape[1] == 0 or float(S[k].max()) < ISOLE_SIM)}


def manifeste_reduit(threads: list[dict], ids: set[int], known_tags: list[dict], quand: dt.datetime) -> dict:
    """Manifeste limité aux histoires candidates (rangement), neuf à chaque passage : pas de cache en mode openrouter,
    donc rien à gagner au journal ; il n'est pas enregistré en base."""
    retenues = [t for t in threads if t["id"] in ids]
    texte, etat = construire_manifeste(retenues, known_tags, quand)
    texte = texte.replace("HISTOIRES DÉJÀ SUIVIES :", "HISTOIRES DÉJÀ SUIVIES (seules les plus proches des nouveaux "
                          "articles sont listées) :", 1)
    return {"id": None, "texte": texte, "journal": [], "ajout": "", "etat": etat, "cache": False, "persister": False,
            "info": f"manifeste réduit : {len(retenues)}/{len(threads)} histoires proches des articles"}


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


# Garde-fous de rédaction, ajoutés au prompt et au schéma quand la relecture est active (mode openrouter par défaut ;
# en mode anthropic, SYSTEM et SCHEMA restent tels quels) : prudence sur les sujets sensibles, et preuve recopiée
# mot pour mot dans un extrait, que le worker vérifie lui-même avant toute relecture.
SYSTEM_GARDE_FOUS = """

8. Prudence sur les sujets sensibles (justice, crimes et faits divers, violences sexuelles, mineurs, terrorisme, guerres et attentats, santé, religion, élections, rumeurs ou accusations visant des personnes) :
   - présomption d'innocence : une personne soupçonnée, interpellée, mise en examen, poursuivie ou jugée n'est pas « coupable » tant qu'elle n'a pas été condamnée ; reprends exactement le stade de la procédure et le sens du verdict donnés par les extraits ;
   - attribue ce qui n'est pas établi (« selon la police », « d'après le ministère », « affirme X ») et garde le conditionnel des extraits ; un bilan chiffré se donne avec sa source ;
   - ne présente jamais une rumeur, une accusation non prouvée ou une fausse information comme un fait : dis que c'est une rumeur ou une accusation, ou n'en parle pas ;
   - ne nomme ni un mineur ni une victime de violences sexuelles ; aucun détail macabre ou complaisant ;
   - dans le doute, écris moins : mieux vaut pas d'évolution qu'une évolution inexacte ou imprudente.
9. Preuve : pour chaque groupe dont tu écris un texte (nouvelle histoire, nouveau titre ou évolution), recopie dans preuve, MOT POUR MOT, un passage de 20 à 200 caractères pris dans le début de texte d'un des nouveaux articles du groupe, qui appuie le fait principal de ton texte. Ne le reformule pas, ne le corrige pas, ne le complète pas. Si aucun passage n'appuie ton texte, n'écris pas ce texte (évolution ou titre vides ; pas de nouvelle histoire). Pour un simple rattachement sans texte, preuve est une chaîne vide."""


def garde_fous_actifs() -> bool:
    return verification_active()


def system_principal(garde_fous: bool | None = None) -> str:
    return SYSTEM + (SYSTEM_GARDE_FOUS if (garde_fous_actifs() if garde_fous is None else garde_fous) else "")


def schema_principal(garde_fous: bool | None = None) -> dict:
    if not (garde_fous_actifs() if garde_fous is None else garde_fous):
        return SCHEMA
    groupe = SCHEMA["properties"]["groups"]["items"]
    return {**SCHEMA, "properties": {"groups": {**SCHEMA["properties"]["groups"], "items": {
        **groupe, "properties": {**groupe["properties"], "preuve": {"type": "string"}},
        "required": groupe["required"] + ["preuve"]}}}}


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


def texte_extrait(a: dict) -> str:
    """Extrait envoyé à l'appel principal et à la relecture : long en mode openrouter (voir taille_extrait),
    identique à l'extrait stocké sinon."""
    return a.get("_extrait") or a["snippet"]


def articles_texte(articles: list[dict], probe_of: dict[int, int] | None = None,
                   deja_vus: dict[int, int] | None = None, court: bool = False,
                   paquets: list[dict] | None = None, isoles: set[int] | None = None) -> str:
    """probe_of : index dans `articles` → histoire à laquelle l'article est déjà rattaché.
    deja_vus : index → nombre de parutions antérieures d'un texte écarté jusqu'ici, devenu très repris.
    court : extraits stockés (SNIPPET_CHARS), pour le tri, au lieu des extraits longs.
    paquets : rangement des articles ({ids : index dans `articles`, candidates : histoires proches}), voir ranger().
    isoles : index des articles isolés, envoyés avec le début de leur extrait seulement (ISOLES_CHARS)."""
    probe_of, deja_vus, isoles = probe_of or {}, deja_vus or {}, isoles or set()

    def ligne(i: int) -> str:
        a = articles[i]
        extra = f" (+{len(a['mirrors'])} reprises)" if a["mirrors"] else ""
        if i in deja_vus:
            extra += f" (même texte déjà paru {deja_vus[i]} fois, écarté jusqu'ici)"
        if i in probe_of:
            extra += f" (déjà rattaché à #{probe_of[i]} : indique seulement s'il apporte un fait nouveau)"
        texte = a["snippet"] if court else texte_extrait(a)
        if i in isoles and ISOLES_CHARS and len(texte) > ISOLES_CHARS:
            texte = texte[:ISOLES_CHARS].rsplit(" ", 1)[0] + " […]"
        return f"[{i}] {a['domain']}{extra} | {a['title_guess']} | {texte}"

    if not paquets:
        return "NOUVEAUX ARTICLES :\n" + "\n".join(ligne(i) for i in range(len(articles)))
    lignes = ["NOUVEAUX ARTICLES, rangés par proximité de sujet. Ce rangement automatique n'est qu'une suggestion : "
              "un paquet peut mêler plusieurs événements, ou un même événement être réparti sur plusieurs paquets ; "
              "regroupe et rattache selon le contenu des articles."]
    for p in paquets:
        proches = ", ".join(f"#{c}" for c in p["candidates"]) or "aucune"
        titre = f"Paquet de {len(p['ids'])} articles proches" if len(p["ids"]) > 1 else "Article seul"
        lignes.append(f"\n— {titre} (histoires suivies les plus proches : {proches}) :")
        lignes += [ligne(i) for i in p["ids"]]
    return "\n".join(lignes)


def prompt_blocks(manifeste: str, journal: list[str], articles: str, cache: bool) -> list[dict]:
    """Manifeste puis journal (identiques au passage précédent, plus l'entrée du jour), puis les articles.
    Deux points de cache : fin du manifeste (toujours relu) et fin du journal (relu au passage suivant)."""
    blocks = [{"type": "text", "text": manifeste}] + [{"type": "text", "text": j} for j in journal]
    if cache:
        blocks[0]["cache_control"] = CACHE
        blocks[-1]["cache_control"] = CACHE
    return blocks + [{"type": "text", "text": articles}]


# --------------------------------------------------------------------------- Fournisseur LLM

class ReponseLLMInvalide(RuntimeError):
    """Réponse inutilisable : refus, réponse tronquée, JSON invalide ou incohérent.
    `usage` : consommation de l'appel, comptée même si la réponse est rejetée."""

    def __init__(self, message: str, usage: dict | None = None):
        super().__init__(message)
        self.usage = usage or {}


def usage_vide(modele: str) -> dict:
    return {"model": modele, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}


def nom_modele(purpose: str) -> str:
    """Modèle annoncé dans les journaux et les relevés d'échec. En mode openrouter : le premier modèle retenu
    (celui qui a réellement répondu est noté dans l'usage d'un appel réussi)."""
    if LLM_PROVIDER == "openrouter":
        return (MODELES_OPENROUTER.get(purpose) or ["openrouter"])[0]
    return MODEL if purpose == "principal" else TRI_MODEL


def modele_manifeste() -> str:
    """Modèle noté avec le manifeste. Le cache de prompt d'Anthropic est propre à chaque modèle : changer de modèle
    Claude impose un manifeste neuf. En mode openrouter, pas de cache : un repli de modèle n'en impose pas."""
    return MODEL if LLM_PROVIDER == "anthropic" else "openrouter"


def ask_llm(system: str, content: str | list[dict], schema: dict, purpose: str, *,
            fournisseur: str | None = None, modeles: str | list[str] | None = None,
            valider=None) -> tuple[dict, dict]:
    """Appel à sortie JSON structurée (`schema`), quel que soit le fournisseur.
    purpose : "principal" (regroupement en histoires) ou "tri" (premier tri).
    content : texte, ou blocs de texte Anthropic. En mode openrouter, chaque bloc part dans son propre message
              utilisateur, pour que le cache du fournisseur relise les messages du début (manifeste, journal),
              identiques d'un passage à l'autre ; leurs cache_control sont gardés pour les modèles à cache explicite
              (voir cache_explicite).
    fournisseur, modeles : par défaut ceux de la configuration (LLM_PROVIDER ; CLAUDE_MODEL / TRI_MODEL, ou
              les modèles OpenRouter retenus par preparer_openrouter()).
    valider : contrôle de cohérence de la réponse, en mode openrouter seulement (en mode anthropic, le
              comportement historique est inchangé) ; lève ValueError si la réponse est fausse.
    Retourne (objet JSON, usage) ; usage : model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens.
    Réponse inutilisable → ReponseLLMInvalide (qui porte l'usage)."""
    fournisseur = fournisseur or LLM_PROVIDER
    if fournisseur == "anthropic":
        modele = modeles or (MODEL if purpose == "principal" or TRI_MODEL == "aucun" else TRI_MODEL)
        return _appel_anthropic(system, content, schema, purpose, modele)
    if fournisseur == "openrouter":
        liste = [modeles] if isinstance(modeles, str) else list(modeles or MODELES_OPENROUTER.get(purpose) or [])
        if not liste:
            raise RuntimeError(f"aucun modèle OpenRouter retenu pour l'appel {purpose}")
        if not isinstance(content, str) and not cache_explicite(liste[:MODELES_PAR_APPEL]):
            content = [{"type": "text", "text": b["text"]} for b in content]
        return _appel_openrouter(system, content, schema, purpose, liste, valider)
    raise ValueError(f"LLM_PROVIDER inconnu : {fournisseur}")


def cache_explicite(modeles: list[str]) -> bool:
    """Les points de cache (cache_control) servent-ils à ces modèles ? Oui pour Anthropic et Gemini, et pour tout
    modèle dont le catalogue facture l'écriture dans le cache : son fournisseur ne relit que jusqu'aux points marqués
    (gpt-6-luna, 02/12/2026 : sans eux, seul le message système était relu, et tout le reste réécrit à 1,25 ×)."""
    try:
        fiches = {m["id"]: m for m in catalogue_openrouter()}
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        fiches = {}

    def explicite(m: str) -> bool:
        prix = (fiches.get(m) or {}).get("pricing") or {}
        return m.startswith(("anthropic/", "google/")) or prix.get("input_cache_write") not in (None, "", "0")
    return any(explicite(m) for m in modeles)


def _appel_anthropic(system: str, content, schema: dict, purpose: str, modele: str) -> tuple[dict, dict]:
    """Appels Claude tels qu'avant l'adaptateur : tri sans repli, appel principal avec repli serveur."""
    client = anthropic.Anthropic()
    if purpose != "principal":   # tri, vérification : appel court, sans repli
        resp = client.messages.create(
            model=modele,
            max_tokens=8000,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        )
    else:
        params = dict(
            model=modele,
            max_tokens=16000,
            system=[{"type": "text", "text": system}],
            messages=[{"role": "user", "content": content}],
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
        )
        try:
            # Repli automatique sur un autre modèle si le modèle principal refuse la requête
            resp = client.beta.messages.create(
                **params, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
            )
        except anthropic.BadRequestError as e:
            log(f"Repli serveur non accepté pour {modele} ({e.message}) : appel standard.")
            resp = client.messages.create(**params)

    u = resp.usage
    # input_tokens : tokens au plein tarif ; le reste du prompt est lu dans le cache ou y est écrit
    usage = {"model": resp.model, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "cache_read_tokens": getattr(u, "cache_read_input_tokens", None) or 0,
             "cache_write_tokens": getattr(u, "cache_creation_input_tokens", None) or 0}
    if resp.stop_reason == "refusal":
        raise ReponseLLMInvalide("Claude a refusé la requête", usage)
    if resp.stop_reason == "max_tokens":
        raise ReponseLLMInvalide("Réponse tronquée (max_tokens atteint)", usage)
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text), usage


def _meme_modele(a: str, b: str) -> bool:
    """OpenRouter peut renvoyer l'identifiant sans « :free » ou avec une date : on compare les racines."""
    a, b = a.split(":")[0], b.split(":")[0]
    return a == b or a.startswith(b) or b.startswith(a)


def _cumuler(total: dict, usage: dict) -> None:
    total["model"] = usage.get("model") or total["model"]
    if usage.get("fournisseur"):
        total["fournisseur"] = usage["fournisseur"]
    for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
        total[k] += usage.get(k) or 0


def _appel_openrouter(system: str, texte: str | list[dict], schema: dict, purpose: str, modeles: list[str],
                      valider=None) -> tuple[dict, dict]:
    """Deux essais au plus. Si la réponse est inutilisable (refus, réponse tronquée, JSON invalide, non conforme
    au schéma ou incohérent), le second essai part sans le modèle fautif. Les erreurs d'API, elles, ont déjà
    profité des replis d'OpenRouter (paramètre `models`) : elles ne sont pas réessayées."""
    total = usage_vide(modeles[0])
    restants = list(modeles)
    for essai in (1, 2):
        try:
            data, usage = _requete_openrouter(system, texte, schema, purpose, restants[:MODELES_PAR_APPEL])
            if valider:
                try:
                    valider(data)
                except ValueError as e:
                    raise ReponseLLMInvalide(f"réponse incohérente de {usage['model']} : {e}", usage) from e
        except ReponseLLMInvalide as e:
            _cumuler(total, e.usage)
            fautif = e.usage.get("model") or restants[0]
            suivants = [m for m in restants if not _meme_modele(m, fautif)]
            if len(suivants) == len(restants):
                suivants = restants[1:]
            if essai == 2 or not suivants:
                raise ReponseLLMInvalide(str(e), total) from e
            log(f"  ! {purpose} : {e} — nouvel essai avec {suivants[0]}")
            restants = suivants
            continue
        _cumuler(total, usage)
        return data, total
    raise AssertionError("inaccessible")


def _attente(retry_after: str | None, defaut: float) -> float:
    try:
        return min(max(float(retry_after), 1.0), 60.0)
    except (TypeError, ValueError):
        return defaut


def parametres_sortie(purpose: str, modeles: list[str]) -> dict:
    """max_tokens et, s'il y a lieu, effort de raisonnement et température d'un appel OpenRouter.
    max_tokens : MAX_TOKENS_OPENROUTER, plafonné au maximum de sortie du modèle le plus limité de la liste.
    reasoning : seulement si tous les modèles de la liste acceptent le paramètre (avec require_parameters, un
    modèle qui ne l'accepterait pas serait écarté de la requête). Catalogue indisponible : ni plafond ni effort."""
    try:
        catalogue = {m["id"]: m for m in catalogue_openrouter()}
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        catalogue = {}
    fiches = [catalogue.get(m) for m in modeles]
    plafonds = [(f.get("top_provider") or {}).get("max_completion_tokens") for f in fiches if f]
    out = {"max_tokens": min([MAX_TOKENS_OPENROUTER.get(purpose, 16000)] + [p for p in plafonds if p])}
    def tous(parametre: str) -> bool:
        return all(f and parametre in (f.get("supported_parameters") or []) for f in fiches)

    effort = OPENROUTER_EFFORT.get(purpose)
    if effort and tous("reasoning"):
        out["reasoning"] = {"effort": effort}
    if OPENROUTER_TEMPERATURE and tous("temperature"):
        out["temperature"] = float(OPENROUTER_TEMPERATURE)
    return out


def _post_borne(url: str, body: dict, headers: dict, delai: float) -> httpx.Response:
    """POST dont la durée TOTALE est bornée à `delai` secondes. Le délai de lecture de httpx ne suffit pas :
    OpenRouter envoie des commentaires de maintien de connexion tant que le modèle travaille, ce qui le relance
    sans fin (le 02/12/2026, un appel à mistralai/mistral-nemo est resté plus de 30 min sans réponse).
    Durée dépassée ou silence de plus de 60 s → httpx.TimeoutException."""
    fin = time.monotonic() + delai
    with httpx.stream("POST", url, json=body, headers=headers,
                      timeout=httpx.Timeout(min(delai, 60.0), connect=30)) as r:
        morceaux = []
        for morceau in r.iter_bytes():
            morceaux.append(morceau)
            if time.monotonic() > fin:
                raise httpx.ReadTimeout(f"pas de réponse complète en {delai:.0f} s")
        # iter_bytes() a déjà décompressé le corps : sans ces en-têtes, httpx ne le décompresse pas une seconde fois
        entetes = [(k, v) for k, v in r.headers.items()
                   if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")]
        return httpx.Response(r.status_code, headers=entetes, content=b"".join(morceaux))


def _requete_openrouter(system: str, texte: str | list[dict], schema: dict, purpose: str,
                        modeles: list[str]) -> tuple[dict, dict]:
    """Un appel à OpenRouter, qui passe de lui-même au modèle suivant de `modeles` en cas d'erreur.
    Débit dépassé ou fournisseur indisponible (429, 502, 503) : deux nouveaux essais, après Retry-After.
    Pas de réponse dans le délai d'OPENROUTER_TIMEOUT, ou connexion coupée en cours de réponse → ReponseLLMInvalide,
    pour que _appel_openrouter réessaie sans ce modèle."""
    body = {
        "models": modeles,
        # blocs (manifeste, entrées de journal, articles) : un message chacun. Certains fournisseurs (gpt-6-luna,
        # 02/12/2026) écrivent tout le prompt dans leur cache mais n'en relisent que des messages entiers : un seul
        # message utilisateur, qui change à chaque passage, n'était jamais relu.
        "messages": [{"role": "system", "content": system}]
                    + ([{"role": "user", "content": texte}] if isinstance(texte, str)
                       else [{"role": "user", "content": [b]} for b in texte]),
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": f"zimb_news_{purpose}", "strict": True, "schema": schema}},
        "provider": {"require_parameters": True,   # seulement les fournisseurs qui appliquent le schéma
                     **({"order": FOURNISSEURS_OPENROUTER[modeles[0]], "allow_fallbacks": True}
                        if modeles[0] in FOURNISSEURS_OPENROUTER else {})},
        **parametres_sortie(purpose, modeles),
    }
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    debut = time.monotonic()
    for essai in range(3):
        try:
            r = _post_borne(f"{OPENROUTER_API}/chat/completions", body, headers,
                            OPENROUTER_TIMEOUT.get(purpose, 240.0))
        except httpx.ConnectError as e:
            if essai == 2:
                raise RuntimeError(f"OpenRouter injoignable : {e}") from e
            time.sleep(5)
            continue
        except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadError) as e:
            duree = time.monotonic() - debut
            log(f"  ! {purpose} : {modeles[0]} sans réponse exploitable après {duree:.0f} s "
                f"({type(e).__name__} : {e})")
            raise ReponseLLMInvalide(f"pas de réponse de {modeles[0]} en {duree:.0f} s ({type(e).__name__})",
                                     usage_vide(modeles[0])) from e
        if r.status_code in (429, 502, 503) and essai < 2:
            attente = _attente(r.headers.get("retry-after"), 15.0 * (essai + 1))
            log(f"  OpenRouter {r.status_code} ({purpose}) : nouvel essai dans {attente:.0f} s")
            time.sleep(attente)
            continue
        break
    duree = time.monotonic() - debut

    try:
        corps = r.json()
    except ValueError:
        corps = {}
    corps = corps if isinstance(corps, dict) else {}
    erreur = corps.get("error")
    if r.status_code >= 400 or (erreur and not corps.get("choices")):
        detail = erreur.get("message") if isinstance(erreur, dict) else None
        raise RuntimeError(f"OpenRouter {r.status_code} : {detail or r.text[:300]}")

    u = corps.get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    lus, ecrits = int(details.get("cached_tokens") or 0), int(details.get("cache_write_tokens") or 0)
    modele = corps.get("model") or modeles[0]
    # comme en mode anthropic : input_tokens = tokens d'entrée au plein tarif, hors cache
    usage = {"model": modele, "input_tokens": max(int(u.get("prompt_tokens") or 0) - lus - ecrits, 0),
             "output_tokens": int(u.get("completion_tokens") or 0), "cache_read_tokens": lus,
             "cache_write_tokens": ecrits}
    fournisseur = corps.get("provider") or "?"
    usage["fournisseur"] = fournisseur
    log(f"  {purpose} : réponse de {modele} ({fournisseur}) en {duree:.0f} s "
        f"({usage['input_tokens']} tokens en entrée" + (f", {lus} lus dans le cache" if lus else "")
        + (f", {ecrits} écrits dans le cache" if ecrits else "") + f", {usage['output_tokens']} en sortie)")
    choix = (corps.get("choices") or [{}])[0]
    if choix.get("error"):   # erreur du fournisseur pendant la génération, malgré le code 200
        e = choix["error"]
        raise ReponseLLMInvalide(f"erreur de {modele} pendant la génération : "
                                 f"{e.get('message') if isinstance(e, dict) else e}", usage)
    message = choix.get("message") or {}
    fin = choix.get("finish_reason")
    if message.get("refusal") or fin == "content_filter":
        raise ReponseLLMInvalide(f"{modele} a refusé la requête", usage)
    if fin == "length":
        raise ReponseLLMInvalide(f"Réponse tronquée (max_tokens atteint) par {modele}", usage)
    data = lire_json(message.get("content"))
    if data is None:
        raise ReponseLLMInvalide(f"JSON invalide renvoyé par {modele}", usage)
    ecarts = ecarts_schema(data, schema)
    if ecarts:
        raise ReponseLLMInvalide(f"réponse de {modele} non conforme au schéma : {' ; '.join(ecarts[:5])}", usage)
    return data, usage


def lire_json(contenu) -> dict | None:
    """Objet JSON d'une réponse ; accepte un bloc de code Markdown ou un court texte autour (certains modèles
    en ajoutent malgré la sortie structurée). None si aucun objet JSON n'est lisible."""
    if isinstance(contenu, list):   # contenu en plusieurs parties
        contenu = "".join(p.get("text", "") for p in contenu if isinstance(p, dict))
    if not isinstance(contenu, str):
        return None
    s = contenu.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    if m:
        s = m.group(1)
    for candidat in (s, s[s.find("{"):s.rfind("}") + 1]):
        try:
            data = json.loads(candidat)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def ecarts_schema(valeur, schema: dict, chemin: str = "$") -> list[str]:
    """Écarts d'une valeur au schéma JSON (types object, array, string, integer et enum, les seuls employés ici).
    Certains fournisseurs ne prennent le schéma que comme une indication : on le vérifie nous-mêmes."""
    t = schema.get("type")
    if t == "object":
        if not isinstance(valeur, dict):
            return [f"{chemin} : objet attendu"]
        props = schema.get("properties", {})
        ecarts = [f"{chemin}.{k} : manquant" for k in schema.get("required", []) if k not in valeur]
        if schema.get("additionalProperties") is False:
            ecarts += [f"{chemin}.{k} : champ inattendu" for k in valeur if k not in props]
        for k, sous in props.items():
            if k in valeur:
                ecarts += ecarts_schema(valeur[k], sous, f"{chemin}.{k}")
        return ecarts
    if t == "array":
        if not isinstance(valeur, list):
            return [f"{chemin} : liste attendue"]
        return [e for i, v in enumerate(valeur) for e in ecarts_schema(v, schema.get("items", {}), f"{chemin}[{i}]")]
    if t == "integer" and (not isinstance(valeur, int) or isinstance(valeur, bool)):
        return [f"{chemin} : entier attendu"]
    if t == "string" and not isinstance(valeur, str):
        return [f"{chemin} : texte attendu"]
    if t == "boolean" and not isinstance(valeur, bool):
        return [f"{chemin} : booléen attendu"]
    if "enum" in schema and valeur not in schema["enum"]:
        return [f"{chemin} : valeur hors liste ({str(valeur)[:40]})"]
    return []


def verifier_groupes(data: dict, n_articles: int, histoires: set[int]) -> None:
    """Cohérence de la réponse principale : chaque identifiant d'article parmi ceux envoyés, existing_story_id
    égal à 0 ou à une histoire connue. Lève ValueError : une réponse fausse n'est jamais publiée."""
    erreurs = []
    for k, g in enumerate(data["groups"]):
        hors = [i for i in g["article_ids"] if not 0 <= i < n_articles]
        if hors:
            erreurs.append(f"groupe {k} : article(s) inexistant(s) {hors[:5]}")
        if g["existing_story_id"] != 0 and g["existing_story_id"] not in histoires:
            erreurs.append(f"groupe {k} : histoire #{g['existing_story_id']} inconnue")
    if erreurs:
        raise ValueError(" ; ".join(erreurs[:6]) + (f" (+{len(erreurs) - 6} autres)" if len(erreurs) > 6 else ""))


def verifier_tri(data: dict, n_articles: int) -> None:
    """Cohérence du tri : identifiants parmi les articles envoyés (sinon rien n'est écarté)."""
    hors = [i for i in data["ecarter"] if not 0 <= i < n_articles]
    if hors:
        raise ValueError(f"article(s) inexistant(s) {hors[:5]}")


# Sélection des modèles gratuits d'OpenRouter

_catalogue: dict = {"le": 0.0, "modeles": []}


def catalogue_openrouter() -> list[dict]:
    """Catalogue public des modèles d'OpenRouter (sans clé), gardé CATALOGUE_TTL secondes en mémoire."""
    if not _catalogue["modeles"] or time.monotonic() - _catalogue["le"] > CATALOGUE_TTL:
        r = httpx.get(f"{OPENROUTER_API}/models", timeout=30)
        r.raise_for_status()
        _catalogue.update(le=time.monotonic(), modeles=r.json()["data"])
    return _catalogue["modeles"]


def _prix(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return -1.0   # prix absent ou illisible : pas considéré comme gratuit


def raison_inutilisable(fiche: dict | None, maintenant: dt.datetime,
                        marge: dt.timedelta = EXPIRATION_MARGE) -> str | None:
    """None si le modèle convient (variante :free gratuite, sortie structurée, contexte d'au moins CONTEXTE_MIN
    tokens, pas d'expiration avant maintenant + marge), sinon la raison."""
    if fiche is None:
        return "absent du catalogue OpenRouter"
    if not fiche["id"].endswith(":free"):
        return "pas une variante :free"
    prix = fiche.get("pricing") or {}
    if any(_prix(prix.get(k)) != 0 for k in ("prompt", "completion")):
        return f"plus gratuit (entrée {prix.get('prompt')} $, sortie {prix.get('completion')} $ par token)"
    if "structured_outputs" not in (fiche.get("supported_parameters") or []):
        return "sans sortie structurée (structured_outputs)"
    if (fiche.get("context_length") or 0) < CONTEXTE_MIN:
        return f"contexte trop court ({fiche.get('context_length')} tokens)"
    fin = fiche.get("expiration_date")
    if fin:
        try:
            quand = dt.datetime.fromisoformat(str(fin).replace("Z", "+00:00"))
        except ValueError:
            return f"date d'expiration illisible ({fin})"
        if quand.tzinfo is None:
            quand = quand.replace(tzinfo=dt.timezone.utc)
        if quand < maintenant + marge:
            return f"expire le {quand:%d/%m/%Y}"
    return None


def modeles_gratuits(marge: dt.timedelta = EXPIRATION_MARGE) -> dict[str, dict]:
    """Modèles gratuits utilisables : {identifiant : fiche du catalogue}."""
    maintenant = dt.datetime.now(dt.timezone.utc)
    return {m["id"]: m for m in catalogue_openrouter() if raison_inutilisable(m, maintenant, marge) is None}


def etat_preferes(preferes: list[str], marge: dt.timedelta = EXPIRATION_MARGE) -> dict[str, str | None]:
    """Pour chaque modèle préféré : None s'il est utilisable, sinon la raison."""
    fiches = {m["id"]: m for m in catalogue_openrouter()}
    maintenant = dt.datetime.now(dt.timezone.utc)
    return {p: raison_inutilisable(fiches.get(p), maintenant, marge) for p in preferes}


def preparer_openrouter() -> None:
    """Retient les modèles du passage : ceux des listes de préférence encore utilisables, dans l'ordre.
    Aucun modèle principal → RuntimeError (le job échoue franchement). Aucun modèle de tri → le tri passe par
    les modèles principaux."""
    etats = etat_preferes(list(dict.fromkeys(PREFERES_PRINCIPAL + PREFERES_TRI)))
    for m, raison in etats.items():
        if raison:
            log(f"  ! modèle écarté {m} : {raison}")
    principal = [m for m in PREFERES_PRINCIPAL if etats[m] is None]
    tri = [m for m in PREFERES_TRI if etats[m] is None]
    if not principal:
        raise RuntimeError("aucun modèle de PREFERES_PRINCIPAL n'est disponible gratuitement : en choisir d'autres "
                           "(tools/compare_models.py) ou repasser LLM_PROVIDER=anthropic")
    if not tri and TRI_MODEL != "aucun":
        log("  ! aucun modèle de PREFERES_TRI disponible : le tri passe par les modèles principaux")
    MODELES_OPENROUTER.update(principal=principal, tri=tri or principal)
    log(f"OpenRouter : appel principal {' > '.join(principal[:MODELES_PAR_APPEL])}"
        + ("" if TRI_MODEL == "aucun" else f" ; tri {' > '.join(MODELES_OPENROUTER['tri'][:MODELES_PAR_APPEL])}"))


def ask_claude(content: list[dict], valider=None) -> tuple[list[dict], dict]:
    """Appel principal (Claude ou, en mode openrouter, modèles gratuits) : groupes d'articles."""
    data, usage = ask_llm(system_principal(), content, schema_principal(), "principal", valider=valider)
    return data["groups"], usage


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


def prompt_tri(articles: list[dict], threads: list[dict]) -> str:
    suivies = "\n".join(f"- {t['title']}" for t in sorted(threads, key=lambda t: t["id"])) or "(aucune)"
    return f"HISTOIRES DÉJÀ SUIVIES :\n{suivies}\n\n{articles_texte(articles, court=True)}"


def trier(articles: list[dict], threads: list[dict]) -> tuple[set[int], dict]:
    """Premier tri (Haiku, ou modèle gratuit en mode openrouter) : indices (dans `articles`) à écarter, et
    consommation. En cas d'échec, rien n'est écarté (tout part au modèle principal)."""
    vide = {"tri_input_tokens": 0, "tri_output_tokens": 0}
    if TRI_MODEL == "aucun" or not articles:
        return set(), vide

    def tri_usage(u: dict) -> dict:
        return {"tri_input_tokens": u.get("input_tokens") or 0, "tri_output_tokens": u.get("output_tokens") or 0}

    try:
        data, usage = ask_llm(SYSTEM_TRI, prompt_tri(articles, threads), SCHEMA_TRI, "tri",
                              valider=lambda d: verifier_tri(d, len(articles)))
        ecarter = {i for i in data["ecarter"] if isinstance(i, int) and 0 <= i < len(articles)}
        return ecarter, tri_usage(usage)
    except ReponseLLMInvalide as e:   # refus, réponse tronquée ou inexploitable : consommation tout de même relevée
        log(f"Tri {nom_modele('tri')} sans résultat ({str(e)[:300]}) : rien d'écarté.")
        return set(), tri_usage(e.usage)
    except Exception as e:   # le tri n'est qu'une économie : en cas d'erreur, le modèle principal voit tout
        log(f"Tri {nom_modele('tri')} indisponible ({str(e)[:300]}) : rien d'écarté.")
        return set(), vide


# --------------------------------------------------------------------------- Vérification avant publication
# Filet de sécurité contre les informations fausses : chaque texte destiné au site (nouvelle histoire, nouveau titre,
# évolution) est relu, avec les extraits d'où il vient, par un AUTRE modèle que celui qui l'a rédigé. Un texte jugé
# infidèle n'est pas publié : l'évolution ou le nouveau titre est retiré (l'article reste rattaché à son histoire),
# la nouvelle histoire n'est pas créée. Si la relecture elle-même échoue, le passage échoue (rien n'est publié,
# les articles seront relus au passage suivant). Les chiffres absents des extraits sont signalés au relecteur.

SYSTEM_VERIF = """Tu relis, avant publication, des textes rédigés automatiquement par un autre modèle pour un site d'actualité, à partir de débuts d'articles de presse (les SOURCES). Les sources sont reconstituées automatiquement : elles peuvent commencer au milieu d'une phrase ou contenir des répétitions.

Pour chaque élément, dis s'il est fidèle aux sources :
- fidele = true seulement si chaque fait du texte proposé (événement, sens d'une décision ou d'un verdict, personnes, lieux, chiffres, dates) figure dans les sources ou, pour une histoire déjà suivie, dans sa présentation ;
- fidele = false si le texte contredit les sources ou l'histoire (par exemple condamné au lieu d'acquitté, hausse au lieu de baisse, mauvaise personne ou mauvais lieu), s'il ajoute un fait ou un chiffre absent des sources, ou s'il présente une hypothèse ou une rumeur comme un fait établi ;
- une reformulation, un résumé ou un arrondi fidèle est accepté ; le style et le choix des faits retenus ne sont pas jugés.
Des « chiffres absents des sources » sont parfois signalés : vérifie s'ils sont justifiés (calcul évident, écriture en lettres) ou inventés. Une « citation du rédacteur » est parfois donnée : elle figure bien dans les sources, mais vérifie que le texte proposé dit la même chose qu'elle.

Dis aussi s'il est prudent, même s'il est fidèle :
- prudent = false s'il présente comme coupable une personne seulement soupçonnée, interpellée, mise en examen, poursuivie ou jugée sans condamnation, ou s'il se trompe sur le stade de la procédure ;
- prudent = false s'il reprend une rumeur, une accusation non prouvée ou l'affirmation d'une partie (police, armée, gouvernement, plaignant) sans l'attribuer, ou s'il retire le conditionnel des sources ;
- prudent = false s'il nomme un mineur ou une victime de violences sexuelles, ou s'il contient un détail macabre ou complaisant.
Dans le doute, fidele = false ou prudent = false. probleme : en une phrase, ce qui est faux, non appuyé ou imprudent (chaîne vide si l'élément est fidèle et prudent).
Réponds pour chaque élément, avec son numéro."""

SCHEMA_VERIF = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "fidele": {"type": "boolean"},
                               "prudent": {"type": "boolean"}, "probleme": {"type": "string"}},
                "required": ["id", "fidele", "prudent", "probleme"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

NOMBRE = re.compile(r"\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")


def chiffres(texte: str) -> set[str]:
    """Nombres d'un texte, normalisés (« 1 502 » = « 1502 », « 1,38 » = « 1.38 »)."""
    return {re.sub(r"[   ]", "", n).replace(",", ".") for n in NOMBRE.findall(texte or "")}


def verification_active() -> bool:
    if VERIFICATION in ("1", "oui", "true"):
        return True
    if VERIFICATION in ("0", "non", "false"):
        return False
    return LLM_PROVIDER == "openrouter"


def elements_a_verifier(groups: list[dict], threads: list[dict]) -> list[dict]:
    """Textes à relire : nouvelle histoire (titre et résumé), nouveau titre et évolution d'une histoire suivie,
    chacun avec les extraits de ses articles (6 au plus) et, pour une histoire suivie, sa présentation."""
    fiches = {t["id"]: t for t in threads}
    items = []
    for gi, g in enumerate(groups):
        sources = [m["_a"] for m in g["members"]][:6]
        base = {"g": gi, "sources": sources, "preuve": g.get("_preuve")}   # preuve : None si pas de garde-fous
        if not g["thread_id"]:
            items.append({**base, "champ": "nouvelle", "texte": f"{g['title']} — {g['summary']}", "contexte": ""})
            continue
        t = fiches.get(g["thread_id"])
        contexte = (f"« {t['title']} » — {t['summary']}"
                    + (" Évolutions déjà connues : " + " | ".join(t["updates"]) if t.get("updates") else "")
                    if t else f"histoire #{g['thread_id']}")
        if g["title"] and (not t or g["title"] != t["title"]):
            items.append({**base, "champ": "titre", "texte": g["title"], "contexte": contexte})
        if g["update"]:
            items.append({**base, "champ": "evolution", "texte": g["update"], "contexte": contexte})
    return items


def texte_verification(items: list[dict]) -> str:
    libelles = {"nouvelle": "NOUVELLE HISTOIRE (titre — résumé)", "titre": "NOUVEAU TITRE D'UNE HISTOIRE SUIVIE",
                "evolution": "ÉVOLUTION D'UNE HISTOIRE SUIVIE"}
    blocs = []
    for k, it in enumerate(items):
        sources_txt = " ".join(f"{a['title_guess']} {texte_extrait(a)}" for a in it["sources"])
        absents = sorted(chiffres(it["texte"]) - chiffres(sources_txt + " " + it["contexte"]))
        lignes = [f"ÉLÉMENT [{k}] — {libelles[it['champ']]}"]
        if it["contexte"]:
            lignes.append(f"Histoire suivie : {it['contexte']}")
        lignes.append(f"Texte proposé : {it['texte']}")
        if it.get("preuve"):
            lignes.append(f"Citation du rédacteur : « {it['preuve']} »")
        if absents:
            lignes.append(f"Chiffres absents des sources : {', '.join(absents)}")
        lignes.append("Sources :")
        lignes += [f"- {a['domain']} | {a['title_guess']} | {texte_extrait(a)}" for a in it["sources"]]
        blocs.append("\n".join(lignes))
    return "\n\n".join(blocs)


def _normaliser(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    for avant, apres in (("’", "'"), ("‘", "'"), ("`", "'"), ("«", '"'), ("»", '"'), ("“", '"'), ("”", '"'),
                         ("–", "-"), ("—", "-")):
        s = s.replace(avant, apres)
    return re.sub(r"\s+", " ", s).strip(" .,;:!?\"'")


def citation_trouvee(preuve: str, sources: list[dict]) -> bool:
    """La preuve figure-t-elle mot pour mot dans les extraits (ou titres) des sources ? Typographie normalisée
    (apostrophes, guillemets, espaces, casse) ; « … » sépare des morceaux, qui doivent tous y figurer.
    Au moins 20 caractères en tout."""
    texte = _normaliser(" ".join(f"{a['title_guess']} {texte_extrait(a)} {a['snippet']}" for a in sources))
    morceaux = [m for m in (_normaliser(p) for p in re.split(r"\[?…\]?|\.\.\.", preuve or "")) if m]
    return sum(len(m) for m in morceaux) >= 20 and all(m in texte for m in morceaux)


def verifier_verdicts(data: dict, n: int) -> None:
    """Un verdict par élément, ni plus ni moins (sinon la relecture est réessayée par un autre modèle)."""
    ids = [v["id"] for v in data["verdicts"]]
    if sorted(set(ids)) != list(range(n)):
        raise ValueError(f"verdicts pour {sorted(set(ids))[:10]} au lieu de 0 à {n - 1}")


def modeles_verification(auteur: str) -> list[str] | None:
    """Relecteurs (mode openrouter) : les modèles retenus, sauf celui qui a rédigé. None en mode anthropic."""
    if LLM_PROVIDER != "openrouter":
        return None
    tous = list(dict.fromkeys(MODELES_OPENROUTER["principal"] + MODELES_OPENROUTER["tri"]))
    autres = [m for m in tous if not _meme_modele(m, auteur)]
    if not autres:
        log("  ! un seul modèle disponible : il relit ses propres textes")
    return autres or tous


def verifier_textes(groups: list[dict], articles: list[dict], threads: list[dict], auteur: str,
                    ignored: set[int] | None = None, *, modeles: list[str] | None = None,
                    fournisseur: str | None = None) -> tuple[list[dict], dict]:
    """Relit les textes des groupes (voir plus haut) et retire ceux jugés infidèles ou imprudents.
    Avec les garde-fous (groupes porteurs d'une preuve), un texte dont la preuve manque ou ne figure pas mot pour mot
    dans ses extraits est refusé d'office, sans relecture.
    `articles` : articles envoyés à l'appel principal ; `ignored` reçoit ceux d'une nouvelle histoire refusée.
    Retourne (groupes conservés, relevé : éléments relus, refusés, dont sans preuve valable, consommation, modèle,
    refus)."""
    items = elements_a_verifier(groups, threads)
    stats = {"verif_elements": len(items), "verif_rejets": 0, "verif_rejets_citation": 0, "verif_input_tokens": 0,
             "verif_output_tokens": 0, "verif_modele": "", "refus": []}
    if not items:
        return groups, stats
    problemes: dict[int, str] = {}
    for k, it in enumerate(items):
        if it["preuve"] is not None and not citation_trouvee(it["preuve"], it["sources"]):
            problemes[k] = ("pas de citation" if not it["preuve"]
                            else f"citation introuvable dans les extraits : « {it['preuve'][:150]} »")
    stats["verif_rejets_citation"] = len(problemes)
    a_relire = [k for k in range(len(items)) if k not in problemes]
    if a_relire:
        sous = [items[k] for k in a_relire]
        data, u = ask_llm(SYSTEM_VERIF, texte_verification(sous), SCHEMA_VERIF, "verification",
                          fournisseur=fournisseur, modeles=modeles or modeles_verification(auteur),
                          valider=lambda d: verifier_verdicts(d, len(sous)))
        stats.update(verif_input_tokens=u.get("input_tokens", 0), verif_output_tokens=u.get("output_tokens", 0),
                     verif_modele=u.get("model", ""))
        verdicts = {v["id"]: v for v in data["verdicts"]}
        for j, k in enumerate(a_relire):
            v = verdicts.get(j) or {"fidele": False, "prudent": False, "probleme": "pas de verdict"}
            if v.get("fidele") is not True or v.get("prudent") is not True:
                problemes[k] = (v.get("probleme") or "").strip() or ("imprudent" if v.get("fidele") else "infidèle")
    refusees = set()
    for k in sorted(problemes):
        it, probleme = items[k], problemes[k]
        stats["verif_rejets"] += 1
        stats["refus"].append({"champ": it["champ"], "texte": it["texte"][:300], "probleme": probleme[:300]})
        log(f"  ✗ {it['champ']} refusé à la relecture ({probleme[:200]}) : {it['texte'][:160]}")
        g = groups[it["g"]]
        if it["champ"] == "nouvelle":
            refusees.add(it["g"])
        elif it["champ"] == "evolution":
            g["update"] = ""
        else:
            g["title"] = ""
    if refusees and ignored is not None:
        index = {id(a): i for i, a in enumerate(articles)}
        ignored.update(index[id(m["_a"])] for gi in refusees for m in groups[gi]["members"]
                       if not m["mirror"] and id(m["_a"]) in index)
    return [g for gi, g in enumerate(groups) if gi not in refusees], stats


# --------------------------------------------------------------------------- Garde-fou anti-doublon
# Avant toute relecture, chaque nouvelle histoire proposée est comparée (embeddings du worker) aux histoires suivies ;
# si l'une lui ressemble, un AUTRE modèle que l'auteur dit s'il s'agit du même événement. Si oui, ses articles sont
# rattachés à l'histoire existante (sans texte : ni résumé ni évolution à publier) au lieu de créer un doublon.
# En cas d'échec de cette vérification, rien n'est fusionné : la nouvelle histoire suit la relecture normale.
DOUBLONS = (os.environ.get("DOUBLONS") or "auto").strip().lower()   # auto = comme VERIFICATION ; 1 ; 0
DOUBLON_SIM = float(os.environ.get("DOUBLON_SIM") or AUTO_ATTACH)    # ressemblance histoire ↔ histoire à soumettre
DOUBLON_CANDIDATS = 3

SYSTEM_DOUBLON = """Tu évites les doublons sur un site qui suit les histoires dont la presse francophone parle le plus. Pour chaque NOUVELLE HISTOIRE proposée, on te donne les histoires déjà suivies qui lui ressemblent le plus.

Si la nouvelle histoire traite du même événement précis qu'une de ces histoires, ou de sa suite directe (nouveau bilan, réaction, décision dans la même affaire), réponds l'identifiant de cette histoire. Sinon, réponds 0.
Un même thème général (même pays, même dossier, même personne) ne suffit pas : il faut le même événement. Dans le doute, réponds 0.
Réponds pour chaque nouvelle histoire, avec son numéro."""

SCHEMA_DOUBLON = {
    "type": "object",
    "properties": {
        "reponses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "histoire": {"type": "integer"}},
                "required": ["id", "histoire"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["reponses"],
    "additionalProperties": False,
}


def doublons_actifs() -> bool:
    if DOUBLONS in ("1", "oui", "true"):
        return True
    if DOUBLONS in ("0", "non", "false"):
        return False
    return verification_active()


def candidats_doublons(groups: list[dict], threads: list[dict], seuil: float | None = None) -> dict[int, list]:
    """{indice du groupe : [(histoire, similarité)…]} pour chaque nouvelle histoire qui ressemble à des histoires
    suivies (DOUBLON_CANDIDATS au plus, similarité ≥ seuil)."""
    seuil = DOUBLON_SIM if seuil is None else seuil
    nouvelles = [gi for gi, g in enumerate(groups) if not g["thread_id"]]
    if not nouvelles or not threads:
        return {}
    N = embed([f"{groups[gi]['title']}. {groups[gi]['summary']}" for gi in nouvelles])
    T = embed([f"{t['title']}. {t['summary']}" for t in threads])
    S = N @ T.T
    out = {}
    for r, gi in enumerate(nouvelles):
        proches = [(threads[j], float(S[r, j])) for j in np.argsort(-S[r])[:DOUBLON_CANDIDATS] if S[r, j] >= seuil]
        if proches:
            out[gi] = proches
    return out


def fusionner_doublons(groups: list[dict], threads: list[dict], auteur: str, *, modeles: list[str] | None = None,
                       fournisseur: str | None = None) -> tuple[list[dict], dict]:
    """Rattache à une histoire suivie les nouvelles histoires qui en sont des doublons (voir plus haut).
    Retourne (groupes, relevé : candidats soumis, fusionnés, modèle, consommation, fusions)."""
    stats = {"doublons_candidats": 0, "doublons_fusionnes": 0, "doublons_modele": "",
             "doublons_input_tokens": 0, "doublons_output_tokens": 0, "fusions": []}
    candidats = list(candidats_doublons(groups, threads).items())
    stats["doublons_candidats"] = len(candidats)
    if not candidats:
        return groups, stats
    blocs = []
    for k, (gi, proches) in enumerate(candidats):
        g = groups[gi]
        blocs.append(f"NOUVELLE HISTOIRE [{k}] : {g['title']} — {g['summary']}\nHistoires suivies proches :\n"
                     + "\n".join(f"- #{t['id']} ({t['category']}) {t['title']} — {t['summary']}" for t, _ in proches))
    permis = [{t["id"] for t, _ in proches} | {0} for _, proches in candidats]

    def valider(d: dict) -> None:
        vus = {r["id"]: r["histoire"] for r in d["reponses"]}
        if sorted(vus) != list(range(len(candidats))):
            raise ValueError(f"réponses pour {sorted(vus)[:10]} au lieu de 0 à {len(candidats) - 1}")
        hors = [k for k, h in vus.items() if h not in permis[k]]
        if hors:
            raise ValueError(f"histoire hors des candidates pour {hors[:5]}")

    try:
        data, u = ask_llm(SYSTEM_DOUBLON, "\n\n".join(blocs), SCHEMA_DOUBLON, "verification", fournisseur=fournisseur,
                          modeles=modeles or modeles_verification(auteur), valider=valider)
    except Exception as e:   # pas de fusion : la nouvelle histoire suit la relecture normale
        log(f"  ! vérification des doublons impossible ({str(e)[:200]}) : aucune fusion")
        return groups, stats
    stats.update(doublons_modele=u.get("model", ""), doublons_input_tokens=u.get("input_tokens", 0),
                 doublons_output_tokens=u.get("output_tokens", 0))
    reponses = {r["id"]: r["histoire"] for r in data["reponses"]}
    for k, (gi, proches) in enumerate(candidats):
        tid = reponses.get(k, 0)
        if not tid or tid not in permis[k]:
            continue
        t = next(t for t, _ in proches if t["id"] == tid)
        g = groups[gi]
        log(f"  ⇄ doublon : « {g['title'][:90]} » rattachée à #{tid} « {t['title'][:90]} »")
        stats["fusions"].append({"titre": g["title"][:200], "histoire": tid})
        g.update(thread_id=tid, title="", summary="", update="", category=t["category"], tags=[])
        stats["doublons_fusionnes"] += 1
    return groups, stats


SOURCES_MAX = 5   # sources affichées par texte : [1] à [5]


def sources_des_textes(groups: list[dict], threads: list[dict]) -> list[dict]:
    """Pour chaque texte publié (résumé d'une nouvelle histoire, nouveau titre, évolution), ses articles sources dans
    l'ordre d'affichage : l'article qui contient la preuve d'abord, puis les autres articles du groupe, les reprises
    en dernier ; SOURCES_MAX au plus. À calculer avant merge_auto (les articles rattachés automatiquement n'ont pas
    servi à rédiger le texte). `_g` : groupe d'origine, retiré avant l'envoi (voir textes_publies)."""
    titres = {t["id"]: t["title"] for t in threads}
    out = []
    for g in groups:
        champs = []
        if not g["thread_id"]:
            champs.append(("resume", g["summary"]))
        else:
            if g["title"] and g["title"] != titres.get(g["thread_id"]):
                champs.append(("titre", g["title"]))
            if g["update"]:
                champs.append(("evolution", g["update"]))
        if not champs:
            continue
        membres = [m for m in g["members"] if not m["mirror"]] + [m for m in g["members"] if m["mirror"]]
        if g.get("_preuve"):
            # tri stable : articles originaux avant les reprises, et parmi eux celui qui contient la preuve d'abord
            membres.sort(key=lambda m: (m["mirror"], not citation_trouvee(g["_preuve"], [m["_a"]])))
        urls = list(dict.fromkeys(m["url"] for m in membres))[:SOURCES_MAX]
        if not urls:
            continue
        out += [{"champ": c, "texte": texte, "membre": urls[0], "sources": urls, "_g": g} for c, texte in champs]
    return out


def textes_publies(textes: list[dict], groups: list[dict]) -> list[dict]:
    """Textes dont le groupe est toujours publié après merge_auto (un groupe vidé par les rattachements automatiques
    disparaît) et dont l'article repère y figure encore."""
    gardes = {id(g): {m["url"] for m in g["members"]} for g in groups}
    return [{k: v for k, v in t.items() if k != "_g"} for t in textes
            if t["membre"] in gardes.get(id(t["_g"]), set())]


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
            **({"_preuve": str(g["preuve"]).strip()} if "preuve" in g else {}),   # vérifiée, jamais stockée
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
    elif m.get("modele") != modele_manifeste():
        raison = f"modèle changé ({m.get('modele')} → {modele_manifeste()})"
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
    if LLM_PROVIDER not in FOURNISSEURS:
        log(f"::error::LLM_PROVIDER inconnu : {LLM_PROVIDER!r} (valeurs possibles : {', '.join(FOURNISSEURS)})")
        return 1
    cle = "ANTHROPIC_API_KEY" if LLM_PROVIDER == "anthropic" else "OPENROUTER_API_KEY"
    required = ["SUPABASE_URL", "SUPABASE_SECRET_KEY"] + ([] if DRY_RUN else [cle])
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        log(f"Configuration incomplète, exécution ignorée. Manquant : {', '.join(missing)}")
        return 0
    if LLM_PROVIDER == "openrouter":
        # Modèles gratuits encore disponibles parmi les préférés ; aucun → échec franc, rien n'est lu ni écrit
        try:
            preparer_openrouter()
        except (RuntimeError, httpx.HTTPError) as e:
            log(f"::error::OpenRouter : {e}")
            return 1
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
        log(f"Tri {nom_modele('tri')} : {len(tri_ecartes)}/{len(candidats)} écarté(s), "
            f"{tri_usage['tri_input_tokens']} tokens en entrée, {tri_usage['tri_output_tokens']} en sortie"
            + (f" — {exemples}" if exemples else ""))
    routing["to_claude"] = [k for k in routing["to_claude"] if k not in tri_ecartes]
    if len(routing["to_claude"]) > MAX_ARTICLES:   # ne devrait pas arriver avec des lots de 30 min
        prioritaires = [k for k in routing["to_claude"] if k in routing["probes"] or k in routing["deja_vus"]]
        autres = [k for k in routing["to_claude"] if k not in prioritaires]
        garde = sorted(prioritaires + autres[:max(0, MAX_ARTICLES - len(prioritaires))])
        log(f"  ! {len(routing['to_claude']) - len(garde)} article(s) au-delà de {MAX_ARTICLES} non analysé(s)")
        routing["to_claude"] = garde

    # Rangement (mode openrouter par défaut) : articles proches ensemble, chaque paquet avec ses histoires candidates
    paquets_k = None
    if rangement_actif() and routing["to_claude"] and routing["A"] is not None:
        routing["to_claude"], paquets_k = ranger(routing["to_claude"], routing["A"], routing["S"], threads,
                                                 routing["probes"])
    prompt_articles = [articles[k] for k in routing["to_claude"]]
    probe_of = {i: routing["probes"][k] for i, k in enumerate(routing["to_claude"]) if k in routing["probes"]}
    deja_vus = {i: routing["deja_vus"][k] for i, k in enumerate(routing["to_claude"]) if k in routing["deja_vus"]}
    paquets, isoles = None, set()
    if paquets_k:
        position = {k: i for i, k in enumerate(routing["to_claude"])}
        paquets = [{"ids": [position[k] for k in p["ks"]], "candidates": p["candidates"]} for p in paquets_k]
        if ISOLES_CHARS:
            isoles = articles_isoles(routing["to_claude"], paquets_k, articles, routing["S"], routing["probes"],
                                     routing["deja_vus"])
        log(f"Rangement : {len(paquets)} paquet(s) pour {len(prompt_articles)} article(s), "
            f"{len({c for p in paquets for c in p['candidates']})} histoire(s) candidate(s)"
            + (f", {len(isoles)} article(s) isolé(s) à extrait court" if ISOLES_CHARS else ""))
    n_auto = sum(len(ks) for ks in routing["auto"].values())
    n_rep = sum(len(ks) for ks in routing["reprises"].values())
    log(f"Empreintes : {n_rep} texte(s) déjà traité(s) rattaché(s) à {len(routing['reprises'])} histoire(s), "
        f"{len(routing['ecartes'])} déjà écarté(s) ignoré(s), {len(deja_vus)} écarté(s) mais très repris renvoyé(s) ; "
        f"embeddings : {n_auto} article(s) rattaché(s) automatiquement "
        f"à {len(routing['auto'])} histoire(s) ; {len(prompt_articles)} envoyé(s) à Claude (dont {len(probe_of)} sonde(s))")

    manif, content = None, []
    if prompt_articles:
        if paquets and MANIFESTE_OPENROUTER != "fige":   # manifeste limité aux candidates, neuf à chaque passage
            try:
                known_tags = rpc(http, "week_topics", {"days": 7, "lim": KNOWN_TAGS, "min_threads": 1})
            except RuntimeError as e:
                log(f"Sujets de la semaine indisponibles : {e}")
                known_tags = []
            manif = manifeste_reduit(threads, {c for p in paquets for c in p["candidates"]}, known_tags, started)
        else:
            manif = preparer_manifeste(http, threads, started, regulier)
        journal = manif["journal"] + ([manif["ajout"]] if manif["ajout"] else [])
        texte_articles = articles_texte(prompt_articles, probe_of, deja_vus, paquets=paquets, isoles=isoles)
        content = prompt_blocks(manif["texte"], journal, texte_articles, manif["cache"])
        log(f"Prompt : {manif['info']} — manifeste {len(manif['texte']):,} car., "
            f"journal {sum(map(len, journal)):,} car. (dont {len(manif['ajout']):,} nouveaux), "
            f"articles {len(texte_articles):,} car.")

    if DRY_RUN:
        if content:
            apercu = "\n\n".join(b["text"] for b in content)
            log(f"DRY_RUN : prompt de {len(apercu):,} caractères. Aperçu :\n{apercu[:2500]}\n…\n{apercu[-1500:]}")
        return 0

    usage = usage_vide(nom_modele("principal"))
    known_ids = {t["id"] for t in threads} | ({int(k) for k in manif["etat"]} if manif else set())
    raw = []
    if prompt_articles:
        try:
            # en mode openrouter, une réponse incohérente (article ou histoire inconnus) est refusée, jamais publiée
            raw, usage = ask_claude(content, valider=lambda d: verifier_groupes(d, len(prompt_articles), known_ids))
        except Exception as e:  # trace de l'échec en base (sans marquer les articles comme vus), puis échec du job
            rpc(http, "ingest_run_v2", {"payload": {**base, "seen_urls": [], "status": "error",
                                                    "error": str(e)[:1000], "model": nom_modele("principal"),
                                                    "groups": []}})
            raise
    else:
        log("Tous les articles ont été rattachés sans Claude : aucun appel.")

    ignored: set[int] = set()
    groups = build_groups(raw, prompt_articles, known_ids, ignored)
    doublons: dict = {}
    if raw and doublons_actifs():   # avant la relecture : une histoire fusionnée n'a plus de texte à relire
        groups, doublons = fusionner_doublons(groups, threads, usage["model"])
        if doublons["doublons_candidats"]:
            log(f"Doublons : {doublons['doublons_fusionnes']}/{doublons['doublons_candidats']} nouvelle(s) histoire(s) "
                f"rattachée(s) à une histoire suivie ({doublons['doublons_modele'] or 'pas de réponse'})")
    verif: dict = {}
    if raw and verification_active():
        try:
            groups, verif = verifier_textes(groups, prompt_articles, threads, usage["model"], ignored)
        except Exception as e:  # relecture impossible : rien n'est publié, les articles seront relus
            rpc(http, "ingest_run_v2", {"payload": {**base, "seen_urls": [], "status": "error",
                                                    "error": f"vérification : {str(e)[:980]}",
                                                    "model": usage["model"], "groups": []}})
            raise
        if verif["verif_elements"]:
            log(f"Relecture par {verif['verif_modele'] or '(aucun appel)'} : {verif['verif_rejets']}/"
                f"{verif['verif_elements']} texte(s) refusé(s), dont {verif['verif_rejets_citation']} sans preuve valable")
    textes = sources_des_textes(groups, threads)   # avant les rattachements automatiques
    groups = merge_auto(groups, routing["auto"], articles, threads, routing["reprises"])
    textes = textes_publies(textes, groups)
    payload = {
        **base, **usage, "status": "ok",
        "articles": [public_fields(m["_a"]) for g in groups for m in g["members"]],
        "groups": [{**{k: v for k, v in g.items() if k != "auto" and not k.startswith("_")},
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
            "nouveau_manifeste": bool(manif and manif["id"] is None),
            "cache": bool(manif and manif["cache"]) and LLM_PROVIDER == "anthropic",
            "gardes": sum(1 for g in groups for m in g["members"] if not m["mirror"]),
            "paquets": len(paquets) if paquets else 0,
            **{k: v for k, v in verif.items() if k != "refus"},
            **{k: v for k, v in doublons.items() if k != "fusions"},
            **({"doublons_fusions": doublons["fusions"][:10]} if doublons.get("fusions") else {}),
            **({"verif_refus": verif["refus"][:10]} if verif.get("refus") else {}),
        },
        "empreintes": [{"u": m["url"], "e": m["_fp"], "s": m["_slug"], "d": m["domain"], "a": flag}
                       for groupe, flag in ((analyses, True), (revus, False))
                       for a in groupe for m in [a] + a["mirrors"]],
    }
    if manif and manif["persister"]:
        apres["manifeste"] = {
            "id": manif["id"], "modele": modele_manifeste(), "texte": manif["texte"] if manif["id"] is None else None,
            "etat": manif["etat"],
            "ajout": {"le": started.isoformat(timespec="seconds"), "texte": manif["ajout"]} if manif["ajout"] else None,
        }
    for essai in (1, 2):
        try:
            rpc(http, "news_apres_run", {"payload": apres})
            break
        except (RuntimeError, httpx.HTTPError) as e:   # relevé déjà enregistré : on perd au pire empreintes et cache
            log(f"Empreintes et manifeste non enregistrés (essai {essai}) : {str(e)[:300]}")
    if textes:   # sources des textes publiés, pour les renvois [1], [2]… du site
        try:
            n = rpc(http, "news_sources_textes", {"payload": {"run_id": run_id, "textes": textes}})
            log(f"Sources : {n} renvoi(s) enregistré(s) pour {len(textes)} texte(s)")
        except (RuntimeError, httpx.HTTPError) as e:   # base pas encore migrée : textes publiés sans renvois
            log(f"Sources des textes non enregistrées : {str(e)[:300]}")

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
