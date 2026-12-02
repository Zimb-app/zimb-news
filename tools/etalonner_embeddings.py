"""Étalonnage des embeddings du worker sur les rattachements réels (lecture seule).

Référence : les articles rattachés par le worker à une histoire ces derniers jours (thread_articles, hors reprises
syndiquées et hors articles qui ont créé l'histoire, dont le résumé est tiré). Pour chaque article, les histoires
candidates sont celles actives à ce moment-là (nées avant lui, encore suivies dans les 6 heures précédentes), comme
dans un passage du worker. Textes embarqués comme dans le worker : « titre. extrait » pour l'article, « titre.
résumé » pour l'histoire.

Pour chaque modèle (local : celui du worker ; OpenRouter : /api/v1/embeddings) :
- similarité médiane avec la bonne histoire et avec la meilleure mauvaise ;
- exactitude : part des articles dont l'histoire la plus proche est la bonne ;
- règle de rattachement automatique du worker (score ≥ seuil et avance ≥ marge sur la 2e histoire) : précision et
  couverture au seuil actuel, et plus petit seuil qui garde une précision d'au moins 99 % (couverture obtenue) ;
- seuil équivalent pour EMPREINTE_SIM (même rang dans la distribution des bonnes similarités que 0,45 pour le
  modèle actuel).

Usage : python tools/etalonner_embeddings.py [--jours 3] [--max 800] [--modeles local,baai/bge-m3,…] [--sortie f.md]
Variables : SUPABASE_URL, SUPABASE_SECRET_KEY, OPENROUTER_API_KEY (modèles OpenRouter), EMBED_CACHE (facultatif).
Rien n'est écrit en base.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import random
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))
import worker as w  # noqa: E402

MODELES_DEFAUT = ["local", "baai/bge-m3", "intfloat/multilingual-e5-large", "nvidia/nemotron-3.5-embed-1b:free",
                  "nvidia/nemotron-3.5-embed-8b:free"]
PRECISION_CIBLE = 0.99


# --------------------------------------------------------------------------- Données (lecture seule)

def lire_tout(http: httpx.Client, table: str, params: dict, page: int = 1000) -> list[dict]:
    out, debut = [], 0
    while True:
        r = http.get(f"{os.environ['SUPABASE_URL']}/rest/v1/{table}", params=params,
                     headers={**w.supabase_headers(), "Range-Unit": "items", "Range": f"{debut}-{debut + page - 1}"})
        r.raise_for_status()
        lot = r.json()
        out += lot
        if len(lot) < page:
            return out
        debut += page


def charger(http: httpx.Client, jours: int, maximum: int) -> tuple[list[dict], list[dict]]:
    """(cas, histoires) ; cas : {texte, bonne (id), candidates (ids)}."""
    depuis = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=jours + 1)).isoformat()
    histoires = lire_tout(http, "threads", {"select": "id,title,summary,first_seen,last_seen,created_run_id",
                                            "last_seen": f"gte.{depuis}", "order": "id"})
    fiches = {h["id"]: h for h in histoires}
    liens = lire_tout(http, "thread_articles", {"select": "article_url,thread_id,run_id,added_at",
                                                 "is_mirror": "eq.false", "order": "added_at.desc",
                                                 "added_at": f"gte.{(dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=jours)).isoformat()}"})
    # hors articles qui ont créé l'histoire (son résumé en vient : trop facile)
    liens = [l for l in liens if l["thread_id"] in fiches and l["run_id"] != fiches[l["thread_id"]]["created_run_id"]]
    random.Random(1).shuffle(liens)
    liens = liens[:maximum]
    articles = {}
    urls = [l["article_url"] for l in liens]
    for i in range(0, len(urls), 40):
        liste = ",".join('"' + u.replace("\\", "\\\\").replace('"', '\\"') + '"' for u in urls[i:i + 40])
        for a in lire_tout(http, "articles", {"select": "url,title_guess,snippet", "url": f"in.({liste})"}):
            articles[a["url"]] = a
    t = lambda s: w.parse_ts(s)  # noqa: E731
    cas = []
    for l in liens:
        a = articles.get(l["article_url"])
        if not a:
            continue
        quand = t(l["added_at"])
        candidates = [h["id"] for h in histoires
                      if t(h["first_seen"]) <= quand and t(h["last_seen"]) >= quand - dt.timedelta(hours=w.ACTIVE_HOURS)]
        candidates = sorted(candidates, key=lambda i: t(fiches[i]["last_seen"]), reverse=True)[:w.MAX_THREADS]
        if l["thread_id"] in candidates and len(candidates) >= 2:
            cas.append({"texte": f"{a['title_guess']}. {a['snippet'] or ''}", "bonne": l["thread_id"],
                        "candidates": candidates})
    for h in histoires:   # comme active_threads_v2 : résumé abrégé à 220 caractères
        h["texte"] = f"{h['title']}. {(h['summary'] or '')[:220]}"
    return cas, histoires


# --------------------------------------------------------------------------- Embeddings

def embarquer(modele: str, textes: list[str], cote: str) -> tuple[np.ndarray, float]:
    """Vecteurs normalisés et coût (en $) ; cote = "article" ou "histoire" (préfixes de e5)."""
    if modele == "local":
        return w.embed(textes, fournisseur="local"), 0.0
    if "e5" in modele:   # e5 : préfixe « query: » des deux côtés pour une similarité symétrique
        textes = [f"query: {x}" for x in textes]
    vecteurs, cout = [], 0.0
    for i in range(0, len(textes), 64):
        for essai in range(3):
            r = httpx.post(f"{w.OPENROUTER_API}/embeddings", timeout=120,
                           headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                           json={"model": modele, "input": textes[i:i + 64]})
            if r.status_code in (429, 502, 503) and essai < 2:
                time.sleep(w._attente(r.headers.get("retry-after"), 10.0 * (essai + 1)))
                continue
            break
        corps = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code >= 400 or "data" not in corps:
            raise RuntimeError(f"{r.status_code} : {str(corps.get('error') or r.text)[:200]}")
        vecteurs += [d["embedding"] for d in sorted(corps["data"], key=lambda d: d["index"])]
        cout += float((corps.get("usage") or {}).get("cost") or 0)
    m = np.array(vecteurs, dtype=np.float32)
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None), cout


# --------------------------------------------------------------------------- Mesures

def mesurer(cas: list[dict], histoires: list[dict], A: np.ndarray, H: np.ndarray) -> dict:
    col = {h["id"]: j for j, h in enumerate(histoires)}
    bonnes, mauvaises, ecarts, justes = [], [], [], []
    for k, c in enumerate(cas):
        idx = np.array([col[i] for i in c["candidates"]])
        s = A[k] @ H[idx].T
        ordre = np.argsort(-s)
        b = s[c["candidates"].index(c["bonne"])]
        meilleure_mauvaise = max(s[j] for j in range(len(s)) if c["candidates"][j] != c["bonne"])
        bonnes.append(float(b))
        mauvaises.append(float(meilleure_mauvaise))
        ecarts.append(float(s[ordre[0]] - s[ordre[1]]))
        justes.append(c["candidates"][ordre[0]] == c["bonne"])
    best = np.array([max(b, m) for b, m in zip(bonnes, mauvaises)])
    ecarts, justes = np.array(ecarts), np.array(justes)

    def regle(seuil: float, marge: float) -> tuple[float, float]:
        pris = (best >= seuil) & (ecarts >= marge)
        return (float(justes[pris].mean()) if pris.any() else float("nan")), float(pris.mean())

    res = {"n": len(cas), "med_bonne": float(np.median(bonnes)), "med_mauvaise": float(np.median(mauvaises)),
           "exactitude": float(justes.mean()), "bonnes": np.array(bonnes), "regle": regle}
    # meilleure règle : couverture maximale avec au moins PRECISION_CIBLE de précision, seuil et marge cherchés
    # ensemble (la précision n'est pas monotone en un seul des deux) ; et, par marge, la meilleure couverture
    res["seuils"], res["meilleure"] = {}, None
    for marge in np.arange(0.05, 0.255, 0.01):
        meilleure_marge = None
        for s in np.arange(0.30, 0.99, 0.01):
            p, couv = regle(float(s), float(marge))
            if p == p and p >= PRECISION_CIBLE and couv > 0 and (meilleure_marge is None or couv > meilleure_marge[2]):
                meilleure_marge = (float(s), p, couv)
        if meilleure_marge:
            res["seuils"][round(float(marge), 2)] = meilleure_marge
            if res["meilleure"] is None or meilleure_marge[2] > res["meilleure"][3]:
                res["meilleure"] = (meilleure_marge[0], round(float(marge), 2), meilleure_marge[1], meilleure_marge[2])
    return res


def rapport(mesures: dict, jours: int) -> str:
    ref = mesures.get("local")
    rang_empreinte = float((ref["bonnes"] < w.EMPREINTE_SIM).mean()) if ref else 0.05
    lignes = [f"# Étalonnage des embeddings — {dt.datetime.now(dt.timezone.utc):%d/%m/%Y %H:%M} UTC", "",
              f"Référence : rattachements réels des {jours} derniers jours (hors reprises et articles fondateurs), "
              f"{next(iter(mesures.values()))['n'] if mesures else 0} articles ; candidates : histoires actives "
              f"au moment de l'article ({w.MAX_THREADS} au plus).", "",
              "| Modèle | Bonne histoire (médiane) | Meilleure mauvaise (médiane) | Exactitude | Règle actuelle "
              f"({w.AUTO_ATTACH:.2f} / marge {w.AUTO_MARGIN:.2f}) : précision · couverture | Meilleure règle à "
              f"{PRECISION_CIBLE:.0%} de précision : seuil / marge · couverture (précision) | EMPREINTE_SIM équivalent | Coût |",
              "|---|---|---|---|---|---|---|---|"]
    for modele, m in mesures.items():
        if "erreur" in m:
            lignes.append(f"| `{modele}` | erreur : {m['erreur']} | | | | | | |")
            continue
        p, couv = m["regle"](w.AUTO_ATTACH, w.AUTO_MARGIN)
        b = m["meilleure"]
        seuil = f"{b[0]:.2f} / marge {b[1]:.2f} · {b[3]:.0%} ({b[2]:.1%})" if b else "jamais atteint"
        emp = float(np.quantile(m["bonnes"], rang_empreinte))
        lignes.append(f"| `{modele}` | {m['med_bonne']:.3f} | {m['med_mauvaise']:.3f} | {m['exactitude']:.1%} "
                      f"| {p:.1%} · {couv:.0%} | {seuil} | {emp:.3f} | {m['cout']:.4f} $ |")
    lignes += ["", "Précision : part des rattachements automatiques qui vont à la bonne histoire ; couverture : part "
               "des articles rattachés sans LLM. Les seuils d'un modèle ne valent que pour lui.", "",
               "Meilleure règle par marge (seuil · précision · couverture) :", ""]
    for modele, m in mesures.items():
        if "erreur" not in m:
            lignes.append(f"- `{modele}` : " + " ; ".join(
                f"marge {marge:.2f} → {s[0]:.3f} · {s[1]:.1%} · {s[2]:.0%}" for marge, s in sorted(m["seuils"].items()) if round(marge * 100) % 5 == 0))
    return "\n".join(lignes)


def main() -> int:
    p = argparse.ArgumentParser(description="Étalonne les embeddings sur les rattachements réels (lecture seule).")
    p.add_argument("--jours", type=int, default=3)
    p.add_argument("--max", type=int, default=800, help="articles de référence au plus")
    p.add_argument("--modeles", default=",".join(MODELES_DEFAUT))
    p.add_argument("--sortie")
    args = p.parse_args()
    modeles = [m.strip() for m in args.modeles.split(",") if m.strip()]
    manquant = [k for k in ("SUPABASE_URL", "SUPABASE_SECRET_KEY") if not os.environ.get(k)]
    if any(m != "local" for m in modeles) and not os.environ.get("OPENROUTER_API_KEY"):
        manquant.append("OPENROUTER_API_KEY")
    if manquant:
        w.log(f"Variables manquantes : {', '.join(manquant)}")
        return 2
    cas, histoires = charger(httpx.Client(timeout=60), args.jours, args.max)
    w.log(f"{len(cas)} articles de référence, {len(histoires)} histoires")
    if len(cas) < 30:
        w.log("Trop peu de rattachements pour étalonner.")
        return 1
    utiles = sorted({i for c in cas for i in c["candidates"]})
    histoires = [h for h in histoires if h["id"] in set(utiles)]
    mesures = {}
    for modele in modeles:
        debut = time.monotonic()
        try:
            A, c1 = embarquer(modele, [c["texte"] for c in cas], "article")
            H, c2 = embarquer(modele, [h["texte"] for h in histoires], "histoire")
            mesures[modele] = {**mesurer(cas, histoires, A, H), "cout": c1 + c2}
            w.log(f"{modele} : {time.monotonic() - debut:.0f} s")
        except Exception as e:   # noté dans le rapport
            mesures[modele] = {"erreur": f"{type(e).__name__} : {str(e)[:200]}", "n": len(cas)}
    texte = rapport(mesures, args.jours)
    print(texte)
    if args.sortie:
        Path(args.sortie).write_text(texte + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
