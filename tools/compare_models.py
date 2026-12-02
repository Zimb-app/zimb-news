"""Compare des modèles sur des prompts réels du worker, sans rien écrire en base.

Rejoue les N dernières fenêtres GDELT déjà traitées par le worker (un fichier de 15 min chacune) avec les histoires
actives et les sujets de la semaine d'aujourd'hui, comme un passage DRY_RUN : mêmes filtres (adresses sans titre,
pages d'archive, sources jamais gardées), mêmes regroupements de reprises, mêmes rattachements automatiques par
embeddings, même manifeste (neuf, sans journal) et même texte des articles. Les adresses déjà vues et les empreintes
sont ignorées : ces articles ont déjà été traités, sinon rien ne partirait au modèle.

Chaque prompt part à la référence, puis à chaque candidat : modèle OpenRouter (un à la fois, sans repli) ou modèle
Claude (claude-…, appelé exactement comme dans le worker, avec CLAUDE_EFFORT ; payant).

Lecture seule : histoires actives, sujets de la semaine, sources ignorées, derniers passages et, avec la référence
« historique », les rattachements enregistrés. Rien n'est écrit en base.

Usage :
  python tools/compare_models.py [--n 4] [--modeles id1,id2] [--reference MODELE|historique|aucun]
                                 [--etape principal|tri] [--sortie rapport.md] [--brut reponses.json]

  --modeles    défaut : « gratuits », tous les modèles gratuits utilisables du catalogue OpenRouter (critères du
               worker) ; par exemple « gratuits,claude-haiku-5-5 » pour y ajouter Haiku 5.5
  --reference  défaut : CLAUDE_MODEL (appel principal) ou TRI_MODEL (tri), appelé en direct (payant) ;
               « historique » : décision enregistrée en production par le worker (gratuit, appel principal seulement)

Variables : SUPABASE_URL, SUPABASE_SECRET_KEY, OPENROUTER_API_KEY, ANTHROPIC_API_KEY (référence Claude),
HF_TOKEN et EMBED_CACHE (facultatifs), CLAUDE_EFFORT (effort de la référence Claude).

Les histoires actives sont celles d'aujourd'hui : celles nées de ces articles (ou après eux) y figureraient déjà, et
il suffirait au modèle d'y rattacher les articles. Pour chaque fenêtre, les histoires créées par le passage qui l'a
traitée ou après (first_seen ≥ fin de la fenêtre) sont donc retirées du manifeste, et un article qui a créé une histoire en production compte comme « nouvelle
histoire » dans la référence (--histoires-actuelles : ancien comportement). Reste une fuite plus faible : le titre, le
résumé et les évolutions des histoires plus anciennes peuvent avoir été mis à jour depuis, à partir de ces articles.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))
import worker as w  # noqa: E402

ECARTE = "écarté"
NOUVELLE = "nouvelle"


# --------------------------------------------------------------------------- Prompts (lecture seule)

def premieres_vues(http: httpx.Client, ids: list[int]) -> dict[int, dt.datetime]:
    """first_seen de chaque histoire (date d'apparition), lu dans la table threads."""
    out: dict[int, dt.datetime] = {}
    for i in range(0, len(ids), 100):
        r = http.get(f"{os.environ['SUPABASE_URL']}/rest/v1/threads",
                     params={"select": "id,first_seen", "id": f"in.({','.join(map(str, ids[i:i + 100]))})"},
                     headers=w.supabase_headers())
        r.raise_for_status()
        for row in r.json():
            if row.get("first_seen"):
                out[row["id"]] = dt.datetime.fromisoformat(row["first_seen"].replace("Z", "+00:00"))
    return out


def preparer_prompts(http: httpx.Client, n: int, threads: list[dict], known_tags: list[dict],
                     rangement: bool = False, avant: dt.datetime | None = None,
                     premiere_vue: dict[int, dt.datetime] | None = None, econome: bool = False) -> list[dict]:
    """Prompts des N dernières fenêtres déjà traitées par le worker, construits comme dans un passage.
    rangement : ajoute la variante rangée (articles par paquets de proximité, manifeste réduit aux candidates).
    econome : ajoute la variante économe : articles rangés de même, articles isolés à extrait court (ISOLES_CHARS),
    et manifeste complet figé à la première fenêtre puis prolongé d'un journal, comme le worker avec
    MANIFESTE_OPENROUTER=fige : le début des prompts est identique d'une fenêtre à l'autre (cache du fournisseur).
    avant : seulement les fenêtres finies à cette heure (des jobs lancés en parallèle rejouent ainsi les mêmes).
    premiere_vue : si donné, chaque fenêtre ne voit que les histoires qui existaient quand le worker l'a traitée."""
    maintenant = dt.datetime.now(dt.timezone.utc)
    files = w.list_recent_files(http, maintenant)
    previous, _, _ = w.etat_passages(http)
    traites = [f for f in files if (previous is None or f[2] <= previous) and (avant is None or f[2] <= avant)]
    choisis = traites[-n:]
    if not choisis:
        return []
    ignorees = w.sources_ignorees(http)
    prompts = []
    fige: dict = {}   # variante économe : manifeste figé, journal et état, prolongés de fenêtre en fenêtre
    with tempfile.TemporaryDirectory() as tmp:
        for chemin, _, fin in choisis:
            # first_seen = fin de la fenêtre du passage qui a créé l'histoire (souvent plusieurs fichiers) : celles du
            # passage qui a traité ce fichier sont à fin ou après, celles des passages précédents avant fin
            vues = ([t for t in threads if t["id"] not in premiere_vue or premiere_vue[t["id"]] < fin]
                    if premiere_vue is not None else threads)
            manifeste, _ = w.construire_manifeste(vues, known_tags, maintenant)
            rows = w.load_rows([w.download(http, chemin, Path(tmp))])
            articles, _ = w.filtrer_sources(w.group_mirrors(rows), ignorees)
            routing = w.route_articles(articles, vues, {})
            ks = routing["to_claude"]
            if len(ks) > w.MAX_ARTICLES:   # comme le worker : les sondes d'abord
                sondes = [k for k in ks if k in routing["probes"]]
                ks = sorted(sondes + [k for k in ks if k not in routing["probes"]][:w.MAX_ARTICLES - len(sondes)])
            envoyes = [articles[k] for k in ks]
            probe_of = {i: routing["probes"][k] for i, k in enumerate(ks) if k in routing["probes"]}
            a_trier = [articles[k] for k in ks if k not in routing["probes"]]
            prompts.append({
                "fichier": chemin, "fin": fin.isoformat(), "articles": envoyes, "a_trier": a_trier,
                "histoires": {t["id"] for t in vues}, "masquees": len(threads) - len(vues),
                "principal": w.prompt_blocks(manifeste, [], w.articles_texte(envoyes, probe_of), False),
                "tri": w.prompt_tri(a_trier, vues),
            })
            if (rangement or econome) and ks and routing["A"] is not None:   # mêmes articles, rangés comme le worker
                ordre, paquets_k = w.ranger(ks, routing["A"], routing["S"], vues, routing["probes"])
                position = {k: i for i, k in enumerate(ordre)}
                paquets = [{"ids": [position[k] for k in p["ks"]], "candidates": p["candidates"]} for p in paquets_k]
                retenues = {c for p in paquets for c in p["candidates"]}
                envoyes_r = [articles[k] for k in ordre]
                probe_r = {i: routing["probes"][k] for i, k in enumerate(ordre) if k in routing["probes"]}
                manif_r = w.manifeste_reduit(vues, retenues, known_tags, maintenant)
                prompts[-1]["rangé"] = {
                    "articles": envoyes_r, "n_paquets": len(paquets), "n_histoires": len(retenues),
                    "principal": w.prompt_blocks(manif_r["texte"], [],
                                                 w.articles_texte(envoyes_r, probe_r, paquets=paquets), False)}
                if econome:
                    if not fige:
                        texte, etat = w.construire_manifeste(vues, known_tags, maintenant)
                        fige.update(texte=texte, etat=etat, journal=[])
                    else:   # histoires apparues depuis la fenêtre précédente : nouvelle entrée de journal
                        ajout, fige["etat"] = w.journal_depuis(fige["etat"], vues, maintenant)
                        if ajout:
                            fige["journal"].append(ajout)
                    isoles = w.articles_isoles(ordre, paquets_k, articles, routing["S"], routing["probes"])
                    texte_e = w.articles_texte(envoyes_r, probe_r, paquets=paquets, isoles=isoles)
                    prompts[-1]["économe"] = {
                        "articles": envoyes_r, "isoles": [envoyes_r[i]["url"] for i in isoles],
                        "principal": w.prompt_blocks(fige["texte"], list(fige["journal"]), texte_e, True),
                        "car": len(fige["texte"]) + sum(map(len, fige["journal"])) + len(texte_e),
                        "car_rangé": len(manif_r["texte"]) + len(w.articles_texte(envoyes_r, probe_r,
                                                                                  paquets=paquets))}
            w.log(f"Fenêtre {fin:%d/%m %H:%M} UTC : {len(envoyes)} article(s) pour l'appel principal "
                  f"(dont {len(probe_of)} sonde(s)), {len(a_trier)} pour le tri ; "
                  f"{len(threads) - len(vues)} histoire(s) apparue(s) depuis, retirée(s) du manifeste")
    return prompts


def rattachements_enregistres(http: httpx.Client, urls: list[str]) -> dict[str, int]:
    """Histoire de chaque adresse dans thread_articles (décision prise en production)."""
    out: dict[str, int] = {}
    for i in range(0, len(urls), 30):
        liste = ",".join('"' + u.replace("\\", "\\\\").replace('"', '\\"') + '"' for u in urls[i:i + 30])
        r = http.get(f"{os.environ['SUPABASE_URL']}/rest/v1/thread_articles",
                     params={"select": "article_url,thread_id", "article_url": f"in.({liste})"},
                     headers=w.supabase_headers())
        r.raise_for_status()
        for row in r.json():
            out.setdefault(row["article_url"], row["thread_id"])
    return out


def decisions_historiques(http: httpx.Client, articles: list[dict], histoires: set[int]) -> dict[int, object]:
    urls = [m["url"] for a in articles for m in [a] + a["mirrors"]]
    tids = rattachements_enregistres(http, urls)
    out = {}
    for i, a in enumerate(articles):
        tid = next((tids[m["url"]] for m in [a] + a["mirrors"] if m["url"] in tids), None)
        out[i] = tid if tid in histoires else (NOUVELLE if tid else ECARTE)
    return out


# --------------------------------------------------------------------------- Appels

def appeler(modele: str, fournisseur: str, prompt: dict, etape: str) -> dict:
    # comme dans le worker : garde-fous (prudence, preuve) pour les modèles OpenRouter, prompt d'origine pour Claude
    garde_fous = fournisseur == "openrouter"
    system, schema = ((w.system_principal(garde_fous), w.schema_principal(garde_fous)) if etape == "principal"
                      else (w.SYSTEM_TRI, w.SCHEMA_TRI))
    debut = time.monotonic()
    try:
        data, usage = w.ask_llm(system, prompt[etape], schema, etape, fournisseur=fournisseur, modeles=modele)
        return {"ok": True, "data": data, "usage": usage, "latence": time.monotonic() - debut}
    except Exception as e:   # noté dans le rapport, la comparaison continue
        return {"ok": False, "erreur": f"{type(e).__name__} : {str(e)[:300]}", "usage": getattr(e, "usage", {}),
                "latence": time.monotonic() - debut}


def decisions(groups: list[dict], n: int, histoires: set[int]) -> dict[int, object]:
    """Sort de chaque article envoyé : identifiant de l'histoire, NOUVELLE ou ECARTE (premier groupe gagnant,
    comme dans build_groups)."""
    d: dict[int, object] = {}
    for g in groups:
        sid = g["existing_story_id"]
        for i in g["article_ids"]:
            if 0 <= i < n and i not in d:
                d[i] = sid if sid in histoires else NOUVELLE
    return {i: d.get(i, ECARTE) for i in range(n)}


def fournisseur_de(modele: str) -> str:
    """Les modèles Claude (claude-…) passent par l'API Anthropic, avec CLAUDE_EFFORT comme dans le worker."""
    return "anthropic" if modele.startswith("claude-") else "openrouter"


def pct(num: float, den: float) -> str:
    return f"{100 * num / den:.0f} %" if den else "—"


def nom_ligne(modele: str, reference: str) -> str:
    return f"`{modele}` (référence)" if f"`{modele}`" in reference else f"`{modele}`"


# --------------------------------------------------------------------------- Appel principal

def mesurer_principal(modele: str, resultats: list[dict], prompts: list[dict], refs: list[dict | None],
                      histoires: set[int], doublons: dict) -> dict:
    m = {"modele": modele, "n": len(prompts), "ok": 0, "ids": 0, "inconnues": 0, "nouvelles": 0, "rattach": 0,
         "acc_r": [0, 0], "acc_g": [0, 0], "doublons": 0, "latences": [], "extraits": [], "evolutions": [],
         "erreurs": [], "exemples_doublons": [], "relus": 0, "refuses": 0, "refus": [], "relecture_ko": 0,
         "sans_preuve": 0, "tok_in": 0, "tok_out": 0, "tok_cache": 0, "tok_ecrit": 0}
    tous = histoires
    for res, prompt, ref in zip(resultats, prompts, refs):
        histoires = prompt.get("histoires", tous)
        m["latences"].append(res["latence"])
        m["tok_in"] += (res.get("usage") or {}).get("input_tokens") or 0     # comptés même si la réponse est rejetée
        m["tok_out"] += (res.get("usage") or {}).get("output_tokens") or 0
        m["tok_cache"] += (res.get("usage") or {}).get("cache_read_tokens") or 0
        m["tok_ecrit"] += (res.get("usage") or {}).get("cache_write_tokens") or 0
        if not res["ok"]:
            m["erreurs"].append(f"{prompt['fichier'].rsplit('/', 1)[-1]} : {res['erreur']}")
            continue
        m["ok"] += 1
        v = res.get("verif")
        if v and "erreur" in v:
            m["relecture_ko"] += 1
            m["erreurs"].append(f"relecture impossible : {v['erreur']}")
        elif v:
            m["relus"] += v["verif_elements"]
            m["refuses"] += v["verif_rejets"]
            m["sans_preuve"] += v.get("verif_rejets_citation", 0)
            m["refus"] += [f"{r['champ']} « {r['texte'][:160]} » — {r['probleme'][:200]} ({v['verif_modele']})"
                           for r in v["refus"]]
        n = len(prompt["articles"])
        groups = res["data"]["groups"]
        m["ids"] += sum(1 for g in groups for i in g["article_ids"] if not 0 <= i < n)
        m["inconnues"] += sum(1 for g in groups if g["existing_story_id"] not in histoires | {0})
        for g in groups:
            if g["existing_story_id"] == 0 and g["article_ids"]:
                m["nouvelles"] += 1
                sim, proche = doublons.get(id(g), (0.0, ""))
                if sim >= SEUIL_DOUBLON:
                    m["doublons"] += 1
                    m["exemples_doublons"].append(f"« {g['title']} » ≈ « {proche} » ({sim:.2f})")
                if len(m["extraits"]) < 3:
                    m["extraits"].append(f"**{g['title']}** ({g['category']}) — {g['summary'][:260]}")
            elif g["existing_story_id"] in histoires:
                m["rattach"] += 1
                if g["update"] and len(m["evolutions"]) < 2:
                    m["evolutions"].append(f"#{g['existing_story_id']} : {g['update'][:200]}")
        if ref is not None:
            dec = decisions(groups, n, histoires)
            for i, r in ref.items():
                m["acc_g"][1] += 1
                m["acc_g"][0] += dec[i] == r
                if isinstance(r, int):
                    m["acc_r"][1] += 1
                    m["acc_r"][0] += dec[i] == r
    return m


def doublons_probables(groupes: list[dict], threads: list[dict]) -> dict:
    """Pour chaque nouvelle histoire : similarité (embeddings du worker, titre et résumé) avec l'histoire existante
    la plus proche, et son titre. Clé : id() du groupe."""
    if not groupes or not threads:
        return {}
    A = w.embed([f"{g['title']}. {g['summary']}" for g in groupes])
    T = w.embed([f"{t['title']}. {t['summary']}" for t in threads])
    S = A @ T.T
    return {id(g): (float(S[k].max()), threads[int(S[k].argmax())]["title"]) for k, g in enumerate(groupes)}


def cout(m: dict) -> str:
    """Coût de l'appel principal au tarif du catalogue OpenRouter (entrée, lecture et écriture du cache, sortie)."""
    try:
        fiche = {f["id"]: f for f in w.catalogue_openrouter()}.get(m["modele"].split(" · ")[0])
    except Exception:
        fiche = None
    if not fiche:
        return "—"
    prix = fiche.get("pricing") or {}

    def p(cle: str, defaut: str = "prompt") -> float:
        v = prix.get(cle)
        return float(v if v not in (None, "") else prix.get(defaut) or 0)
    total = (m["tok_in"] * p("prompt") + m["tok_cache"] * p("input_cache_read") + m["tok_ecrit"]
             * p("input_cache_write") + m["tok_out"] * p("completion", "completion"))
    return f"{total:.4f} $"


def rapport_principal(mesures: list[dict], reference: str, prompts: list[dict]) -> str:
    n_art = sum(len(p["articles"]) for p in prompts)
    lignes = [
        f"## Appel principal — {len(prompts)} prompt(s), {n_art} article(s) envoyés au total",
        "",
        f"Référence : {reference}. Doublon probable : nouvelle histoire dont le titre et le résumé ressemblent à une "
        f"histoire déjà suivie (similarité ≥ {SEUIL_DOUBLON:.2f}, seuil du rattachement automatique).",
        "",
        "| Modèle | JSON valide | Ids d'articles invalides | Histoires inconnues | Nouvelles / rattachements "
        "| Accord rattachements | Accord global | Doublons probables | Refusés à la relecture | Latence moy. (max) "
        "| Tokens entrée / lus en cache / écrits en cache / sortie | Coût estimé |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in mesures:
        lat = m["latences"]
        relecture = (f"{m['refuses']} / {m['relus']}" + (f" (dont {m['sans_preuve']} sans preuve)" if m["sans_preuve"]
                                                          else "")) if m["relus"] or m["relecture_ko"] else "—"
        lignes.append(
            f"| {nom_ligne(m['modele'], reference)} | {pct(m['ok'], m['n'])} | {m['ids']} | {m['inconnues']} "
            f"| {m['nouvelles']} / {m['rattach']} | {pct(*m['acc_r'])} | {pct(*m['acc_g'])} "
            f"| {m['doublons']} / {m['nouvelles']} | {relecture} "
            f"| {sum(lat) / max(len(lat), 1):.0f} s ({max(lat, default=0):.0f} s) "
            + f"| {m['tok_in']:,} / {m['tok_cache']:,} / {m['tok_ecrit']:,} / {m['tok_out']:,} ".replace(",", " ")
            + f"| {cout(m)} |")
    lignes += ["", "Accord rattachements : part des articles que la référence rattache à une histoire suivie, "
               "rattachés à la même histoire. Accord global : même sort (écarté, nouvelle histoire ou même histoire "
               "suivie) sur tous les articles. Calculés sur les prompts où les deux réponses sont valides. "
               "Refusés à la relecture : textes (nouvelle histoire, nouveau titre, évolution) qu'un autre modèle a "
               "jugés infidèles aux extraits, et que le worker n'aurait donc pas publiés. Tokens : appel principal seul "
               "(sans la relecture), raisonnement compris ; entrée = au plein tarif ; lus et écrits dans le cache du "
               "fournisseur (lecture : 10 % du prix ou moins ; écriture : jusqu'à 125 %). Coût estimé : tarifs du "
               "catalogue OpenRouter."]
    for m in mesures:
        lignes += ["", f"### `{m['modele']}`", ""]
        lignes += [f"- {e}" for e in m["extraits"]] or ["- (aucune nouvelle histoire)"]
        lignes += [f"- évolution {e}" for e in m["evolutions"]]
        lignes += [f"- refusé à la relecture : {e}" for e in m["refus"][:6]]
        lignes += [f"- doublon probable : {e}" for e in m["exemples_doublons"][:3]]
        lignes += [f"- erreur : {e}" for e in m["erreurs"]]
    return "\n".join(lignes)


# --------------------------------------------------------------------------- Pièges (taux de détection des relecteurs)
# Des textes acceptés à la relecture sont faussés exprès (sens inversé, chiffre modifié, nom remplacé), puis soumis,
# mélangés aux originaux, à chaque relecteur : on mesure ce qu'il rattrape et ce qu'il refuse à tort.

INVERSIONS = [("acquitté", "condamné"), ("acquittée", "condamnée"), ("acquittés", "condamnés"), ("hausse", "baisse"),
              ("augmente", "diminue"), ("augmenté", "diminué"), ("adopté", "rejeté"), ("adoptée", "rejetée"),
              ("autorise", "interdit"), ("autorisé", "interdit"), ("autorisée", "interdite"), ("accepte", "refuse"),
              ("accepté", "refusé"), ("gagne", "perd"), ("victoire", "défaite"), ("remporte", "perd"),
              ("ouvre", "ferme"), ("libéré", "incarcéré"), ("suspend", "reprend"), ("confirme", "dément")]
NOM_PROPRE = re.compile(r"\b[A-ZÉÈÀÂÎ][a-zéèêëàâîïôûç'-]{2,}")


def corrompre(texte: str, noms: list[str]) -> tuple[str, str] | None:
    """Version faussée d'un texte, et la nature de la faute ; None si aucune faute simple n'est applicable."""
    for a, b in INVERSIONS:
        for x, y in ((a, b), (b, a)):
            faux = re.sub(rf"\b{x}\b", y, texte, count=1)
            if faux != texte:
                return faux, "sens inversé"
    m = w.NOMBRE.search(texte)
    if m:
        valeur = int(float(re.sub(r"[   ]", "", m.group()).replace(",", ".")))
        return texte[:m.start()] + str(valeur * 2 + 3) + texte[m.end():], "chiffre modifié"
    for m in NOM_PROPRE.finditer(texte):
        if m.start() == 0 or texte[max(0, m.start() - 2):m.start()] in (". ", "? ", "! ", "« ", "— "):
            continue   # début de phrase : pas forcément un nom propre
        autres = [n for n in noms if n != m.group() and n not in texte]
        if autres:
            return texte[:m.start()] + autres[len(m.group()) % len(autres)] + texte[m.end():], "nom remplacé"
    return None


def tester_pieges(acceptes: list[dict], relecteurs: list[str], n: int, pause: float) -> list[dict]:
    """Un même lot de pièges pour chaque relecteur. Une réponse sans un verdict par texte compte comme une erreur
    (comme dans le worker, où elle fait échouer la relecture)."""
    hasard = random.Random(1)   # tirage reproductible
    noms = sorted({m.group() for it in acceptes for m in NOM_PROPRE.finditer(it["texte"]) if m.start() > 0})
    lot = []
    for it in hasard.sample(acceptes, len(acceptes)):
        faux = corrompre(it["texte"], noms)
        if faux and len(lot) < 2 * n:
            lot += [{**it, "_nature": None}, {**it, "texte": faux[0], "_nature": faux[1]}]
    hasard.shuffle(lot)
    resultats = []
    for relecteur in relecteurs:
        res = {"relecteur": relecteur, "pieges": collections.Counter(), "rattrapes": collections.Counter(),
               "originaux": 0, "refus_originaux": 0, "erreur": ""}
        try:
            data, _ = w.ask_llm(w.SYSTEM_VERIF, w.texte_verification(lot), w.SCHEMA_VERIF, "verification",
                                fournisseur="openrouter", modeles=[relecteur],
                                valider=lambda d: w.verifier_verdicts(d, len(lot)))
            verdicts = {v["id"]: v for v in data["verdicts"]}
            for k, it in enumerate(lot):
                refuse = not (verdicts[k]["fidele"] and verdicts[k]["prudent"])
                if it["_nature"]:
                    res["pieges"][it["_nature"]] += 1
                    res["rattrapes"][it["_nature"]] += refuse
                else:
                    res["originaux"] += 1
                    res["refus_originaux"] += refuse
        except Exception as e:   # noté dans le rapport
            res["erreur"] = f"{type(e).__name__} : {str(e)[:200]}"
        resultats.append(res)
        time.sleep(pause)
    return resultats


def rapport_pieges(resultats: list[dict]) -> str:
    natures = ("sens inversé", "chiffre modifié", "nom remplacé")
    lignes = ["## Pièges : ce que chaque relecteur rattrape", "",
              "Textes acceptés à la relecture, faussés exprès puis soumis à chaque relecteur, mélangés aux originaux.",
              "", "| Relecteur | Pièges rattrapés | " + " | ".join(natures) + " | Originaux refusés |",
              "|---|---|---|---|---|---|"]
    for r in resultats:
        if r["erreur"]:
            lignes.append(f"| `{r['relecteur']}` | erreur : {r['erreur']} | | | | |")
            continue
        total, pris = sum(r["pieges"].values()), sum(r["rattrapes"].values())
        lignes.append(f"| `{r['relecteur']}` | {pris} / {total} ({pct(pris, total)}) | "
                      + " | ".join(f"{r['rattrapes'][x]} / {r['pieges'][x]}" for x in natures)
                      + f" | {r['refus_originaux']} / {r['originaux']} |")
    lignes += ["", "Originaux refusés : textes déjà acceptés par un autre relecteur, refusés par celui-ci (sévérité "
               "ou désaccord). Les chiffres modifiés sont aussi signalés au relecteur comme absents des sources."]
    return "\n".join(lignes)


# --------------------------------------------------------------------------- Tri

def mesurer_tri(modele: str, resultats: list[dict], prompts: list[dict], refs: list[set | None]) -> dict:
    m = {"modele": modele, "n": len(prompts), "ok": 0, "ids": 0, "ecartes": 0, "candidats": 0,
         "garde": [0, 0], "ecarte": [0, 0], "latences": [], "risques": [], "erreurs": []}
    for res, prompt, ref in zip(resultats, prompts, refs):
        m["latences"].append(res["latence"])
        if not res["ok"]:
            m["erreurs"].append(f"{prompt['fichier'].rsplit('/', 1)[-1]} : {res['erreur']}")
            continue
        m["ok"] += 1
        n = len(prompt["a_trier"])
        brut = res["data"]["ecarter"]
        m["ids"] += sum(1 for i in brut if not 0 <= i < n)
        ecarter = {i for i in brut if 0 <= i < n}
        m["ecartes"] += len(ecarter)
        m["candidats"] += n
        if ref is not None:
            for i in range(n):
                if i in ref:
                    m["ecarte"][1] += 1
                    m["ecarte"][0] += i in ecarter
                else:
                    m["garde"][1] += 1
                    m["garde"][0] += i not in ecarter
                    if i in ecarter and len(m["risques"]) < 5:
                        a = prompt["a_trier"][i]
                        m["risques"].append(f"{a['domain']} : {a['title_guess'][:90]}")
    return m


def rapport_tri(mesures: list[dict], reference: str, prompts: list[dict]) -> str:
    lignes = [
        f"## Premier tri — {len(prompts)} prompt(s), {sum(len(p['a_trier']) for p in prompts)} article(s) à trier",
        "", f"Référence : {reference}.", "",
        "| Modèle | JSON valide | Ids invalides | Écartés | Garde ce que la référence garde "
        "| Écarte ce que la référence écarte | Latence moy. (max) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in mesures:
        lat = m["latences"]
        lignes.append(
            f"| {nom_ligne(m['modele'], reference)} | {pct(m['ok'], m['n'])} | {m['ids']} | {m['ecartes']} ({pct(m['ecartes'], m['candidats'])}) "
            f"| {pct(*m['garde'])} | {pct(*m['ecarte'])} | {sum(lat) / max(len(lat), 1):.0f} s ({max(lat, default=0):.0f} s) |")
    lignes += ["", "Écarter un article d'actualité est plus grave que d'en laisser passer un : la colonne « garde ce "
               "que la référence garde » compte le plus."]
    for m in mesures:
        if m["risques"] or m["erreurs"]:
            lignes += ["", f"### `{m['modele']}`", ""]
            lignes += [f"- écarté, gardé par la référence : {r}" for r in m["risques"]]
            lignes += [f"- erreur : {e}" for e in m["erreurs"]]
    return "\n".join(lignes)


# --------------------------------------------------------------------------- Main

SEUIL_DOUBLON = w.AUTO_ATTACH


def main() -> int:
    global SEUIL_DOUBLON
    p = argparse.ArgumentParser(description="Compare des modèles sur des prompts réels du worker (lecture seule).")
    p.add_argument("--n", type=int, default=4, help="nombre de fenêtres GDELT rejouées (défaut 4)")
    p.add_argument("--modeles", default="", help="modèles séparés par des virgules : OpenRouter, Claude (claude-…), "
                                                 "ou « gratuits » (défaut : tous les gratuits utilisables)")
    p.add_argument("--reference", default="", help="modèle Claude, « historique » ou « aucun »")
    p.add_argument("--etape", choices=("principal", "tri"), default="principal")
    p.add_argument("--pause", type=float, default=3.5, help="secondes entre deux appels OpenRouter (20 par minute au plus)")
    p.add_argument("--seuil-doublon", type=float, default=w.AUTO_ATTACH)
    p.add_argument("--sortie", help="fichier Markdown du rapport (en plus de la sortie standard)")
    p.add_argument("--brut", help="fichier JSON des réponses brutes")
    p.add_argument("--extrait", type=int, default=700, help="longueur des extraits envoyés (défaut 700, comme le "
                                                             "worker en mode openrouter)")
    p.add_argument("--pieges", type=int, default=12, help="textes piégés soumis à chaque relecteur (0 : aucun)")
    p.add_argument("--variantes", default="brut", help="appel principal : brut, rangé (articles par paquets de "
                                                       "proximité, manifeste réduit, comme la production), économe "
                                                       "(rangé + manifeste figé en cache + articles isolés à extrait "
                                                       "court), séparées par des virgules pour comparer")
    p.add_argument("--isoles", type=int, default=150, help="variante économe : caractères d'extrait des articles "
                                                            "isolés (défaut 150)")
    p.add_argument("--sans-relecture", action="store_true",
                   help="ne pas faire relire les textes de chaque modèle (appel principal)")
    p.add_argument("--relecteurs", default="",
                   help="relecteurs des textes, séparés par des virgules (défaut : modèles de PREFERES_* disponibles)")
    p.add_argument("--pieges-relecteurs", default="",
                   help="relecteurs soumis aux pièges, séparés par des virgules (défaut : les relecteurs)")
    p.add_argument("--histoires-actuelles", action="store_true",
                   help="manifeste d'aujourd'hui pour toutes les fenêtres, y compris les histoires nées de ces articles")
    p.add_argument("--avant", default="", help="heure ISO (UTC) : seulement les fenêtres finies à cette heure, "
                                               "pour que des jobs parallèles rejouent les mêmes")
    args = p.parse_args()
    avant = None
    if args.avant:
        avant = dt.datetime.fromisoformat(args.avant.replace("Z", "+00:00"))
        avant = avant if avant.tzinfo else avant.replace(tzinfo=dt.timezone.utc)
    SEUIL_DOUBLON = args.seuil_doublon
    w.EXTRAIT_CHARS = args.extrait   # extraits longs, comme le worker en mode openrouter

    reference = args.reference or (w.MODEL if args.etape == "principal" else w.TRI_MODEL)
    claude = reference not in ("historique", "aucun")
    if reference == "historique" and args.etape == "tri":
        w.log("La référence « historique » ne vaut que pour l'appel principal (le tri n'est pas enregistré).")
        return 2
    # « gratuits » : tous les modèles gratuits utilisables ; claude-… : modèle Claude, appelé comme dans le worker
    demandes = [m.strip() for m in args.modeles.split(",") if m.strip()] or ["gratuits"]
    candidats = list(dict.fromkeys(x for m in demandes
                                   for x in (sorted(w.modeles_gratuits()) if m == "gratuits" else [m])
                                   if x != reference))
    if not candidats:
        w.log("Aucun modèle candidat.")
        return 2
    via_openrouter = [m for m in candidats if fournisseur_de(m) == "openrouter"]
    manquant = [k for k in ("SUPABASE_URL", "SUPABASE_SECRET_KEY")
                + (("OPENROUTER_API_KEY",) if via_openrouter else ())
                + (("ANTHROPIC_API_KEY",) if claude or len(via_openrouter) < len(candidats) else ())
                if not os.environ.get(k)]
    if manquant:
        w.log(f"Variables manquantes : {', '.join(manquant)}")
        return 2
    for m, raison in w.etat_preferes(via_openrouter).items():
        if raison:
            w.log(f"  ! {m} : {raison} (comparé quand même)")

    http = httpx.Client(timeout=60)
    threads = w.rpc(http, "active_threads_v2", {"hours": w.ACTIVE_HOURS, "lim": w.MAX_THREADS})
    try:
        known_tags = w.rpc(http, "week_topics", {"days": 7, "lim": w.KNOWN_TAGS, "min_threads": 1})
    except RuntimeError:
        known_tags = []
    histoires = {t["id"] for t in threads}
    variantes = [{"range": "rangé", "econome": "économe"}.get(v.strip(), v.strip()) for v in args.variantes.split(",")
                 if v.strip()] if args.etape == "principal" else ["brut"]
    w.ISOLES_CHARS = args.isoles
    premiere_vue = None if args.histoires_actuelles else premieres_vues(http, sorted(histoires))
    prompts = [pr for pr in preparer_prompts(http, args.n, threads, known_tags, rangement="rangé" in variantes,
                                             avant=avant, premiere_vue=premiere_vue, econome="économe" in variantes)
               if pr["articles" if args.etape == "principal" else "a_trier"]]
    if not prompts:
        w.log("Aucun prompt à rejouer (pas de fenêtre déjà traitée avec des articles à envoyer).")
        return 1
    jeux_v = {"brut": prompts}
    for v in ("rangé", "économe"):
        jeux_v[v] = [{**pr, "articles": pr[v]["articles"], "principal": pr[v]["principal"]} for pr in prompts if v in pr]
        if v in variantes and len(jeux_v[v]) != len(prompts):
            w.log(f"Variante {v} incomplète : ignorée.")
            variantes = [x for x in variantes if x != v]
    prompts_r = jeux_v["rangé"]
    w.log(f"{len(prompts)} prompt(s), {len(threads)} histoires actives ; référence {reference} ; "
          f"candidats : {', '.join(candidats)} ; variantes : {', '.join(variantes)}")

    # Référence (prompt brut), puis chaque candidat sur chaque prompt de chaque variante
    jeux: dict[str, tuple[str, list[dict]]] = {}   # clé du rapport → (modèle, prompts)
    if claude:
        jeux[reference] = (reference, prompts)
    for modele in candidats:
        for v in variantes:
            jeux[modele if v == "brut" else f"{modele} · {v}"] = (modele, jeux_v[v])
    reponses: dict[str, list[dict]] = {}
    for cle, (modele, jeu) in jeux.items():
        reponses[cle] = []
        for pr in jeu:
            w.log(f"{cle} ← {pr['fichier'].rsplit('/', 1)[-1]}")
            reponses[cle].append(appeler(modele, fournisseur_de(modele), pr, args.etape))
            if fournisseur_de(modele) == "openrouter":
                time.sleep(args.pause)

    # Relecture, comme dans le worker : les textes de chaque modèle relus par un autre modèle gratuit retenu
    acceptes: list[dict] = []   # textes acceptés, matière des pièges
    relecteurs: list[str] = []
    if args.etape == "principal" and not args.sans_relecture:
        demandes_r = [m.strip() for m in args.relecteurs.split(",") if m.strip()]
        if demandes_r:   # demandés explicitement : relus même si le catalogue les dit inutilisables
            relecteurs = demandes_r
        else:
            etats = w.etat_preferes(list(dict.fromkeys(w.PREFERES_PRINCIPAL + w.PREFERES_TRI)))
            relecteurs = [m for m, raison in etats.items() if raison is None]
        if not relecteurs or not os.environ.get("OPENROUTER_API_KEY"):
            w.log("Relecture impossible : aucun modèle de PREFERES_* disponible ou pas de clé OpenRouter.")
            relecteurs = []
        for cle, rs in reponses.items():
            modele, jeu = jeux[cle]
            for r, pr in zip(rs, jeu):
                if not r["ok"] or not relecteurs:
                    continue
                groupes = w.build_groups(r["data"]["groups"], pr["articles"], pr["histoires"])
                items = w.elements_a_verifier(groupes, threads)
                try:
                    _, stats = w.verifier_textes(
                        groupes, pr["articles"], threads, modele, fournisseur="openrouter",
                        modeles=[m for m in relecteurs if not w._meme_modele(m, modele)] or relecteurs)
                    r["verif"] = stats
                    refuses = {x["texte"] for x in stats["refus"]}
                    acceptes += [it for it in items if it["texte"][:300] not in refuses]
                except Exception as e:   # noté dans le rapport
                    r["verif"] = {"erreur": f"{type(e).__name__} : {str(e)[:200]}"}
                time.sleep(args.pause)

    ref_res = reponses.get(reference)
    if args.etape == "principal":
        # décisions de référence par adresse d'article : valables pour toutes les variantes (articles dans un autre ordre)
        if reference == "historique":
            refs_url = [{pr["articles"][i]["url"]: d for i, d in decisions_historiques(http, pr["articles"], pr["histoires"]).items()}
                        for pr in prompts]
            n_r = sum(isinstance(d, int) for r in refs_url for d in r.values())
            n_e = sum(d == ECARTE for r in refs_url for d in r.values())
            libelle = (f"décisions enregistrées en production ({n_r} article(s) rattaché(s) à une histoire suivie, "
                       f"{n_e} écarté(s), {sum(len(r) for r in refs_url) - n_r - n_e} dans une nouvelle histoire ou une histoire hors manifeste ; "
                       f"{sum(pr['masquees'] for pr in prompts)} histoire(s) apparue(s) depuis retirée(s) des "
                       f"manifestes, en tout)")
        elif claude:
            refs_url = [{pr["articles"][i]["url"]: d for i, d in decisions(r["data"]["groups"], len(pr["articles"]),
                                                                            pr["histoires"]).items()} if r["ok"] else None
                        for r, pr in zip(ref_res, prompts)]
            libelle = f"`{reference}` (appelé en direct)"
        else:
            refs_url, libelle = [None] * len(prompts), "aucune"

        def refs_pour(jeu: list[dict]) -> list[dict | None]:
            return [{i: ru[a["url"]] for i, a in enumerate(pr["articles"]) if a["url"] in ru} if ru is not None else None
                    for pr, ru in zip(jeu, refs_url)]

        # chaque nouvelle histoire comparée aux seules histoires que le modèle voyait pour cette fenêtre
        proches: dict = {}
        for cle, rs in reponses.items():
            for r, pr in zip(rs, jeux[cle][1]):
                if r["ok"]:
                    proches.update(doublons_probables(
                        [g for g in r["data"]["groups"] if g["existing_story_id"] == 0 and g["article_ids"]],
                        [t for t in threads if t["id"] in pr["histoires"]]))
        mesures = [mesurer_principal(cle, rs, jeux[cle][1], refs_pour(jeux[cle][1]), histoires, proches)
                   for cle, rs in reponses.items()]
        rapport = rapport_principal(mesures, libelle, prompts)
        if prompts_r and "rangé" in variantes:
            rapport += (f"\n\nVariante « rangé » : articles rangés en {sum(p['rangé']['n_paquets'] for p in prompts)} "
                        f"paquets en tout ; manifeste réduit à "
                        f"{sum(p['rangé']['n_histoires'] for p in prompts) / len(prompts):.0f} histoires en moyenne "
                        f"(sur {len(threads)}).")
        if "économe" in variantes:
            car_e = sum(p["économe"]["car"] for p in prompts)
            car_r = sum(p["économe"]["car_rangé"] for p in prompts)
            sorts = collections.Counter()
            for pr, ru in zip(prompts, refs_url):
                for u in pr["économe"]["isoles"]:
                    d = (ru or {}).get(u)
                    sorts["sans référence" if d is None else "écartés" if d == ECARTE
                          else "rattachés" if isinstance(d, int) else "nouvelle histoire"] += 1
            nb = lambda x: f"{x:,}".replace(",", " ")
            rapport += (f"\n\nVariante « économe » : prompts de {nb(car_e)} caractères en tout, contre {nb(car_r)} pour "
                        f"« rangé » ({(car_e - car_r) / max(car_r, 1):+.0%} avant cache). Articles isolés envoyés avec "
                        f"{args.isoles} caractères d'extrait : {sum(sorts.values())} ; en production : "
                        + ", ".join(f"{n} {k}" for k, n in sorts.most_common()) + ". Les isolés gardés en production "
                        "(rattachés ou nouvelle histoire) sont ceux qu'un extrait court risque de faire perdre.")
        testes = [m.strip() for m in args.pieges_relecteurs.split(",") if m.strip()] or relecteurs
        if args.pieges and acceptes and testes:
            rapport += "\n\n" + rapport_pieges(tester_pieges(acceptes, testes, args.pieges, args.pause))
    else:
        if claude:
            refs = [{i for i in r["data"]["ecarter"] if isinstance(i, int)} if r["ok"] else None for r in ref_res]
            libelle = f"`{reference}` (appelé en direct)"
        else:
            refs, libelle = [None] * len(prompts), "aucune"
        mesures = [mesurer_tri(m, rs, prompts, refs) for m, rs in reponses.items()]
        rapport = rapport_tri(mesures, libelle, prompts)

    titre = (f"# Comparaison de modèles — {dt.datetime.now(dt.timezone.utc):%d/%m/%Y %H:%M} UTC\n\n"
             f"Fenêtres : {', '.join(pr['fin'][:16].replace('T', ' ') for pr in prompts)} UTC.\n\n")
    print(titre + rapport)
    if args.sortie:
        Path(args.sortie).write_text(titre + rapport + "\n", encoding="utf-8")
    if args.brut:
        Path(args.brut).write_text(json.dumps(
            {"reference": reference, "etape": args.etape,
             # titres dans l'ordre des numéros envoyés au modèle (pour relire ce que chacun a gardé ou écarté)
             "prompts": [{"fichier": pr["fichier"], "fin": pr["fin"], "n_articles": len(pr["articles"]),
                          "articles": [f"{a['domain']} | {a['title_guess']}"
                                       for a in pr["articles" if args.etape == "principal" else "a_trier"]]}
                         for pr in prompts],
             "reponses": reponses},
            ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
