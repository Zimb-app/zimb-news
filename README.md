# Zimb News

Les histoires dont la presse francophone parle le plus ces 15 dernières minutes, regroupées et résumées par Claude.
Site : https://news.zimb.app

## Fonctionnement

```
GitHub Actions (toutes les 15 min)                Supabase (Postgres)               news.zimb.app
  worker/worker.py                          ──►   threads / thread_articles   ◄──   site/index.html
  1. derniers fichiers GDELT (Hugging Face)       articles / seen_urls / runs       (GitHub Pages)
  2. articles en français jamais vus              rpc trending(hours, lim)
  3. regroupement des reprises syndiquées         lecture publique seule (RLS)
  4. Claude rattache aux histoires suivies
     ou crée de nouvelles histoires
```

- Source : [openalphalab/gdelt-news](https://huggingface.co/datasets/openalphalab/gdelt-news), texte reconstitué depuis GDELT Web News NGrams 3.0.
- **Histoires persistantes** : chaque passage envoie à Claude les nouveaux articles et les histoires actives des 6 dernières heures. Il rattache les articles aux histoires existantes (et met leur résumé à jour si un fait nouveau apparaît) ou crée de nouvelles histoires.
- **Rien n'est sauté** : chaque passage reprend là où le dernier passage réussi s'est arrêté (`runs.window_end`), par lots de 30 min au plus ; après un retard du cron, une panne ou une erreur, les passages suivants (toutes les 5 min) rattrapent le retard. Au-delà de `RATTRAPAGE_HEURES` (6 h), les fichiers sont jugés trop anciens. Pour relire des fichiers déjà sautés : lancement manuel de `worker-cron` avec `reprendre_depuis` (heure UTC).
- **Pas de double traitement** : les adresses déjà vues (`seen_urls`) ne sont jamais renvoyées à Claude.
- **Extraits allégés** : sans mentions de service (abonnement, temps de lecture) ni bout de phrase initial (le texte reconstitué commence souvent au milieu d'une phrase), soit environ 11 % de caractères en moins ; les adresses datées de plus de 2 mois (pages d'archive recrawlées) sont ignorées ; un slug trop court en fin d'adresse (`…/titre/actualite/61234`) est remplacé par le segment précédent qui ressemble à un titre.
- **Échecs répétés** : après 2 échecs de suite, le lot est réduit à une publication de 15 min ; après 4, il est sauté (`runs.error` : « lot sauté »), pour ne pas repayer indéfiniment les mêmes appels.
- **Relevé par passage** (`runs.etapes`) : nombres d'articles retenus ou écartés à chaque étape (sources ignorées, reprises, tri, envoyés, gardés) et taille en caractères du manifeste, du journal et des articles envoyés.
- **Empreintes** (`news_empreintes`) : l'empreinte du début du texte de chaque article traité est gardée 7 jours avec son résultat (histoire, ou écarté). Le même texte publié plus tard sous une autre adresse (reprise d'agence, autre titre du même groupe) suit l'histoire de sa première version sans repasser par Claude, comme reprise syndiquée (affichée, hors score) ; sous un autre slug, l'article doit en plus ressembler à l'histoire (embeddings ≥ 0,45). Un texte déjà écarté n'est plus jamais renvoyé à Claude, sauf s'il devient très repris : chaque parution est comptée (`n`), et il est réanalysé à 3 parutions puis chaque fois que leur nombre a doublé depuis la dernière analyse (`n_analyse`), avec la mention « même texte déjà paru N fois ». Chez le même média sous un autre slug, un même début de texte est un habillage commun (bandeau, chapô) : l'article est analysé normalement, et deux tels articles ne sont pas regroupés comme reprises. Une empreinte rattachée à deux histoires différentes, ou rattachée puis écartée (bandeau ou chapô commun à plusieurs articles), est marquée ambiguë et n'est plus utilisée.
- **Filtre par source** (`news_sources`) : pour chaque domaine, nombre d'articles dont le sort a été décidé et nombre de ceux gardés dans une histoire (amorcé sur l'historique de `seen_urls`). Un domaine avec au moins `SOURCES_MIN` (30) articles décidés et aucun gardé n'est plus analysé : ses articles sont marqués vus, sauf un sur dix qui suit le circuit normal, pour qu'une source qui change puisse revenir.
- **Premier tri** (`TRI_MODEL`, défaut `claude-haiku-5-5`, environ 20 fois moins cher en entrée que Sonnet 5.5) : avant l'appel principal, Haiku écarte ce qui n'est manifestement pas de l'actualité d'intérêt général (programmes, promotions, recettes, vie locale ordinaire…), avec la consigne de garder dans le doute. Il ne voit ni les sondes ni les textes écartés devenus très repris. Ce qu'il écarte est traité comme un texte écarté par Claude. En cas d'erreur, rien n'est écarté. Consommation dans `runs.tri_input_tokens` / `tri_output_tokens` ; `TRI_MODEL=aucun` pour le désactiver.
- **Manifeste et journal** (`news_manifestes`) : les histoires suivies (jusqu'à 120, avec les sujets de la semaine) sont envoyées à Claude sous forme d'un manifeste figé, suivi d'un journal qui ne s'allonge que de ce qui a changé (nouvelles histoires, nouveau titre, catégorie, sujets, évolutions, repérés par empreintes). Ces octets sont identiques d'un passage à l'autre : ils sont lus dans le cache de prompt (1 h, ~5 % du prix normal) et seuls la nouvelle entrée de journal et les articles sont facturés en plus. Le manifeste est reconstruit au bout de `MANIFESTE_HEURES`, après 40 entrées de journal, si le modèle change, ou si aucun appel n'a eu lieu depuis 55 min (cache expiré). `runs.input_tokens` ne compte plus que la part au plein tarif ; `cache_read_tokens` et `cache_write_tokens` donnent le reste.
- **Classement** (`trending`) : somme, sur les médias ayant écrit leur propre article sur l'histoire ces 3 dernières heures, d'un poids qui va de 1 (article de moins de 30 min) à 0,25 (fin de fenêtre). Les reprises syndiquées sont affichées mais ne comptent pas dans le score.
- Seuls de courts extraits (320 caractères) sont stockés, et ils ne sont pas exposés publiquement.
- **Rien n'est écrasé** : chaque titre et résumé est conservé dans `thread_versions` (trigger sur `threads`). Le site affiche l'historique des versions.
- **Site** : « En ce moment » (rpc `top_stories`, 10 histoires) puis le fil complet de toutes les histoires (rpc `feed`, pagination par curseur, défilement infini). Le rafraîchissement automatique ne touche pas au fil : un bouton signale les histoires mises à jour.
- **Rubriques et sujets** : Claude attribue à chaque histoire une catégorie et 1 à 3 sujets de fond (`threads.tags`, par exemple « droits de douane »), en réutilisant à l'identique les sujets déjà employés dans la semaine, qui lui sont rappelés. « Sujets de la semaine » (rpc `week_topics`) liste les sujets portés par au moins deux histoires sur 7 jours. `top_stories` et `feed` acceptent les filtres facultatifs `cat` et `tag`, repris dans l'adresse du site (`?cat=économie`, `?tag=droits de douane`).
- Migrations SQL récentes : `supabase/migrations/`.
- Deux appels au plus par passage : le premier tri (Haiku), puis l'appel principal avec les nouveaux articles de la fenêtre (jusqu'à 400) qui ne viennent pas d'une source ignorée, ne sont ni des reprises connues par empreinte ni rattachés automatiquement par embeddings, et n'ont pas été écartés par le tri, avec le manifeste et son journal.
- Les tables `stories` / `story_articles`, la vue `latest_stories` et la fonction `trending` (utilisée par `top_stories`) datent des premières versions ; les deux premières ne sont plus alimentées.

## API de veille tech & science (`supabase/functions/news-api`)

Fonction Edge Supabase, protégée par clé (`x-api-key`), page web : `site/sujets.html`.

```
Base : https://tsjehdeifdpdzyzzdhup.supabase.co/functions/v1/news-api

GET  /topics                                 liste des sujets
POST /topics            {name, description?} crée un sujet (Claude génère les requêtes par source)
GET  /topics/:slug/digest?days=1|2|3         synthèse (cache 2 h ; &refresh=1 pour forcer)
POST /topics/:slug/ask  {question, days?}    question libre, réponse sourcée [S1]…
GET  /topics/:slug/sources?days=1|2|3        sources brutes, sans IA (gratuit)
GET  /usage                                  consommation de la clé sur 24 h
```

- Sources : versions GitHub des dépôts du sujet (flux Atom), modèles tendance Hugging Face, blogs de labos (OpenAI, DeepMind, Google Research, Hugging Face, NVIDIA, BAIR), Hugging Face Daily Papers, arXiv (résumé complet), Hacker News (recherche stricte dans les titres).
- Signaux transmis à l'IA et affichés : code publié (★), votes Hugging Face, poids publiés (modèle HF relié à l'article arXiv), version publiée. La synthèse sépare « sorties concrètes » et « avancées de recherche ».
- Clés : seule l'empreinte SHA-256 est stockée (`api_keys`) ; quota d'appels à l'IA par 24 h glissantes (`daily_ai_limit`, 60 par défaut).
- Secrets de la fonction (Supabase → Edge Functions → Secrets) : `ANTHROPIC_API_KEY` (obligatoire), `CLAUDE_MODEL` (défaut `claude-sonnet-5-5`), `CLAUDE_EFFORT` (défaut `low`).
- Créer une clé : générer une chaîne aléatoire `zn_…`, puis `insert into api_keys (name, key_hash) values ('nom', '<sha256 hex de la clé>')`.

```bash
curl -H "x-api-key: $ZN_KEY" ".../news-api/topics/informatique-quantique/digest?days=3"
```

## Configuration (Settings → Secrets and variables → Actions)

| Nom | Type | Rôle |
|---|---|---|
| `SUPABASE_URL` | variable | `https://tsjehdeifdpdzyzzdhup.supabase.co` |
| `SUPABASE_SECRET_KEY` | secret | Clé secrète Supabase (`sb_secret_…`), utilisée uniquement pour écrire |
| `ANTHROPIC_API_KEY` | secret | Clé API Claude |
| `HF_TOKEN` | secret, facultatif | Token Hugging Face (lecture), évite les limites de débit |
| `CLAUDE_MODEL` | variable, facultatif | Défaut `claude-opus-5-5` |
| `CLAUDE_EFFORT` | variable, facultatif | Défaut `medium` (`low` pour réduire le coût) |
| `WINDOW_MINUTES` | variable, facultatif | Défaut `15` : fenêtre du tout premier passage (ensuite, reprise depuis le dernier passage réussi) |
| `RATTRAPAGE_HEURES` | variable, facultatif | Défaut `6` : retard maximal rattrapé |
| `ACTIVE_HOURS` | variable, facultatif | Défaut `6` : ancienneté maximale des histoires proposées au rattachement |
| `MANIFESTE_HEURES` | variable, facultatif | Défaut `6` : durée de vie d'un manifeste avant reconstruction |
| `TRI_MODEL` | variable, facultatif | Défaut `claude-haiku-5-5` : modèle du premier tri (`aucun` pour le désactiver) |
| `SOURCES_MIN` | variable, facultatif | Défaut `30` : articles décidés sans aucun gardé avant d'ignorer une source |

## Tester en local

```bash
pip install -r worker/requirements.txt
DRY_RUN=1 python worker/worker.py      # lit GDELT et les histoires actives, affiche le prompt, sans appeler Claude ni écrire en base
                                       # (nécessite SUPABASE_URL et SUPABASE_SECRET_KEY)
```
