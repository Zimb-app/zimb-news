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

## Fournisseur LLM

Le tri et l'appel principal passent par `ask_llm()` (`worker/worker.py`), qui parle à l'un de deux fournisseurs selon la variable `LLM_PROVIDER` :

- **`anthropic`** (défaut, comportement historique inchangé) : Claude (`CLAUDE_MODEL`, `TRI_MODEL`), cache de prompt, repli serveur sur refus.
- **`openrouter`** : modèles gratuits (`:free`) d'OpenRouter, par l'API compatible OpenAI (`/chat/completions`, sortie `json_schema` stricte, `provider.require_parameters` pour n'utiliser que des fournisseurs qui appliquent le schéma). Pas de cache de prompt : le manifeste et le journal sont envoyés en texte. Ne coûte rien tant que seules des variantes `:free` sont listées (OpenRouter facture le modèle qui a réellement répondu). Limites du compte : 20 requêtes par minute et 1 000 par jour ; le worker en fait environ 2 par passage, soit ~200 par jour.

**Bascule** : variable `LLM_PROVIDER` du dépôt (`openrouter` ou `anthropic`), prise en compte au passage suivant, réversible à tout moment. Repasser à `anthropic` reconstruit le manifeste (cache de prompt).

**Choix des modèles** (mode openrouter) : à chaque passage, le worker lit le catalogue public d'OpenRouter (`GET /api/v1/models`, gardé 1 h en mémoire) et ne retient que les modèles de `PREFERES_PRINCIPAL` (appel principal) et `PREFERES_TRI` (tri), dans leur ordre, qui sont encore :
variante `:free` à prix nul en entrée et en sortie, compatibles avec la sortie structurée (`structured_outputs`), avec un contexte d'au moins 128 000 tokens et sans expiration dans les 7 jours. Jamais un autre modèle gratuit pris au hasard. Les 3 premiers retenus partent ensemble (paramètre `models`) : OpenRouter passe de lui-même au suivant en cas d'erreur. Aucun modèle principal disponible → le job échoue (code ≠ 0) sans rien lire ni écrire ; aucun modèle de tri → le tri passe par les modèles principaux.

**Contrôle des réponses** (mode openrouter) : JSON lisible et conforme au schéma (certains fournisseurs ne le prennent que comme une indication), identifiants d'articles parmi ceux envoyés, `existing_story_id` égal à 0 ou à une histoire connue. Une réponse refusée, tronquée ou fausse est réessayée une fois sans le modèle fautif ; si le second essai échoue aussi, le passage échoue comme une erreur d'API (relevé `runs.status = error`, articles non marqués vus, lot réduit puis sauté après des échecs répétés) : rien n'est publié à partir d'une réponse fausse. Pour le tri, un échec n'écarte simplement rien. Le modèle qui a réellement répondu est noté dans `runs.model` ; `cache_read_tokens` et `cache_write_tokens` valent 0.

**Relecture avant publication** (filet contre les informations fausses ; `VERIFICATION=auto` par défaut, soit active en mode openrouter seulement ; `1` toujours, `0` jamais) : chaque texte destiné au site (titre et résumé d'une nouvelle histoire, nouveau titre, évolution) est relu, avec les extraits de ses articles et la présentation de l'histoire, par un **autre** modèle que celui qui l'a rédigé. Les chiffres absents des extraits lui sont signalés. Un texte jugé infidèle (fait contredit ou inversé, chiffre ou fait absent, hypothèse présentée comme un fait) n'est pas publié : l'évolution ou le nouveau titre est retiré (l'article reste rattaché à son histoire), la nouvelle histoire n'est pas créée. Si la relecture échoue, le passage échoue (rien n'est publié, articles relus au passage suivant). Relevé dans `runs.etapes` : `verif_elements`, `verif_rejets`, `verif_modele`, `verif_refus`. Une requête de plus par passage ; effort `OPENROUTER_EFFORT_VERIF` (défaut `medium`).

**Garde-fous de rédaction** (mêmes conditions que la relecture ; en mode anthropic, prompt et schéma restent ceux d'origine) :
- **Prudence sur les sujets sensibles** (justice, faits divers, violences sexuelles, mineurs, terrorisme, guerres, santé, élections, rumeurs) : présomption d'innocence et stade exact de la procédure, attribution de ce qui n'est pas établi, jamais de rumeur présentée comme un fait, ni mineur ni victime de violences sexuelles nommés, pas de détail macabre. Le relecteur juge aussi la prudence (`prudent`) : un texte exact mais imprudent est refusé.
- **Preuve mot pour mot** : pour chaque texte, le modèle recopie un passage (20 à 200 caractères) de l'extrait qui l'appuie (champ `preuve` du schéma). Le worker vérifie lui-même qu'il figure dans les extraits (typographie normalisée) ; sinon, refus d'office, sans relecture. La preuve n'est pas stockée.
- **Température 0** (`OPENROUTER_TEMPERATURE`, `aucune` = valeur du modèle), envoyée seulement si tous les modèles appelés l'acceptent.
- **Extraits longs** : 700 caractères envoyés à l'appel principal et à la relecture (`EXTRAIT_CHARS`), au lieu de 320. Le tri garde les extraits courts, et seuls 320 caractères sont stockés en base.

**Sources des textes** (`texte_sources`, migration `20261201_sources_textes.sql`, dans les deux modes) : pour chaque texte publié (résumé d'une nouvelle histoire, nouveau titre, évolution), le worker enregistre ses articles sources dans l'ordre d'affichage : l'article qui contient la preuve d'abord, puis les autres articles du groupe, les reprises en dernier, 5 au plus. Les articles rattachés automatiquement ensuite n'en font pas partie. Écriture par `news_sources_textes(payload)` (service_role), lecture publique, par exemple `texte_sources?thread_id=in.(…)&select=thread_id,update_id,champ,rang,article_url,articles(domain,title_guess)&order=rang`. Le site pourra afficher `[1]`, `[2]`… en exposant après chaque texte, chacun relié à son article. Sans la migration, le worker publie les textes sans renvois.

**Embeddings** (`EMBED_PROVIDER=auto` par défaut : OpenRouter si `OPENROUTER_API_KEY` est défini, sinon le modèle local ; `local` ou `openrouter` pour forcer) : `baai/bge-m3` via OpenRouter (`EMBED_MODEL`), environ 0,01 $ par million de tokens, soit environ 0,50 $ par mois. Étalonné sur les rattachements réels (`tools/etalonner_embeddings.py`, workflow `etalonnage-embeddings`) : il retrouve la bonne histoire dans 89 % des cas, contre 82 % pour le modèle local. Avec sa règle (0,69, marge 0,15), 99 % des rattachements automatiques sont justes et 50 % des articles évitent le LLM ; avec le modèle local et la règle 0,65 / 0,10, 97 % sont justes. Les seuils sont propres à chaque modèle (`SEUILS_EMBED` ; réglables par `AUTO_ATTACH`, `AUTO_MARGIN`, `EMPREINTE_SIM`). Si OpenRouter ne répond pas, le passage continue sans rattachement automatique, ni rangement, ni recherche de doublons : tout part au LLM. On ne mélange jamais deux modèles.

**Rangement des articles** (`RANGEMENT=auto` par défaut, mêmes conditions que la relecture ; `1` toujours, `0` jamais) : avant l'appel principal, les articles proches entre eux (embeddings, `PAQUET_SIM`, défaut 0,62) sont présentés par paquets. Chaque paquet porte ses histoires suivies les plus proches (`CANDIDATES_PAQUET`, défaut 6, plus celles de ses sondes), et le manifeste ne garde que ces histoires : neuf à chaque passage, sans journal, et non enregistré. Le modèle confirme ou corrige des regroupements au lieu de tout comparer avec tout, ce qui doit réduire le raisonnement et le prompt. Le rangement reste une suggestion, que le prompt autorise à défaire. Mesure : `compare_models --variantes brut,rangé`.

**Garde-fou anti-doublon** (`DOUBLONS=auto` par défaut, mêmes conditions que la relecture ; `1` toujours, `0` jamais) : avant la relecture, chaque nouvelle histoire proposée est comparée par embeddings aux histoires suivies. Au-delà de `DOUBLON_SIM` (défaut : le seuil de rattachement automatique), ses 3 plus proches sont soumises à un **autre** modèle que l'auteur, qui dit s'il s'agit du même événement (un même thème ne suffit pas ; dans le doute, non). Si oui, les articles sont rattachés à l'histoire existante, sans texte à publier, au lieu de créer un doublon. Si la vérification échoue, rien n'est fusionné et la nouvelle histoire suit la relecture normale. Relevé dans `runs.etapes` : `doublons_candidats`, `doublons_fusionnes`, `doublons_fusions`.

**Comparer avant de choisir** : `tools/compare_models.py` rejoue les dernières fenêtres déjà traitées (prompts construits comme dans le worker, lecture seule, rien n'est écrit en base) sur la référence et chaque candidat, puis donne par modèle : JSON valide, identifiants invalides, nouvelles histoires et rattachements, accord avec la référence, doublons probables (nouvelle histoire très proche d'une histoire suivie, par les embeddings du worker), latence et extraits de résumés. Le plus simple : lancer le workflow **compare-models** (Actions → compare-models → Run workflow) et lire le résumé du job.

```bash
# local (SUPABASE_URL, SUPABASE_SECRET_KEY, OPENROUTER_API_KEY ; ANTHROPIC_API_KEY pour une référence Claude)
python tools/compare_models.py --n 4                              # tous les modèles gratuits utilisables, référence CLAUDE_MODEL
python tools/compare_models.py --reference historique             # référence gratuite : décisions enregistrées en production
python tools/compare_models.py --etape tri --modeles a:free,b:free --reference claude-haiku-5-5
python tools/compare_models.py --reference historique --modeles gratuits,claude-haiku-5-5   # un modèle Claude parmi les candidats
```

La référence « historique » ne coûte rien (décisions déjà enregistrées) ; une référence Claude est appelée en direct, donc facturée. Les histoires actives étant celles du moment, celles nées de ces articles figurent déjà dans le manifeste : rattacher y est plus facile que dans un vrai passage, pour tous les modèles. La comparaison vaut entre modèles.

Puis régler `PREFERES_PRINCIPAL` et `PREFERES_TRI` (identifiants séparés par des virgules, par ordre de préférence). Sans ces variables, le worker utilise les listes par défaut de `worker.py`, établies d'après le catalogue du 01/12/2026 sans comparaison.

**Veille** : le workflow **check-free-models** (chaque lundi, ou à la demande) vérifie que les modèles préférés sont toujours gratuits, compatibles et sans expiration dans les 14 jours ; sinon il ouvre ou met à jour l'issue « Modèles gratuits OpenRouter à revoir », avec la liste des autres modèles gratuits utilisables. L'issue est fermée quand tout est rentré dans l'ordre.

Les extraits envoyés sont des débuts d'articles de presse publics ; les points d'accès gratuits peuvent conserver les prompts.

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
| `ANTHROPIC_API_KEY` | secret | Clé API Claude (mode `anthropic`, et référence de `compare-models`) |
| `LLM_PROVIDER` | variable, facultatif | Défaut `anthropic` ; `openrouter` pour les modèles gratuits (voir « Fournisseur LLM ») |
| `OPENROUTER_API_KEY` | secret | Clé OpenRouter (mode `openrouter` et `compare-models`) |
| `PREFERES_PRINCIPAL` | variable, facultatif | Modèles gratuits de l'appel principal, par ordre de préférence, séparés par des virgules |
| `PREFERES_TRI` | variable, facultatif | Modèles gratuits du premier tri, même format |
| `OPENROUTER_TIMEOUT` | variable, facultatif | Défaut `240` : secondes d'attente par appel OpenRouter |
| `OPENROUTER_EFFORT` | variable, facultatif | Effort de raisonnement demandé aux modèles OpenRouter pour l'appel principal (`low`, `medium`…) ; rien n'est envoyé si vide (défaut) |
| `EMBED_PROVIDER`, `EMBED_MODEL` | variables, facultatives | Embeddings : `auto` (OpenRouter si la clé est là, sinon local), `local` ou `openrouter` ; modèle OpenRouter (défaut `baai/bge-m3`) |
| `AUTO_ATTACH`, `AUTO_MARGIN`, `EMPREINTE_SIM` | variables, facultatives | Seuils des embeddings ; défauts propres au modèle (bge-m3 : 0,69 / 0,15 / 0,53 ; local : 0,65 / 0,10 / 0,45) |
| `RANGEMENT` | variable, facultatif | Défaut `auto` (rangement des articles par paquets et manifeste réduit, en mode openrouter) ; `1` toujours, `0` jamais |
| `PAQUET_SIM`, `CANDIDATES_PAQUET` | variables, facultatives | Défauts `0.62` (ressemblance pour ranger deux articles ensemble) et `6` (histoires candidates par paquet) |
| `DOUBLONS` | variable, facultatif | Défaut `auto` (garde-fou anti-doublon en mode openrouter) ; `1` toujours, `0` jamais |
| `DOUBLON_SIM` | variable, facultatif | Ressemblance (embeddings) à partir de laquelle une nouvelle histoire est soumise à la vérification des doublons ; défaut : `AUTO_ATTACH` |
| `OPENROUTER_TEMPERATURE` | variable, facultatif | Défaut `0` ; `aucune` = température du modèle |
| `EXTRAIT_CHARS` | variable, facultatif | Longueur des extraits envoyés à l'appel principal et à la relecture (défaut 700 en mode openrouter, 320 en mode anthropic ; 320 stockés dans tous les cas) |
| `VERIFICATION` | variable, facultatif | Défaut `auto` (relecture avant publication en mode openrouter) ; `1` toujours, `0` jamais |
| `OPENROUTER_EFFORT_VERIF` | variable, facultatif | Défaut `medium` : effort de raisonnement de la relecture |
| `OPENROUTER_EFFORT_TRI` | variable, facultatif | Défaut `low` : effort de raisonnement du tri. Dans les deux cas, envoyé seulement si tous les modèles appelés l'acceptent |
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
DRY_RUN=1 python worker/worker.py      # lit GDELT et les histoires actives, affiche le prompt, sans appeler le modèle ni écrire en base
                                       # (nécessite SUPABASE_URL et SUPABASE_SECRET_KEY ; avec LLM_PROVIDER=openrouter,
                                       # affiche aussi les modèles gratuits retenus)
python tools/verifier_modeles.py       # état des modèles gratuits préférés (catalogue public, sans clé)
```
