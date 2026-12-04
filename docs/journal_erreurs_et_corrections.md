# Journal des erreurs et des corrections

Pour chaque problème : **symptôme → cause → comment je l'ai trouvée → ce qui a corrigé → état**.
Les problèmes sont classés par étape du projet. « Non résolu » est écrit explicitement quand c'est le cas.

## 1. Outils et environnement

| # | Symptôme | Cause | Diagnostic | Correction | État |
|---|---|---|---|---|---|
| 1 | Mes commandes `pkill -f` / `pgrep -f` se terminaient toutes seules (code 144) | Le motif cherché apparaissait dans ma propre ligne de commande, donc le shell se tuait lui-même | Le code de sortie 144 et le fait que la commande suivante ne s'exécutait jamais | Tuer par numéro de processus, en filtrant sur le premier mot de la ligne avec `awk` (ex. `$2 ~ /venv-giskard2\/bin\/python$/`) | Corrigé |
| 2 | `python: command not found` | Il n'y a que `python3` et le Python du venv | Message d'erreur | Utiliser `python3` ou `.venv/bin/python` | Corrigé |
| 3 | Des fichiers de patch n'étaient pas créés | La commande précédente s'était tuée (cas 1), donc le heredoc n'avait jamais été exécuté | Fichier absent après la commande | Écrire les fichiers dans un appel séparé de la commande risquée | Corrigé |
| 4 | Giskard 2 et Giskard 3 ne s'installent pas ensemble ; conflits `pyarrow`, `numpy`, `datasets` | Giskard 3 est réécrit et n'a plus RAGET ; Giskard 2 impose d'anciennes versions | Messages du résolveur de dépendances pip | Deuxième venv `.venv-giskard2` avec `giskard==2.19.1`, `pyarrow<18`, `datasets<3`, `numpy<2` | Corrigé (documenté dans le README) |

## 2. Étude des juges (DeepEval, Giskard 3, juges locaux)

| # | Symptôme | Cause | Diagnostic | Correction | État |
|---|---|---|---|---|---|
| 5 | Un test sur Spearman échouait (`rho == 1.0`) | Arrondi des flottants | Lecture de l'échec pytest | Comparaison avec tolérance | Corrigé |
| 6 | Ollama a planté au milieu d'un lot de notation, tout était perdu | Modèles 7-9B sur une carte de 4 Go, en partie sur CPU | Journal du lot | Notation reprenable : les lignes déjà notées sont relues, seules les manquantes sont refaites (`resume()`), avec un test unitaire | Corrigé |
| 7 | Giskard 3 refusait `Generator(api_base=...)` et n'avait pas de fournisseur Ollama | API différente de ce que je supposais | Message d'erreur, puis lecture de l'API | Déclarer un fournisseur « ollama » via l'API compatible OpenAI (`/v1`) | Corrigé |
| 8 | `set_default_embedding` n'existait pas | Fonction absente de cette version | Lecture du code source de la bibliothèque | Utiliser `giskard.llm.set_embedding_model("ollama/nomic-embed-text")` | Corrigé |
| 9 | Corrélations de Spearman proches de 0 pour tous les juges | Effet plafond : mes notes de fidélité sont presque toutes à 5 et celles de pertinence toutes à 5 ; certains juges (Giskard, Gemma) donnent une note constante ; Giskard/Qwen rejette les réponses SQL parce que le contexte est un tableau de chiffres | Lecture des distributions de notes | Non corrigé : j'ai documenté la limite (38 questions, un seul annotateur) | **Non résolu** : l'étude n'est pas concluante |
| 10 | Rôles des outils mal attribués | Je donnais à Giskard un rôle de notation de fidélité | Ta correction : DeepEval note la fidélité et la pertinence ; Giskard (RAGET) génère les questions et diagnostique par type et par composant | Mise en place de Giskard 2 / RAGET | Corrigé |

## 3. Mise en place de RAGET

| # | Symptôme | Cause | Diagnostic | Correction | État |
|---|---|---|---|---|---|
| 11 | `KeyError: 'question'` à la génération | Qwen 7B ne produit pas le JSON attendu par Giskard | Trace d'erreur | Changement de générateur : `gpt-oss-120b` sur Groq (ta décision) | Corrigé |
| 12 | Groq : « Request too large » (plus de 8000 tokens par minute) | Des articles allant jusqu'à 69 000 caractères envoyés entiers | Message Groq avec le nombre de tokens, puis taille des fichiers du corpus | Découpage en passages de 1800 caractères, un seul voisin de contexte, `max_tokens=3000`, et pas de nouvelle tentative sur « too large » (attendre ne sert à rien) | Corrigé |
| 13 | Je demandais 4 questions par type et j'en obtenais moins | `num_questions` est un total réparti entre les générateurs, pas un nombre par type | Comptage des questions produites, puis lecture du code | `num_questions = par_type × 6` | Corrigé |
| 14 | Quota journalier de `gpt-oss-120b` épuisé | 200 000 tokens par jour et par modèle | Message 429 de Groq | Juge sur `gpt-oss-20b` (quota séparé) ; `llama-3.3-70b` est inaccessible avec ma clé | Contourné |
| 15 | Le script attendait trop ou plantait sur les 429 | Le délai est donné par Groq dans le message (« try again in 4m50s ») | Lecture des messages | Attente du délai indiqué, avec plafond, et reprise automatique | Corrigé |
| 16 | **Premier rapport faux** : « hors sujet » à 0,0, routeur et base de connaissances à 0,0 | 3 réponses sur 12 étaient des erreurs d'API, notées comme des réponses incorrectes | Relecture des réponses une par une, qui commençaient par « AGENT ERROR » | Réponses reprenables (seules les erreurs sont refaites) ; le rapport exclut les erreurs et affiche « n/12 évaluées » | Corrigé |
| 17 | Même après correction, « rate limit not lifted » | Le quota Groq ne se rétablissait pas | Journal d'attente | Passage de l'agent sur Azure (`gpt-4.1-mini`), fichiers séparés par modèle (`RAGET_TAG`) pour ne rien écraser | Contourné |
| 18 | Impossible de relire un rapport sauvegardé | Giskard recrée la base de connaissances et exige un modèle d'embeddings | `ValueError: No embeddings model set` | Déclarer le modèle d'embeddings avant `RAGReport.load` | Corrigé |

## 4. Erreurs de l'agent mises en évidence par RAGET, et corrections

C'est la partie la plus utile : le diagnostic a trouvé des défauts réels. Les corrections sont dans `app/agent.py`.

| # | Défaut observé | Preuve | Correction | Résultat |
|---|---|---|---|---|
| 19 | L'agent comble les trous avec sa mémoire : prix de l'Euro 2004 donné alors que la base n'a aucun but, et nombre de buts inventé pour une question sans réponse | Réponses de l'agent comparées aux références ; passages et requêtes de la trace | Règle ajoutée au prompt : n'utiliser que ce que les outils ont renvoyé, dire « je n'ai pas trouvé » sinon, ne pas confondre « aucune donnée » avec zéro | Le chiffre cite maintenant sa source (la recherche). Le montant n'est pas vérifié. |
| 20 | Questions à plusieurs parties : réponse partielle sans le dire | Question « double » | Règle : répondre à chaque partie et dire laquelle n'a pas été trouvée | Amélioration non mesurable sur si peu de questions |
| 21 | Requêtes répétées inutilement | Traces d'appels d'outils | Règle : s'arrêter dès qu'on a ce qu'il faut | Non mesuré séparément |
| 22 | **Plantage** `GraphRecursionError` (limite de 15 étapes) sur la question « Metin Tekin » | Réponse « AGENT ERROR » | `ask()` attrape l'exception et renvoie un message propre | Plus de plantage. La réponse reste fausse sur la question large « quels continents ont gagné la Coupe du monde » (48 questions). **Non résolu** |

Avant / après sur 12 questions : complexe 0,5 → 1,0 ; hors sujet 0,0 → 0,5 ; générateur 0,7 → 0,8 ; routeur 0,0 → 0,5. Sur 12 questions et un agent non déterministe, c'est dans le bruit : seule la direction compte.
Sur 48 questions (agent amélioré seulement) : 87,5 % (42/48). Pas de comparaison avant/après sur ce jeu.

## 5. Limites du test lui-même (pas des erreurs de l'agent)

| # | Constat | Conséquence |
|---|---|---|
| 23 | Question « hors sujet » sur Neymar : la réponse vient d'un passage Wikipedia bien récupéré | Le label « hors sujet » est faux, l'agent a raison |
| 24 | Question « hors sujet » sur Taffarel : l'agent dit correctement que la base n'a pas ce match | Le juge attend la formule exacte « impossible de répondre » |
| 25 | Question Ademir : la base de données contient la réponse (2 buts) | Le corpus texte ne la contient pas, mais l'agent a deux sources |
| 26 | L'agent et le juge sont le même modèle (`gpt-4.1-mini`) | Biais possible en faveur de ses propres réponses |
| 27 | Scores par composant (routeur, base de connaissances) fondés sur très peu de questions | À présenter comme des indices, pas des mesures |
| 28 | 3 échecs sur 48 sont des réponses partielles (NASL, Bulgarie 1994, finale 1998) | Complétude non vérifiée détail par détail |

## 6. Passerelle Node.js / TypeScript

| # | Symptôme | Cause | Diagnostic | Correction | État |
|---|---|---|---|---|---|
| 29 | Un test sur le débit renvoyait 500 à la deuxième requête | Le même objet `Response` simulé était réutilisé, et son corps ne peut être lu qu'une fois | Résultat `[200, 500, 429]` au lieu de `[200, 200, 429]` | Le simulateur crée une nouvelle `Response` à chaque appel | Corrigé |
| 30 | Un test « sans clé » passait la clé quand même | Un paramètre par défaut s'applique quand on passe `undefined` | Le test attendait 401 et recevait 500 | Utiliser `null` pour « pas de clé » | Corrigé |
| 31 | La clé configurée dans `gateway/.env` était ignorée | La passerelle ne lisait pas le fichier `.env` | L'avertissement « authentication is disabled » persistait malgré la clé | Scripts `dev` et `start` avec `--env-file-if-exists=.env` | Corrigé |

## 7. Réévaluation des 26 questions avec Azure

| # | Symptôme | Cause | Diagnostic | Correction | État |
|---|---|---|---|---|---|
| 32 | Le rapport indiquait « LLM: azure (qwen2.5:7b) » | `run_eval.py` ne connaissait que Groq et Ollama pour afficher le nom du modèle | Relecture de l'en-tête du rapport | Le nom du modèle suit maintenant le fournisseur (Azure : le déploiement) | Corrigé |
| 33 | Deux passages identiques ont donné 26/26 puis 25/26 | L'agent n'est pas déterministe | Comparaison des deux rapports | Les deux passages sont publiés dans le README, pas le meilleur seul | Documenté |
| 34 | `rag_06` (nombre d'équipes à la CAN 1957) : l'agent répond « quatre » via SQL au lieu de chercher dans les articles | Il choisit SQL pour une question de comptage même quand la réponse est dans le texte | Trace des appels d'outils (`query_database` au lieu de `search_football_knowledge`) | Non corrigé | **Non résolu** |
| 35 | `rag_09` (vainqueur de la CAN 2004) routé vers SQL | Même cause | Trace des appels d'outils | Réponse correcte malgré le mauvais outil | **Non résolu** (sans effet sur la justesse) |

## Ce que j'en retiens, pour l'entretien

1. **Un score n'est pas une mesure tant qu'on n'a pas lu les cas.** Le premier rapport RAGET donnait des zéros qui étaient des erreurs d'API : relire les réponses a évité de les présenter comme des défauts de l'agent.
2. **Le diagnostic a trouvé de vrais défauts** (hallucination de chiffres, plantage sur la limite d'étapes) que ma batterie de 26 questions n'avait pas vus.
3. **Les limites sont écrites** : petits jeux de test, un annotateur, agent et juge identiques, étude des juges non concluante.
