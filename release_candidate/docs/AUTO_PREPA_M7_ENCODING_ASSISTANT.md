# M7 — Assistant d'encodage local

L'assistant utilise uniquement `qwen3.5:9b` via Ollama sur `127.0.0.1:11434`.
`AUTOPREPA_OLLAMA_MODEL` permet de configurer le nom, mais M7 refuse toute valeur
autre que `qwen3.5:9b`. Aucun téléchargement, compte ou clé API n'est requis.
Si Ollama est indisponible, l'analyse et les encodeurs classiques restent utilisables.

## Architecture

- Les profils sont calculés par le moteur Python sur les lignes d'entraînement du
  développement. La réservation du test final est respectée avant ce découpage.
- Le prompt remplace les noms de variables par des identifiants opaques et transmet
  seulement types, effectifs et fréquences agrégées. Ni lignes, ni modalités brutes,
  ni cibles, ni prédictions ne sont envoyées à Ollama.
- Ollama produit des codes de méthodes structurés. Le serveur valide chaque code
  contre les choix disponibles pour la variable et génère lui-même les preuves,
  avantages, limites et risques. Une réponse invalide est refusée.
- Le choix de l'utilisateur configure l'encodeur existant. Seule l'exécution normale
  du pipeline confirme la transformation; l'utilisateur peut aussi rejeter
  explicitement le conseil. Les ajustements restent limités au train
  et aux plis de validation croisée comme dans le protocole existant.

Méthodes conseillées selon applicabilité : `BINARY_MAP`, `ORDINAL`, `ONEHOT`,
`COUNT_ENCODE`, `FREQUENCY_ENCODE`, `BINARY_ENCODE`, `HASH_ENCODE`, `TARGET_ENCODE`.
L'ordre ordinal doit être explicite. L'encodage supervisé exige une cible et le
paramètre correspondant. `LOO_ENCODE` et `MANUAL_MAP` restent disponibles dans le
moteur, mais ne sont pas proposés automatiquement par l'assistant.

Le service expose `GET /api/encoding-assistant/check` et
`POST /api/encoding-assistant/recommend`. L'interface web se trouve dans la
configuration du pipeline; l'interface Tkinter dans l'onglet d'analyse.
Une réponse contenant seulement certaines variables valides est signalée comme
`partial_success` avec un décompte des variables sans proposition. Une méthode
non prise en charge, un identifiant de variable inconnu ou un JSON invalide
produit un échec explicite sans modifier les choix.

## Limites

L'inférence CPU peut prendre près d'une minute. Une demande comporte au plus 5
variables et un délai de 120 secondes. Le modèle n'exécute jamais de transformation.

## Validation locale du 29 novembre 2026

Les résultats ci-dessous concernent le jeu de démonstration de l'arbre source.
Le candidat M6 contient des fichiers de démonstration synthétiques différents;
sa validation réelle du 30 novembre et ses dimensions sont consignées dans
`../M6_RELEASE_VALIDATION.md`.

- `ollama list` a confirmé `qwen3.5:9b` installé localement.
- Une inférence réelle sur les statistiques d'entraînement du dataset
  `data/churn_telecom_demo.csv` a renvoyé `status: success`, `model: qwen3.5:9b`
  et `ONEHOT` pour `contrat`. Le profil portait sur 2 412 lignes de train et
  4 modalités observées. Les valeurs brutes des modalités n'ont pas été envoyées.
- `python tests/integration/validate_m7_real_local.py` a relié ce conseil réel
  au moteur existant : `recommended: ONEHOT`, `applied: ONEHOT`, sortie train
  2 405 × 36 et test 603 × 36. Le runner est reproductible, utilise un dossier
  temporaire local et ne conserve pas les lignes exportées.
- Le dialogue Tkinter réel a été ouvert avec ce dataset; il a affiché ce conseil,
  les preuves et les risques. Après approbation visuelle, il a indiqué que le
  choix était configuré et que l'exécution du pipeline restait à confirmer.
- L'intégration API simulant une réponse Ollama a exécuté l'encodeur existant et
  vérifié le rapport produit. Le test de réservation a exclu une modalité
  uniquement présente dans les lignes finales protégées.
- Régressions : 43 tests Python M7/M4/M5/feature engineering, puis 149 tests
  Python sur les encodeurs existants et M7, puis 57 tests frontend et le build.

Un lancement initial des tests API dans le sandbox a été interrompu après
environ trois minutes sans résultat; le même test a réussi en 19,20 secondes
avec les permissions locales nécessaires aux workers. Un lancement des tests
frontend dans le sandbox a échoué sur `EPERM` lors du renommage de fichiers SSR
temporaires; l'exécution avec ces permissions a réussi.
