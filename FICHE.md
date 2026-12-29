# Projet : reconnaissance de mon écriture manuscrite → fichiers `.tex`

> Fiche de passation, issue d'une conversation avec Claude (20/11/2026), à reprendre sur le PC fixe avec Claude Code.
> **Pour Claude Code** : lis toute cette fiche avant de commencer. La section « À faire » est la feuille de route. Les benchmarks (section 7) sont à exécuter **sur cette machine**. Coche les cases au fur et à mesure et note les résultats dans la section 9 (« Journal des résultats »).

---

## 1. Objectif

- **Entrée** : photos ou scans de feuilles A4 manuscrites (au départ, uniquement mon écriture). Elles contiennent du texte en français et des formules mathématiques.
- **Sortie** : un fichier `.tex` compilable qui reproduit le contenu.
- **Matériel** : RTX 3080 12 Go, Linux.

---

## 2. Décision d'architecture (et pourquoi)

### 2.1 Pourquoi ni ResNet seul ni U-Net seul

On cherche à modéliser $p(y_1,\dots,y_T \mid x)$ : $x$ est une image et $y$ une suite de tokens LaTeX **de longueur variable**.

- Un **ResNet** de classification fait image → vecteur de taille fixe. Il ne peut pas produire une séquence.
- Un **U-Net** fait image → carte de pixels de même taille. C'est de la segmentation, pas de la transcription.

Il faut donc un **encodeur-décodeur autorégressif** :

$$p(y\mid x)=\prod_{t=1}^{T} p(y_t \mid y_{<t}, x)$$

- **Encodeur visuel** : CNN (ResNet) et/ou ViT. Il produit une grille de vecteurs de caractéristiques, avec un encodage positionnel 2D.
- **Décodeur Transformer** : il génère les tokens un par un, avec une attention croisée sur la sortie de l'encodeur.
- **Entraînement** : entropie croisée en *teacher forcing*. **Inférence** : décodage glouton ou *beam search*.

**→ Le ResNet garde sa place comme backbone de l'encodeur. Le U-Net garde la sienne pour l'étape de mise en page (segmentation des lignes).**

### 2.2 Pipeline retenu (on ne vise pas « page entière → .tex » d'un seul coup)

1. **Prétraitement** de la page : redressement (deskew), correction de perspective si photo, normalisation du contraste ou binarisation.
2. **Mise en page** : segmentation des lignes et classification de chaque ligne en `texte` / `formule centrée` / `mixte`. Outil : U-Net (masques de lignes) ou détecteur de boîtes. **Au départ, on peut s'en passer grâce aux feuilles gabarits (section 3.1).**
3. **Reconnaissance ligne par ligne** : image de ligne → chaîne LaTeX (encodeur-décodeur).
4. **Assemblage** : insertion des lignes dans un gabarit `.tex` (préambule, environnements `equation`, paragraphes), puis **test de compilation**.

### 2.3 Modèles candidats pour l'étape 3

| Option | Description | Intérêt | Lien |
|---|---|---|---|
| **A. pix2tex (LaTeX-OCR)** | Encodeur ViT avec backbone ResNet + décodeur Transformer, ~25M paramètres, entraîné sur ~100k paires image-formule surtout synthétiques (imprimées) | Le plus proche de l'idée de départ, code d'entraînement fourni, tient largement en 12 Go | https://github.com/lukas-blecher/LaTeX-OCR |
| **B. TrOCR** | Encodeur Transformer d'image pré-entraîné + décodeur Transformer de texte. Conçu pour des images d'**une seule ligne**. | Décodeur déjà « modèle de langue ». Il faut adapter le tokenizer aux commandes LaTeX. | https://huggingface.co/microsoft/trocr-base-handwritten — article : https://arxiv.org/abs/2109.10282 |
| C. Modèles spécialisés HMER | CoMER (ECCV 2022), TAMER (AAAI), ICAL | Références de l'état de l'art sur CROHME / HME100K | https://github.com/Green-Wood/CoMER — https://github.com/qingzhenduyu/TAMER — https://arxiv.org/abs/2405.09032 |
| D. VLM affiné (v2 éventuelle) | Ex. Uni-MuMER (affinage multi-tâche d'un modèle vision-langage) | Meilleurs résultats publiés récemment. **Non vérifié** que ça tienne dans 12 Go. | https://arxiv.org/abs/2505.23566 |

**Ordre de grandeur de la difficulté** : CoMER atteint 59,33 / 59,81 / 62,97 % d'ExpRate (formule exacte à 100 %) sur CROHME 2014/2016/2019. Avec un seul scripteur, la tâche est plus facile, mais il faut rester réaliste.

**Choix de départ** : option A (pix2tex) en référence principale, option B (TrOCR) en comparaison. On décide sur benchmark (section 7).

---

## 3. Base de données

### 3.1 Mes propres données (affinage sur mon écriture)

**Principe : partir du LaTeX et écrire à la main, pas l'inverse.** La vérité terrain est alors connue d'avance et je n'ai rien à transcrire.

- **Source du LaTeX** : mes `.tex` existants (rapports, notes de cours sur Overleaf), découpés en lignes.
- **Feuilles gabarits** à imprimer :
  - des **marqueurs ArUco** aux 4 coins, pour corriger la perspective automatiquement ;
  - des **zones de ligne numérotées**, chacune avec le LaTeX à recopier imprimé en petit au-dessus (ou une « dictée » sur une feuille séparée, référencée par un ID) ;
  - un **ID de page** imprimé, idéalement en QR code, pour relier le scan au fichier de vérité terrain.
- Après numérisation, le script détecte les ArUco, redresse la page et découpe chaque zone. On obtient des paires `(image_ligne.png, ligne.tex)` **sans annotation manuelle**.
- **Couvrir les trois types de lignes** : texte français seul, formule seule, **lignes mixtes** (texte + `$...$`). Les lignes mixtes sont le cas le plus important à fournir moi-même, car les jeux publics séparent généralement texte et formules.
- **Acquisition** : scanner à 300 dpi **et** photos au téléphone, si je compte utiliser le téléphone en usage réel. Varier les stylos, l'éclairage et les jours.
- **Découpage train / val / test par page ou par séance d'écriture, jamais par ligne**, pour éviter une fuite de données qui donnerait des scores trop optimistes.
- **Quantité** : pas de chiffre vérifié pour un seul scripteur. On mesure avec une **courbe d'apprentissage** : affiner avec 25 → 50 → 100 → … pages et tracer l'erreur en fonction de la quantité de données. On arrête quand la courbe sature.

### 3.2 Normalisation et tokenisation du LaTeX

- **Forme canonique obligatoire** : `\frac{a}{b}` plutôt que `{a\over b}`, espaces, `\left( \right)`, accolades superflues, `\mathrm` / `\text`, etc. Sinon, le modèle est pénalisé pour des différences invisibles au rendu.
- S'inspirer des règles de normalisation de **MathWriting**, qui fournit une forme normalisée de chaque expression. pix2tex utilise aussi KaTeX (Node.js) pour le prétraitement de son jeu de données.
- **Tokens = commandes LaTeX** (`\int`, `\alpha`, `{`, `}`, `^`, `_`, …) plutôt que des caractères.

### 3.3 Jeux publics pour le pré-entraînement

| Jeu | Contenu | Remarques | Lien |
|---|---|---|---|
| **MathWriting** (Google, 2024) | ~230k formules manuscrites + ~400k synthétiques, avec LaTeX normalisé | Données « online » (tracés au stylet) : il faut les **rastériser** avec le code fourni. Licence **CC BY-NC-SA** (non commerciale). Archive de 2,9 Go. | Article : https://arxiv.org/abs/2404.10690 — données : https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz — code : https://github.com/google-research/google-research/tree/master/mathwriting |
| **HME100K** | 100k images de formules manuscrites, environ 10 000 scripteurs, surtout prises à l'appareil photo | Proche de photos réelles. Vérifier les conditions d'accès. | https://arxiv.org/abs/2203.01601 — https://ai.100tal.com/dataset |
| **CROHME** 2014/2016/2019 | Benchmark de référence en HMER | Petit, utile surtout pour comparer | (via les dépôts CoMER / TAMER) |
| **RIMES** (lignes, 2011) | ~12k lignes de lettres manuscrites **en français** | Pour la partie texte. Licence MIT sur la version Hugging Face. | https://huggingface.co/datasets/Teklia/RIMES-2011-line — complet : https://zenodo.org/records/10812725 |
| IAM | Lignes manuscrites en anglais, 300 dpi | Optionnel (anglais) | — |

### 3.4 Augmentations

Petites rotations et cisaillement, déformations élastiques, flou, variation de l'épaisseur du trait (érosion/dilatation), texture de papier, bruit JPEG, ombres et gradients d'éclairage (pour les photos).

La version retenue pour le pré-entraînement (affine, élastique, épaisseur, flou, JPEG) et ses contraintes sont dans `docs/architecture.md` §12.

---

## 4. Stratégie d'entraînement

1. **Pré-entraînement** (ou reprise d'un checkpoint) sur MathWriting rastérisé + HME100K (+ RIMES pour le texte).
2. **Affinage** sur mes lignes (section 3.1), avec un taux d'apprentissage réduit. Éventuellement, geler d'abord l'encodeur.
3. Comparer l'affinage complet et un affinage partiel (LoRA / dégel progressif) si on passe sur TrOCR.

---

## 5. Contraintes matérielles (RTX 3080 12 Go)

- Lignes redimensionnées à une **hauteur fixe** (tester 64, 96 et 128 px), largeur variable.
- **Batchs regroupés par largeur** (bucketing) pour limiter le padding.
- **Précision mixte bf16** : l'architecture Ampere la supporte, à confirmer par benchmark (section 7).
- **Accumulation de gradient** si le batch tenant en mémoire est trop petit.
- pix2tex (~25M paramètres) tient largement. Pour TrOCR-base, la taille de batch maximale est **à mesurer**, non garantie.

---

## 6. Métriques

- **CER / TER** : distance d'édition au niveau des caractères et des tokens LaTeX.
- **ExpRate** : pourcentage de lignes exactement justes (après normalisation).
- **Taux de compilation** du `.tex` produit (`latexmk` / `pdflatex` sans erreur).
- (Bonus) **Comparaison des rendus** : rendre la vérité terrain et la prédiction en image et les comparer, car deux LaTeX différents peuvent donner le même rendu.

---

## 7. Benchmarks à exécuter sur le PC fixe (pour Claude Code)

### 7.1 Environnement
- [x] `nvidia-smi` : RTX 3080, driver 615.78, 12 288 Mio (≈1 Go pris au repos).
- [x] Environnement : `venv` → `cours ipsa/ciri/env` (torch 2.12+cu130). Env pix2tex séparé : à créer.
- [x] `cuda.is_available()` True, `is_bf16_supported()` True, RTX 3080.
- [x] `pdflatex`, `latexmk` et `node` présents.
- [x] Portable (27/11) : `venv/` local en CPU via `requirements-cpu.txt`, pour coder et lancer les tests seulement.

### 7.2 Débit et mémoire
- [ ] Pour pix2tex et TrOCR-base : **taille de batch maximale** avant OOM, en fp32, fp16 et bf16, pour des hauteurs de ligne de 64, 96 et 128 px.
- [ ] **Débit d'entraînement** (échantillons/s) et **latence d'inférence** (ms/ligne, glouton et beam=5).
- [ ] Noter les résultats dans un tableau (section 9).

### 7.3 Références sans entraînement (zero-shot)
- [ ] Préparer un **petit jeu de test personnel** : ~5 pages écrites à la main, découpées en lignes avec leur vérité terrain.
- [ ] pix2tex pré-entraîné (sans affinage) sur mes lignes de formules : CER, ExpRate.
- [ ] TrOCR-base-handwritten (sans affinage) sur mes lignes de texte français : CER (attendu médiocre, car entraîné sur de l'anglais).
- [ ] Ces chiffres servent de **référence plancher** pour juger l'apport de l'affinage.

### 7.4 Courbe d'apprentissage (après collecte)
- [ ] Affiner le meilleur candidat avec 25 / 50 / 100 pages (même jeu de test figé).
- [ ] Tracer CER et ExpRate en fonction du nombre de pages, et décider s'il faut collecter plus.

---

## 8. À faire (feuille de route)

### Phase 0 : mise en place
- [x] Créer le dépôt du projet (`~/manuscrit2tex`, 20/11) (arborescence proposée : `data/`, `templates/`, `scripts/`, `models/`, `configs/`, `notebooks/`, `results/`).
- [ ] Exécuter les benchmarks d'environnement (section 7.1).

### Phase 1 : outillage des données
- [x] **Script `make_templates.py`** (20/11, lot01 généré : 25 pages, 218 cadres) : prend des `.tex`, extrait et découpe les lignes, puis génère des PDF de feuilles gabarits (ArUco aux coins, ID de page / QR code, zones de ligne numérotées, LaTeX de référence) et un fichier `manifest.json` (ID de page → liste des lignes LaTeX).
- [x] **Script `crop_scans.py`** (20/11, validé sur photos simulées : erreur ≤ 0,2 mm ; reste à essayer sur un vrai scan téléphone) : détection des ArUco (OpenCV), correction de perspective, découpe des zones, lecture de l'ID de page, écriture des paires `(png, tex)`.
- [x] **Module `normalize_latex.py`** (20/11, `scripts/`, 7 tests dont un de compilation pdflatex ; option `display=True` pour la sortie) : forme canonique + tokenizer LaTeX, avec des tests unitaires sur des cas pièges (`\frac` / `\over`, espaces, `\left`/`\right`, `\text{}` français avec accents).
- [ ] Script d'évaluation `evaluate.py` : CER, TER, ExpRate et taux de compilation.
  - **En cours (13/12 au soir), `m2t/evaluate.py`**, lancé par `venv/bin/python -m m2t.evaluate --ckpt models/20261213_135330/best.pt` (fixe seulement : checkpoint et données hors de git). Quatre étapes :
    1. Recharger `best.pt` et retrouver le score du run sur les mêmes 30 batchs (`shuffle=True, seed=42`) : ExpRate 0,6727, perte 0,1989, TER 0,0595. **Écrite, relue, jamais lancée avec succès ; trois corrections à faire** : `:31` les hyperparamètres sont un dictionnaire à déballer en arguments nommés ; `:32` `ckpt["model"]` est déjà le `state_dict`, il n'y a plus de fichier à charger ; `:36` la boucle répète 30 fois la même évaluation, un seul appel suffit (`evaluate` parcourt déjà les batchs). Imports inutilisés à retirer.
    2. Toute la validation (15 000 lignes environ) : la limite de 30 batchs est lue dans `evaluate()` de `m2t/train.py`. C'est cette fonction qui doit recevoir un paramètre, avec `MAX_STEP_VAL` comme valeur par défaut, et non le `main` d'`evaluate.py`. Passer alors le sampler en `shuffle=False`, pour un ordre fixe.
    3. Confusions : remonter la matrice d'`edit_distance` de la dernière case à (0, 0) pour classer chaque erreur (confusion, token en trop, oubli), puis compter les couples (référence, prédiction) avec `collections.Counter`. Contrôle : la somme des trois vaut la distance, ligne par ligne. Attention aux bords, un indice -1 ne plante pas.
    4. Lignes ratées : les indices produits par le sampler, mis bout à bout, sont dans l'ordre de `preds` et donnent l'image par `val_dataset.files`.

### Phase 2 : collecte
- [ ] Imprimer et remplir un premier lot (~25 pages). **Prêts (20/11)** : `lot01` (rapport de stage : 110 texte, 97 mixtes, 11 formules) et `lot02` (4 rapports de maths dans `data/sources/` : 65 texte, 63 mixtes, 69 formules). Il reste ~320 formules inutilisées dans ces sources pour les lots suivants. Ajouté le 22/11 : `cours_ecg2.tex` (cours de maths ECG2 : 590 texte, 491 mixtes, 139 formules candidates).
  - **En cours (27/12, portable)** : lot01 imprimé, p001 à p005 remplies, scannées (Adobe Scan, environ 320 dpi) et découpées : 40 lignes sur 40, cibles vérifiées. Scans d'origine dans `data/scans/lot01/pNNN.pdf`, découpes dans `data/lines/lot01/` : hors de git, donc **seulement sur le portable, à copier sur le fixe**. `gabarits.pdf` se refait avec `make_templates.py --rebuild-pdf --batch lot01`.
  - Consignes d'écriture : commencer à 5 mm du bord gauche, ne pas oublier la ponctuation finale, feuille bien à plat, un seul scan par page. Une bavure se garde si la ligne reste lisible ; une ligne qui ne correspond plus à sa cible s'écarte.
  - **Deux réglages à faire dans `scripts/crop_scans.py`, puis tout redécouper** (`crop_scans.py data/scans/lot01/*.pdf --debug`) : `INSET_MM` (`:32`, 1,2 mm) rogne le début des lignes collées au bord, surtout p003 cadres 2, 4 et 5 ; le seuil RANSAC (`:96`, 3 px = 0,25 mm) rejette de bons coins. Sur un scan de feuille mal aplatie, l'écart max passe de 4,09 mm à 0,63 mm avec un seuil de 12 px (1 mm), mais des traits de cadre restent dans les découpes : ce scan-là est à refaire.
- [ ] Mettre de côté ~5 pages comme **jeu de test figé**, qu'on ne touche plus jamais. **Décidé le 28/12 : lot01 p021 à p025 (aucune formule centrée) et lot02 p021, p022, p025 (4 formules chacune)**, soit 67 lignes : 31 texte, 24 mixtes, 12 formules. À écrire un autre jour que le reste. Ces pages ne servent ni à l'entraînement, ni à la validation, ni au choix des réglages.
- [ ] Varier stylos, scanner et téléphone.

### Phase 3 : pré-entraînement
- [x] Télécharger MathWriting et le rastériser (21/11, `scripts/rasterize_mathwriting.py`, notre propre rendu plutôt que le code officiel : lit le .tgz en flux, cibles = `label` brut passé dans notre normaliseur, 649 196 lignes de 96 px, 0 rejet). Licence CC BY-NC-SA : usage personnel OK. Vocabulaire train + synthetic : 321 tokens ; 7,2 % des images dépassent 1024 px de large.
- [ ] Télécharger RIMES-2011-line (Hugging Face). À mélanger avec MathWriting dans une 2e phase de pré-entraînement, avant l'affinage : MathWriting seul n'a que des formules centrées, le modèle y apprend que toute ligne commence par `\[` (voir §10, format des cibles). Mélange et non RIMES seul, pour ne pas oublier les formules.
- [ ] Voir les conditions d'accès à HME100K.
- [ ] Unifier tous les jeux dans le même format et la même normalisation LaTeX.

### Phase 4 : modèles
- [x] Coder le modèle maison étape par étape : `docs/architecture.md`, squelette `m2t/`, tests `tests/test_model.py` (Nathan code, Claude relit). Étapes 1 et 2 le 22/11, 3 le 23/11, 4 et 5 le 26/11, 6 et 7 le 02/12 : les 7 étapes passent, dont le surapprentissage sur 4 exemples.
- [x] Boucle d'entraînement sur MathWriting (§11 de `docs/architecture.md`), codée par Nathan dans `m2t/train.py`, en 5 étapes : A surapprendre un batch, B époques sur tout le jeu, C validation (perte, CER, ExpRate), D warmup + cosinus, bf16, clipping, label smoothing, E checkpoints. A et B faites le 03/12, C et D le 06/12, E le 13/12.
  - C (06/12) : `evaluate(loader, model, vocab, criterion)` rend ExpRate, perte de validation, TER, et les paires prédiction / référence (4 affichées). Validation sur 30 batchs tirés une fois (`shuffle=True, seed=42`) : `valid` (15 674 lignes) tient dans un seul paquet du sampler, donc les batchs pris sont un tirage uniforme des 238, sans biais de largeur, et le même à chaque époque.
  - **TER > 1 au premier essai (1,21), expliqué, code vérifié juste** : la distance d'une ligne est au plus `max(len(pred), len(ref))`, donc TER > 1 impose des prédictions plus longues que leur référence. Ce sont des boucles sans EOS jusqu'à `max_len=200` ; `greedy_decode` et `vocab.decode` coupent bien au premier EOS. Une seule ligne qui boucle fait décoder 200 pas à tout son batch, d'où une validation aussi longue que les 300 steps d'entraînement.
  - Pistes retenues pour la suite : compter les prédictions qui atteignent `max_len` (indicateur que le modèle apprend à s'arrêter) ; borner `max_len` d'après les références du batch, ou ne décoder en glouton que toutes les N époques en gardant la perte de validation à chaque époque ; Détail non bloquant : la perte de validation moyenne les batchs à poids égal alors qu'ils n'ont pas le même nombre de tokens.
  - D (06/12), validée pièce par pièce sur l'essai de 300 steps à graine fixe (`torch.manual_seed(42)`) : label smoothing 0,1 à l'entraînement et critère sans lissage pour `evaluate` ; clipping à 1,0 avec la norme affichée (9,9 au step 0, puis 0,6 à 1,4) ; autocast bf16 autour du forward et de la perte (entraînement et `evaluate`, `enabled` seulement sous CUDA), mêmes pertes qu'en fp32 à 1 % près ; `LambdaLR` maison, warmup linéaire sur 5 % de T puis demi-cosinus, `math.cos` et non `np.cos` (un `numpy.float64` dans le lr fait échouer `torch.load` en `weights_only`, vérifié).
  - Sauvegarde (06/12) : un `.pt` horodaté en fin de run dans `models/`, avec `state_dict` du modèle, de l'optimiseur et du scheduler, `last_epoch` (époques terminées), `global_step`, et `model.hyperparams` (rempli dans `Im2Latex.__init__`, pour reconstruire avec `Im2Latex(**...)`). Rechargement validé le 06/12 : `torch.load` en `weights_only`, `Im2Latex(**hyperparams)` puis `load_state_dict` (toutes les clés), et le glouton sur le 1er batch de validation redonne token pour token les 4 prédictions du log. Le `state_dict` de `LambdaLR` ne contient pas la fonction (`lr_lambdas: [None]`) : pour reprendre, il faut redéfinir `_scheduleRate` avec les mêmes W et T, lus dans le checkpoint (elle peut rester dans `main`). Reste pour E, voir ci-dessous.
  - E (12 et 13/12) : `last.pt` à chaque époque, `best.pt` quand la perte de validation baisse, écriture `.tmp` puis renommage, un dossier par run (`models/<date_heure>/`). Reprise par `--resume models/<dossier>/last.pt` : `total_step` et `warmup` sont lus dans le checkpoint, et `NUM_EPOCH` doit être le même qu'au lancement (sinon erreur). Testée le 13/12 en coupant à la 2e époque : lr identique au run coupé, mêmes batchs, pertes voisines (l'état aléatoire du dropout n'est pas sauvegardé).
  - **Premier vrai run fini le 13/12** : 10 époques, budget 16384 px, bf16, lr 3e-4, warmup 5 %, 3 h 18 (environ 20 min par époque). Modèle à garder : `models/20261213_135330/best.pt` (9e époque, `epoch : 8` dans le log), log `train_20261213_1353.log`. Les deux sont hors de git, donc présents seulement sur le fixe. Résultats en §9.
  - Lancement : `venv/bin/python -u -m m2t.train 2>&1 | tee train_<date>.log`. Réglages du vrai run : `NUM_EPOCH = 10`, `MAX_STEP = math.inf`, `MAX_STEP_VAL = 30` (2310 lignes de `valid`, soit ±2 points sur l'ExpRate).
  - Rangement : les 6 `.pt` du 06/12 à la racine de `models/`, le dossier d'essai `20261213_133921` et le dossier vide `20261213_134914` peuvent être supprimés.
  - **Prochaine étape : `evaluate.py`** (phase 1), sur toute la validation, avec les confusions de symboles les plus fréquentes (`:` lu `\cdot`, majuscules et minuscules semblables). Ensuite, les augmentations et RIMES.
- [ ] Augmentations `m2t/augment.py` (spécification §12 de `docs/architecture.md`, tests `tests/test_augment.py`, écrits sur le portable le 04/12). Nathan a commencé `affine` le 04/12 ; les autres transformations et `Augment` sont des squelettes.
- [ ] Benchmarks zero-shot (section 7.3).
- [ ] Affiner pix2tex sur mes données (avec ou sans pré-entraînement intermédiaire sur MathWriting).
- [ ] Affiner TrOCR avec un tokenizer étendu aux commandes LaTeX.
- [ ] Comparer sur le jeu de test figé, puis choisir.

### Phase 5 : pipeline complet
- [ ] Segmentation des lignes sur une page libre, **sans gabarit** (U-Net ou détecteur). Il faudra annoter quelques pages libres.
- [ ] Classification des lignes (texte / formule centrée / mixte).
- [ ] Assemblage en `.tex` et test de compilation automatique.
- [ ] Script final `page2tex.py image.jpg -o sortie.tex`.

---

## 9. Journal des résultats (à remplir par Claude Code)

| Date | Expérience | Modèle | Données | CER | ExpRate | Compil. % | Notes |
|---|---|---|---|---|---|---|---|
| 13/12 | **Premier vrai run**, 10 époques (129 588 steps, 3 h 18), validation 30 batchs (2310 lignes) | Im2Latex maison, AdamW 3e-4, bf16, sans augmentations | MathWriting train + synthetic | TER 5,95 % | 67,3 % | | `best.pt` = 9e époque, val 0,199. ExpRate par époque : 48,5 / 55,1 / 60,5 / 61,9 / 63,8 / 65,6 / 66,9 / 67,3 / 67,3 / 67,1 : plateau depuis la 7e. Perte train 0,934 pour un plancher d'environ 0,90 dû au label smoothing |
| 06/12 | Essai étape D complète (lissage, clipping, bf16, warmup 15 + cosinus), 300 batchs | Im2Latex maison, AdamW 3e-4 | MathWriting train + synthetic | TER 0,76 | 0 | | perte train moyenne 3,48, val 2,45 (sans lissage) ; plus haut qu'avec lr constant (3,33 / 2,35), normal sur 300 steps ; lr vérifié contre la formule |
| 06/12 | Essai étape C, 300 batchs, validation 30 batchs tirés (seed 42) | Im2Latex maison, AdamW 3e-4 | MathWriting train + synthetic | TER 1,21 | 0 | | perte train moyenne 2,94, val 2,34 ; prédictions = a priori de langage (`\[ f(x) = ... \]` quelle que soit l'image), normal à 2,3 % d'époque ; TER > 1 dû aux boucles sans EOS (§8) |
| 03/12 | Essai boucle, étape C, 300 batchs | Im2Latex maison, AdamW 3e-4 | MathWriting train + synthetic | | 0 | | perte train moyenne 2,92, val 2,06 (dropout coupé en éval, normal) |
| 03/12 | Surapprentissage d'un batch (étape A) | Im2Latex maison | 12 lignes | | 9 à 12/12 en 300 steps selon la graine, 11-12/12 en 600 | | |

**Benchmarks matériels**

| Modèle | Hauteur ligne | Précision | Batch max | Échantillons/s (train) | ms/ligne (inférence) |
|---|---|---|---|---|---|
| Im2Latex maison (06/12) | 96 | fp32 | budget 16384 px : pic 5,53 Go ; 32768 : OOM | 269 (157 ms/step) | |
| Im2Latex maison (06/12) | 96 | bf16 | budget 16384 px : pic 3,50 Go | 430 (98 ms/step) | |
| Im2Latex maison (06/12) | 96 | bf16 | budget 32768 px : pic 6,89 Go | 519 (187 ms/step) | |

Mesure du 06/12 : 100 steps chronométrés après 10 de chauffe, mêmes batchs (sampler époque 0), step complet de `train.py` (label smoothing, clipping), `max_memory_allocated`. Le pic ne couvre que les 110 premiers batchs : les lignes à beaucoup de tokens peuvent le dépasser sur une époque entière. Époque complète (580 742 lignes) : environ 36 min en fp32 à 16384, 22 min en bf16 à 16384, 19 min en bf16 à 32768.

**Chiffres du chargement (03/12, fixe)** : train + synthetic = 580 742 lignes gardées, 45 136 de plus de 1024 px écartées, 17 s de chargement, largeur moyenne 358 px. Batchs par époque : 26 242 (budget 8192 px), 12 958 (16384), 6 516 (32768). VRAM vue à 11,3 Go en fp32 à 16384, mais c'est la mémoire **réservée** : mesurer `max_memory_allocated` après l'étape D (bf16), et le débit au même moment.

**Init de l'embedding (03/12)** : perte initiale de 240 au lieu de ln 321 ≈ 5,8, car `nn.Embedding` part en N(0, 1) et, avec le poids partagé en sortie, le modèle neuf prédit son token d'entrée (logit ≈ |e|² ≈ 256). Corrigé par une init à `std = d_model ** -0.5` (perte initiale ≈ 10,7), documenté dans `docs/architecture.md` (decode, point 1).

---

## 10. Questions ouvertes / à trancher

**Décidé le 20/11 :** modèle écrit par moi (encodeur + décodeur maison), mais partir d'une base générale est permis : jeux publics **et** poids pré-entraînés en point de départ ou en comparaison. pix2tex tourne dans un env séparé `venv-pix2tex/` (Python 3.14 seul sur la machine, ses dépendances sont anciennes). Notre code utilise `venv` → `cours ipsa/ciri/env` (torch 2.12+cu130, OpenCV 5.0).

- ~~Usage final : scanner ou photo au téléphone ?~~ **Tranché le 20/11 : appli scanner du téléphone.** Ces applis recadrent, redressent et filtrent déjà la page : garder un réglage de filtre fixe (couleur ou N&B, toujours le même) pour la collecte et l'usage réel, et laisser les ArUco à l'intérieur des marges pour qu'un recadrage automatique ne les coupe pas.
- ~~Retirer l'enveloppe `\[ \]` des cibles MathWriting ?~~ **Tranché le 06/12 : on la garde.** La cible est une ligne de `.tex` : texte nu, mixte avec `$...$`, formule centrée en `\[...\]`, comme dans les manifestes des lots. Le normaliseur en a besoin (`split_segments` lirait une étiquette sans délimiteur comme du texte, `scripts/rasterize_mathwriting.py:85`), et le premier token prédit porte le type de ligne, ce qui pourra servir à la classification de la phase 5. Le risque est le déséquilibre des données, traité en mélangeant RIMES (phase 3).
- Les notes s'écrivent en maths ordinaires (barres de fraction, etc.), jamais en code LaTeX : les gabarits impriment la ligne rendue, la vérité terrain est dans `manifest.json`. Recopier le texte mot pour mot, sans abréviations personnelles ; si les vraies notes en utilisent beaucoup, prévoir un lot à part avec ses conventions.
- Gabarit de sortie `.tex` : quel préambule et quels packages (`amsmath`, `amssymb`, `babel` en français…) ?
- Faut-il gérer les schémas et figures sur les feuilles ? Probablement hors périmètre en v1 : on les détecte et on les remplace par un `% TODO figure`.
- Licence non commerciale de MathWriting : OK pour un usage personnel, à revoir si le projet est diffusé.

---

## Sources

- MathWriting : https://arxiv.org/abs/2404.10690
- HME100K / SAN : https://arxiv.org/abs/2203.01601
- CoMER : https://arxiv.org/abs/2207.04410
- TAMER : https://ojs.aaai.org/index.php/AAAI/article/view/33190
- ICAL : https://arxiv.org/abs/2405.09032
- Uni-MuMER : https://arxiv.org/abs/2505.23566
- pix2tex : https://github.com/lukas-blecher/LaTeX-OCR
- Description de pix2tex (ResNet + Transformer, ~25M paramètres, ~100k paires) : https://arxiv.org/abs/2408.04015
- TrOCR : https://arxiv.org/abs/2109.10282 — https://huggingface.co/docs/transformers/model_doc/trocr
- RIMES : https://huggingface.co/datasets/Teklia/RIMES-2011-line — https://zenodo.org/records/10812725
