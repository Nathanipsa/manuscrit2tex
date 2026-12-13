---
name: start-m2t
description: Reprendre le travail sur manuscrit2tex (manuscrit → .tex, modèle encodeur-décodeur codé par Nathan) en début de session. Recharge la FICHE et les mémoires du projet, relève l'état du dépôt, du code et des données, puis produit un briefing de reprise avec l'ordre du jour. À invoquer via /start-m2t au démarrage d'une conversation.
---

# Reprise de session manuscrit2tex

Ce skill sert à retrouver l'état du projet **sans que Nathan ait à le redire**. Il est
invoqué en début de session, souvent avant qu'il ait précisé sur quoi il veut travailler.

Exécute les trois étapes dans l'ordre, puis rends le briefing. Ne pose aucune question
avant d'avoir produit le briefing.

Phase du projet (mise à jour le 13/12/2026) : le modèle maison (`m2t/model.py`) est codé,
les 7 étapes de `docs/architecture.md` passent leurs tests depuis le 02/12. On est en
**phase 4 de la FICHE** : la boucle d'entraînement sur MathWriting dans `m2t/train.py`, en
5 sous-étapes (A surapprendre un batch, B époques sur tout le jeu, C validation perte/CER/
ExpRate, D warmup + cosinus, bf16, clipping, label smoothing, E checkpoints et reprise).
Les cinq sont faites, et le premier vrai run est fini le 13/12 (10 époques, 67,3 % de
lignes exactes sur 2310 lignes de validation, voir FICHE §8 et §9) ; étape en cours :
`m2t/evaluate.py`, étape 1 sur 4 (FICHE §8, phase 1). En parallèle,
les augmentations `m2t/augment.py` (§12 de `docs/architecture.md`) : spécification et
tests écrits le 04/12, Nathan a commencé `affine`. **Partage des postes** : les
augmentations avancent sur le portable (à l'école), le modèle et l'entraînement sur le
fixe (GPU) ; orienter l'ordre du jour selon le poste détecté. L'affinage sur son écriture (lot01, lot02) est prévu en
janvier. Si ce paragraphe ne correspond plus à `FICHE.md`, c'est la FICHE qui a raison :
corrige ce paragraphe.

---

## Étape 1 : charger le contexte

### 1a. Toujours lire

**Dans le dépôt, AVANT tout le reste :**
- `FICHE.md` en entier : c'est la fiche de passation et la feuille de route. Sections
  utiles : §8 (« À faire », cases cochées avec dates), §9 (journal des résultats), §10
  (questions ouvertes et décisions).
- `docs/architecture.md` §10 (pièges classiques) et §11 (la suite) ; le reste à la demande.

**Mémoires** (`~/.claude/projects/-home-nathan/memory/`). Elles sont **propres à chaque
poste** et ne portent pas les mêmes noms : lire celles qui existent, sauter les autres.
Seul le dépôt (`FICHE.md`, `docs/`, ce skill) est commun aux deux postes.
- portable : `projet-manuscrit-latex.md` (historique, frictions tranchées),
  `feedback-manuscrit2tex-nathan-code.md` (**ne jamais toucher aux `.py`**)
- fixe : `project-manuscrit2tex.md` (historique, environnements)
- `feedback-construire-soi-meme.md` : pas de poids pré-entraînés par défaut
- `feedback-lancer-les-runs.md` : les calculs longs, c'est Nathan qui les lance
- `feedback-style-commentaires.md`
- `feedback-root-cause-not-mask.md`
- `feedback-canari-saillant.md`
- sur le fixe : `venv-cuda-desktop.md` (venv CUDA partagé, piège forkserver/memmap)
- sur le portable : `hardware.md` (pas de GPU)

Les règles de commit sont dans `~/.claude/CLAUDE.md`, déjà chargé.

### 1b. Ne lire que si le sujet du jour le demande

| source | ouvrir si le sujet est |
|---|---|
| `docs/architecture.md` §3 à §9 | une étape précise du modèle (vocab, CNN, PE, attention, couches, `Im2Latex`, glouton) |
| `project-colorisation.md` (mémoire) | débits mesurés sur la RTX 3080, bf16, DataLoader |
| `scripts/make_templates.py`, `crop_scans.py` | gabarits, collecte, scans |
| `scripts/normalize_latex.py` | normalisation, tokenisation, vocabulaire |
| `scripts/rasterize_mathwriting.py`, `m2t/data.py` | données MathWriting, bucketing par largeur |

---

## Étape 2 : relever l'état réel

Les mémoires et la FICHE disent ce qui était vrai **quand elles ont été écrites**. L'état
sur disque fait foi.

**Machine** : lire `/sys/class/dmi/id/product_name` (le hostname ne dit rien).
`Latitude 5420` = **portable**, sinon **fixe**.

| | portable | fixe |
|---|---|---|
| `venv` | dossier local, torch CPU (`requirements-cpu.txt`) : coder et tester seulement | lien vers `~/cours ipsa/ciri/env` (torch 2.12+cu130, RTX 3080) |
| données | aucune | `data/mathwriting/` (`vocab.json`, `train.jsonl`, `synthetic.jsonl`) |
| entraînements, benchmarks | non | oui, lancés par Nathan |

```bash
cd ~/manuscrit2tex && git log --oneline -5 && git status --short && git stash list
grep -n NotImplementedError m2t/*.py
grep -nE '^def |^class |^[A-Z_]+ *=' m2t/train.py
venv/bin/python -m unittest tests.test_model 2>&1 | tail -3
```

- **Aucune commande git qui écrit ou touche le réseau** (fetch, pull, add, commit, push,
  stash) : Nathan fait toute la partie git et a déjà fait son pull. Lecture locale seulement ;
  pour les commits, lui donner les `git add` et le message.
- Dans `train.py`, situer la sous-étape A à E d'après ce qui existe : une fonction de
  validation (C), un scheduler / `torch.autocast` / `clip_grad_norm_` / `label_smoothing` (D),
  `torch.save` (E). Noter les constantes de bridage (`MAX_STEP`, `NUM_EPOCH`) : un
  `MAX_STEP` resté d'un test limite silencieusement l'époque.
  Un `def` trouvé par le grep peut être dans une chaîne `"""..."""` mise de côté
  (c'était le cas d'`evaluate()` le 04/12) : vérifier avant de dire qu'il existe.
- `tests.test_model` est court (17 tests, ~30 s sur le portable, surapprentissage sur
  4 exemples compris) : autorisé. Ne lancer aucun autre calcul.

**Sur le fixe en plus :**
```bash
ls data/mathwriting/ models/ results/ 2>/dev/null
pgrep -af 'm2t.train'; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
```
Un entraînement peut tourner : ne pas le perturber, ne rien lancer sur le GPU.

---

## Étape 3 : produire le briefing

Format court, dans cet ordre. Pas de préambule.

1. **Où on en est** : deux ou trois phrases, tirées de la FICHE.
2. **Ce qui est en cours** : sous-étape de `train.py`, brouillons non commités, stash,
   run en cours, questions ouvertes de la FICHE §10 qui bloquent quelque chose.
3. **État du dépôt** : dernier commit, fichiers modifiés et non suivis, retard sur le
   distant, résultat de `tests.test_model`.
4. **Ordre du jour** : au plus trois pistes, la plus prête en premier (typiquement la
   sous-étape suivante de `train.py`, puis `evaluate.py`, les benchmarks §7.2 sur le fixe,
   l'impression et la collecte du lot01). Préciser lesquelles demandent le fixe.
5. **Urgences / vigilance** : seulement s'il y en a (écart FICHE / disque, retard sur le
   distant, test qui échoue, bug repéré en lisant le code : le signaler avec
   `fichier:ligne`, **sans le corriger**).

Termine par une question ouverte sur ce qu'il veut faire.

---

## Règles permanentes pour toute session manuscrit2tex

**Nathan code, tu relis.** Aucun Edit, sed ou réécriture sur un `.py` du dépôt (`m2t/`,
`scripts/`, `tests/`), même pour un bug d'une ligne, même si un plan approuvé le
mentionne. Pointer `fichier:ligne`, expliquer pourquoi, donner une piste. Les fichiers non
Python (`FICHE.md`, `docs/`, `requirements*.txt`) sont autorisés.

**Pas de code-réponse, même dans le texte.** Dans les docs comme dans le chat : formules,
pièges, noms de fonctions de la bibliothèque, exemples **analogues**, jamais la ligne qui
répond à l'exercice. Les signatures d'interface et les tests restent permis. Exception :
Nathan demande explicitement la bonne version d'un code qu'il a écrit.

**Règle du jeu du modèle.** Pas de `nn.MultiheadAttention`, `nn.Transformer*` ni
`F.scaled_dot_product_attention` dans son code (le test de l'étape 4 s'en sert seulement
comme référence).

**Construire soi-même.** Ne pas proposer de poids pré-entraînés comme solution par défaut.
pix2tex et TrOCR ne servent qu'en comparaison (env séparé `venv-pix2tex/`).

**Calculs longs.** Entraînements, benchmarks, rastérisation : donner la commande, Nathan
lance, sur le fixe. Python 3.14 utilise forkserver : un Dataset ne garde pas de memmap en
attribut, et un script avec `num_workers > 0` a son `if __name__ == "__main__"`.

**Données.** Split par page ou par séance, jamais par ligne. Le jeu de test figé (~5
pages) ne se touche plus une fois constitué.

**FICHE à jour.** C'est la seule mémoire partagée entre le fixe et le portable : ce qui
doit survivre à un changement de poste (état d'un fichier en cours, points de relecture
ouverts, chiffres mesurés) va dans `FICHE.md` ou `docs/`, pas dans les mémoires locales.
En fin de session, cocher les cases avec la date et remplir le journal §9 ; rappeler à
Nathan de commiter (ou au moins pousser un état de travail) avant de changer de poste,
sinon l'autre poste lit l'ancienne version (cas d'`evaluate()` le 04/12). Mettre à jour la
mémoire projet du poste si elle a vieilli, et le paragraphe de phase de ce skill si la
phase a changé.

**Style.** Commencer chaque réponse par `**Nathan,**` en gras. Pas de tirets cadratins.
Commentaires de code courts (une ligne, le quoi et le pourquoi immédiat). Aller à la cause
plutôt que masquer le symptôme.
