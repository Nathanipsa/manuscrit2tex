# Architecture du modèle : image de ligne → LaTeX

Ce document décrit le modèle que tu vas coder dans `m2t/model.py` et `m2t/vocab.py`.
Les signatures sont déjà en place (squelette avec `NotImplementedError`), et
`tests/test_model.py` vérifie chaque étape :

```
venv/bin/python -m unittest tests.test_model -v            # tout (étapes non codées = sautées)
venv/bin/python -m unittest tests.test_model.Etape4 -v     # une seule étape
```

Règle du jeu : pas de `nn.MultiheadAttention`, `nn.Transformer*` ni
`F.scaled_dot_product_attention` dans ton code. Le test de l'étape 4 se sert de
`nn.MultiheadAttention` uniquement comme référence pour comparer.

---

## 1. Le problème et la famille de modèle

On veut $p(y_1, \dots, y_T \mid x)$, où $x$ est une image et $y$ une suite de
tokens LaTeX de longueur variable. On la factorise de façon **autorégressive** :

$$p(y \mid x) = \prod_{t=1}^{T} p(y_t \mid y_{<t}, x)$$

C'est la famille **encodeur-décodeur** (« image captioning », traduction
automatique, Whisper pour l'audio, pix2tex pour les formules) :

- l'**encodeur** transforme l'image en une grille de vecteurs, la **mémoire** ;
- le **décodeur** produit les tokens un par un. Pour choisir le token $t$, il
  regarde les tokens déjà écrits (auto-attention **causale**) et va chercher
  dans la mémoire les zones de l'image utiles à ce moment-là (attention
  **croisée**). C'est ce mécanisme qui lui permet de « lire » une fraction
  numérateur d'abord, puis dénominateur, sans qu'on lui dise où ils sont.

Pourquoi pas CTC (le classique de l'OCR de texte) : CTC suppose que la sortie se
lit de gauche à droite dans le même ordre que l'image. C'est faux pour
`\frac{a}{b}` (a au-dessus de b) ou `x_{i}^{2}` (i et 2 superposés).
L'attention, elle, peut sauter dans l'image.

## 2. Vue d'ensemble

```
image (B,1,H,W)  encre≈1, papier=0, padding à droite = 0
   │
   ▼  CNNEncoder (ResNet maison, §3)               stride total : /16 en hauteur, /8 en largeur
(B,d,h,w)        h = H/16, w = W/8
   │
   ▼  + PositionalEncoding2D (§4)
   ▼  aplatir ligne par ligne → (B, S=h·w, d)      + masque de padding (B,S)
   ▼  2 × EncoderLayer (§6) : chaque case voit toute la ligne
   ▼  LayerNorm
mémoire (B,S,d) ─────────────────────────────────────────┐
                                                         │ attention croisée
tokens précédents (B,T) : [BOS, y1, ..., y_{T-1}]        │
   ▼  Embedding × √d  + PositionalEncoding1D (§4)        │
   ▼  4 × DecoderLayer (§6) ◄────────────────────────────┘
   ▼  LayerNorm, puis Linear(d → V) (poids partagés avec l'Embedding)
logits (B,T,V)  →  softmax  →  p(y_t | y_<t, x)
```

Valeurs par défaut : `d_model = 256`, `n_heads = 8` (32 dimensions par tête),
`d_ff = 1024`, `dropout = 0.1`, hauteur d'image `H = 96`, largeur ≤ 1024.

## 3. Étape 1 : le vocabulaire (`m2t/vocab.py`)

Les lignes sont déjà découpées en tokens par `scripts/normalize_latex.tokenize`.
Le vocabulaire associe un indice à chaque token.

- 4 tokens spéciaux, toujours aux indices 0 à 3 : `<pad>`, `<bos>` (début),
  `<eos>` (fin), `<unk>` (inconnu).
- `itos` : liste indice → token (spéciaux compris). `stoi` : dict token → indice.
- `build` trie par fréquence décroissante, puis par ordre alphabétique pour les
  ex-aequo (un vocabulaire reproductible d'un run à l'autre, sinon un checkpoint
  ne se recharge plus).
- `encode` ajoute BOS au début et EOS à la fin. `decode` fait l'inverse et
  s'arrête au premier EOS.

Indice : `collections.Counter`, et `sorted(..., key=lambda t: (-freq[t], t))`.

## 4. Étape 2 : l'encodeur convolutif (`BasicBlock`, `CNNEncoder`)

### BasicBlock (le bloc de ResNet-18)

```
x ─► conv3x3(stride) ─► BN ─► ReLU ─► conv3x3 ─► BN ─► (+) ─► ReLU ─► y
│                                                       ▲
└──────────── raccourci : identité, ou conv1x1(stride) + BN si la forme change
```

- Les convolutions suivies d'une BatchNorm se passent de biais (`bias=False`) :
  la BN a déjà son propre décalage.
- `padding=1` sur les conv 3x3 pour garder la taille quand stride = 1.
- `stride` est un **tuple** `(sh, sw)` : on réduit la hauteur et la largeur à
  des rythmes différents.

### CNNEncoder

| Partie | Contenu | Canaux | Taille de sortie (H=96, W=512) |
|---|---|---|---|
| tige | conv3x3 stride 1, BN, ReLU | 1 → 32 | 96 × 512 |
| étage 1 | BasicBlock stride (2,2) + BasicBlock | 32 → 64 | 48 × 256 |
| étage 2 | BasicBlock stride (2,2) + BasicBlock | 64 → 128 | 24 × 128 |
| étage 3 | BasicBlock stride (2,2) + BasicBlock | 128 → 256 | 12 × 64 |
| étage 4 | BasicBlock stride **(2,1)** + BasicBlock | 256 → 256 | 6 × 64 |
| projection | conv1x1 (avec biais) | 256 → d_model | 6 × 64 |

Environ 5,3 M de paramètres pour `d_model = 256` (le test accepte 3 à 8 M).

Pourquoi /16 en hauteur mais seulement /8 en largeur : une ligne est très large
et peu haute, et le décodeur a besoin de nombreuses positions horizontales pour
s'y retrouver (environ une colonne de mémoire par caractère). En hauteur, 6
rangées suffisent pour distinguer exposant, ligne de base, indice et les étages
d'une fraction.

## 5. Étape 3 : les encodages positionnels

L'attention est **invariante par permutation** : sans information de position,
la mémoire serait un sac de vecteurs, et le décodeur un sac de tokens. On ajoute
donc à chaque vecteur une signature de sa position.

### 1D (décodeur), pour la position $t$ et le canal $c$ parmi $d$

$$PE(t, 2i) = \sin\!\left(\frac{t}{10000^{2i/d}}\right) \qquad PE(t, 2i+1) = \cos\!\left(\frac{t}{10000^{2i/d}}\right)$$

Canaux pairs en sinus, impairs en cosinus, entrelacés. On précalcule une table
`(max_len, d)` dans `__init__` et on l'enregistre avec
`self.register_buffer("pe", table, persistent=False)` : ce n'est pas un paramètre
(le test vérifie qu'il n'y en a aucun), mais elle suit le modèle sur le GPU avec `.to(device)`.

### 2D (encodeur)

On coupe les $d$ canaux en deux moitiés de $d/2$ : la première reçoit le
codage 1D (en dimension $d/2$) de l'**indice de ligne**, la seconde celui de
l'**indice de colonne**. Le canal 0 au point $(i, j)$ vaut donc $\sin(i)$, et le
canal $d/2$ vaut $\sin(j)$.

Écris une seule fonction `sincos(positions, dim)` qui renvoie la table
`(len(positions), dim)` et sers-t'en pour les deux classes.

## 6. Étape 4 : l'attention multi-têtes, à la main

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

avec $d_k = d / n_{heads}$ et $M$ un masque qui vaut $-\infty$ là où l'attention est
interdite, 0 ailleurs.

Déroulé, avec les formes (B batch, h têtes, $d_k$ = d/h) :

1. `q_proj(query)`, `k_proj(key)`, `v_proj(value)` : trois `nn.Linear(d, d)`.
2. Séparer les têtes : `(B, T, d)` → `(B, T, h, d_k)` → `transpose(1, 2)` →
   `(B, h, T, d_k)`.
3. Scores : `Q @ K.transpose(-2, -1) / sqrt(d_k)` → `(B, h, Tq, Tk)`.
4. Masques, par `masked_fill(..., float("-inf"))` :
   - `key_padding_mask (B, Tk)` : l'étendre en `(B, 1, 1, Tk)` pour qu'il
     s'applique à toutes les têtes et à toutes les requêtes ;
   - `causal` : `torch.triu(torch.ones(Tq, Tk, dtype=torch.bool), diagonal=1)`,
     vrai **au-dessus** de la diagonale (le futur). Pense au `device=`.
5. `softmax` sur la **dernière** dimension (les clés), puis dropout.
6. `@ V` → `(B, h, Tq, d_k)`, rassembler les têtes : `transpose(1, 2)` puis
   `reshape(B, Tq, d)`. Après un `transpose`, `view` échoue : utiliser
   `reshape` (ou `.contiguous().view`).
7. `out_proj`.

Pourquoi diviser par $\sqrt{d_k}$ : le produit scalaire de deux vecteurs
aléatoires de dimension $d_k$ a une variance proportionnelle à $d_k$. Sans
correction, les scores sont grands, le softmax sature sur un seul élément et
les gradients s'annulent.

Pourquoi plusieurs têtes : chaque tête apprend sa propre façon de chercher
(une suit la position horizontale, une autre repère les traits de fraction,
etc.) pour le même coût de calcul qu'une seule grande tête.

## 7. Étape 5 : les couches Transformer (variante pre-LN)

```
EncoderLayer :  x = x + Drop(SelfAttn(LN1(x), masque de padding))
                x = x + Drop(FF(LN2(x)))

DecoderLayer :  x = x + Drop(SelfAttn(LN1(x), causal=True))
                x = x + Drop(CrossAttn(requêtes = LN2(x), clés = valeurs = mémoire, masque de padding mémoire))
                x = x + Drop(FF(LN3(x)))

FeedForward :   Linear(d, d_ff) → GELU → Dropout → Linear(d_ff, d)
```

**Pre-LN** (normaliser avant chaque sous-bloc, et non après comme dans
l'article original) : le chemin résiduel `x + ...` reste une identité pure d'un
bout à l'autre du réseau. L'entraînement est beaucoup plus stable, et on n'a
pas besoin d'un warmup très long. La contrepartie : il faut une `LayerNorm`
finale après la dernière couche (c'est le rôle de `enc_norm` et `dec_norm` au §8).

Dans la cross-attention, les **requêtes** viennent du décodeur (« qu'est-ce que
je cherche ? ») et les **clés/valeurs** de la mémoire (« voici ce que contient
l'image »). C'est la seule communication entre les deux moitiés du modèle.

## 8. Étape 6 : le modèle complet (`Im2Latex`)

### `encode(images, widths)`

1. `CNNEncoder`, puis `PositionalEncoding2D` → `(B, d, h, w)`.
2. Aplatir **ligne par ligne** : `flatten(2).transpose(1, 2)` → `(B, h·w, d)`.
   La case $(r, c)$ devient l'élément $r \cdot w + c$.
3. Masque de padding : la colonne $c$ est du padding si $c \geq \lceil
   \text{width} / 8 \rceil$, pour toutes les rangées. Le construire en
   `(B, h, w)` puis le mettre à plat dans le même ordre que les vecteurs.
4. `n_enc_layers` × `EncoderLayer`, puis `LayerNorm`.

### `decode(tgt_in, memory, memory_pad_mask)`

1. `Embedding(vocab_size, d)` multiplié par $\sqrt{d}$ : sans ce facteur
   l'encodage positionnel (d'amplitude 1) noierait le sens du token. Ce facteur
   suppose des embeddings initialisés petits, ce que PyTorch ne fait pas par défaut
   (N(0, 1) par composante) : il faut les réinitialiser à N(0, 1/d) dans
   `__init__`. Avec le poids partagé du point 4, l'initialisation par défaut fait
   prédire au modèle neuf son propre token d'entrée avec une confiance énorme
   (perte initiale vers 240 au lieu de ln V ≈ 6).
2. `PositionalEncoding1D`, puis dropout.
3. `n_dec_layers` × `DecoderLayer`, puis `LayerNorm`.
4. `Linear(d, vocab_size, bias=False)` dont le poids **est** celui de
   l'embedding (`self.out.weight = self.emb.weight`). C'est le *weight tying* :
   deux fois moins de paramètres pour cette partie, et les tokens qui se
   ressemblent finissent proches dans les deux sens.

Taille attendue avec les valeurs par défaut et 600 tokens : environ 11 M de
paramètres (le test accepte 8 à 16 M). C'est petit : pix2tex en a 25 M, et
TrOCR-base 334 M.

### Entraînement par *teacher forcing* (rappel, la boucle viendra après)

Pour la cible `y = [y1, ..., yT]` :

```
tgt_in  = [BOS, y1, y2, ..., yT]      ce que le décodeur reçoit
tgt_out = [y1,  y2, ..., yT, EOS]     ce qu'il doit prédire, position par position
```

Une seule passe `forward` calcule les T prédictions en parallèle. C'est le
masque causal qui empêche la position $t$ de tricher en regardant $y_t$. La perte
est une entropie croisée avec `ignore_index=PAD`, pour ignorer le remplissage
des séquences courtes.

## 9. Étape 7 : le décodage glouton (`greedy_decode`)

À l'inférence, on n'a plus `y` : on part de `[BOS]`, on prend l'`argmax` du
dernier logit, on l'ajoute à la séquence, et on recommence jusqu'à EOS ou
`max_len`. On encode l'image **une seule fois**, hors de la boucle.

Pour un batch, on continue tant qu'au moins une séquence n'a pas fini, puis on
coupe chaque séquence à son premier EOS. Le *beam search* (garder les k
meilleures séquences au lieu d'une) viendra plus tard. Il gagne en général 1 à
2 points.

**Le test de l'étape 7** fait apprendre par cœur 4 images aléatoires à un petit
modèle, puis vérifie qu'il les relit exactement. Un modèle juste y arrive en
quelques secondes. S'il échoue, ce n'est jamais un manque d'entraînement, c'est
un bug : décalage BOS/EOS, masque inversé, oubli de `model.eval()`, etc.

## 10. Pièges classiques

- **Le sens des masques.** Ici, `True` = ignorer, comme dans PyTorch. Un masque
  inversé ne plante pas : le modèle s'entraîne sur n'importe quoi.
- **Le softmax sur la mauvaise dimension.** C'est sur les clés (`dim=-1`), pas
  sur les requêtes.
- **`view` après `transpose`** : erreur « not contiguous ». Utilise `reshape`.
- **Le masque créé sur le CPU** alors que les scores sont sur le GPU :
  `device=scores.device`.
- **Une ligne de scores entièrement à $-\infty$** donne des NaN. Ça n'arrive pas
  ici, parce qu'une image a toujours au moins une colonne utile et que le masque
  causal laisse toujours la diagonale.
- **Le padding de l'image doit valoir 0**, comme le papier : on inverse les
  niveaux de gris (`1 - img / 255`) pour que l'encre vaille 1.
- **`model.eval()` avant de décoder** : sinon le dropout reste actif et la
  BatchNorm utilise les statistiques du batch.

## 11. La suite (après les 7 étapes)

1. **Données** : rastériser MathWriting, recadrer chaque image sur l'encre,
   redimensionner à la hauteur 96, inverser, regrouper par largeur
   (*bucketing*) pour limiter le padding.
2. **Boucle d'entraînement** : AdamW (lr 3e-4, weight decay 0,01), warmup
   linéaire puis décroissance en cosinus, `torch.autocast` en bf16, gradient
   clipping à 1,0, label smoothing 0,1. Suivi du CER sur la validation.
3. **Benchmarks du §7.2 de la fiche** : batch maximal et débit selon la hauteur
   64/96/128.
4. **Affinage sur ton écriture** en janvier, avec les lots 01 et 02.

## 12. Étape suivante : les augmentations (`m2t/augment.py`)

En janvier, l'affinage se fera sur quelques dizaines de pages de ton écriture.
Sans augmentations, le modèle apprendra ces pages par cœur au lieu d'apprendre
ton écriture. Elles servent aussi dès le pré-entraînement : MathWriting est un
rendu propre de tracés au stylet, avec une épaisseur de trait régulière, alors
qu'un scan a un trait irrégulier, du flou et de la compression.

Le principe : à chaque lecture d'un exemple d'entraînement, on lui applique des
déformations **tirées au hasard**, assez petites pour que la cible LaTeX reste
vraie. Le modèle ne voit jamais deux fois exactement la même image.

### Les contraintes, avant tout le reste

1. **Même forme en sortie qu'en entrée : `(H, W)` inchangés.** Le
   `WidthBucketSampler` construit ses batchs avec les largeurs **de l'index**,
   pas celles des images lues. Une augmentation qui élargit l'image fausse le
   budget de pixels du batch, et une ligne peut dépasser `max_width`.
2. **Aucune encre perdue.** Si un bout de symbole sort du cadre, la cible ne
   correspond plus à l'image : c'est apprendre au modèle à inventer. Or
   `rasterize_mathwriting.py` ne laisse que `MARGIN = 4` px de papier autour de
   l'encre. Une rotation de 3° sur une ligne de 1000 px déplace les bouts de
   26 px en hauteur : elle sort du cadre.
3. **Convention encre = 1, papier = 0, sur des `float32` dans [0, 1].** On
   augmente **après** l'inversion faite dans `LineDataset.__getitem__`. Tout ce
   qui entre par les bords doit valoir 0 (`borderValue=0`), comme le padding de
   `collate`. Une image toute noire (que du papier) doit le rester après
   n'importe quelle augmentation.
4. **Entraînement seulement.** Jamais sur `valid` ni sur le jeu de test figé :
   on veut mesurer le modèle sur de vraies images, pas sur nos déformations.

### Les transformations, dans l'ordre d'application

Chacune s'applique avec une probabilité `p` (de l'ordre de 0,5), sauf indication.

| Transformation | Ce qu'elle imite | Outil OpenCV | Amplitude de départ |
|---|---|---|---|
| affine (rétrécir, tourner, pencher) | ligne pas droite, écriture penchée, taille variable | `cv2.warpAffine` | échelle 0,85 à 1 ; rotation ±3° ; pente ±0,25 |
| élastique | irrégularité de la main | `cv2.remap` | 2 px, champ lissé à σ = 6 px |
| épaisseur du trait | stylo fin ou épais | `cv2.dilate` / `cv2.erode`, noyau 2×2 | dilatation p = 0,3, érosion p = 0,3 |
| flou | mise au point, scan | `cv2.GaussianBlur` | σ de 0,3 à 1 |
| compression JPEG | appli scanner du téléphone | `cv2.imencode` / `cv2.imdecode` | qualité 40 à 90 |

**L'ordre compte.** Géométrie d'abord (elle déplace le trait), puis épaisseur
(elle agit sur le trait déplacé), puis les dégradations de capteur (flou, JPEG),
qui arrivent en dernier dans la vraie vie aussi.

### Affine : une seule matrice, vérifiée sur la boîte d'encre

On compose en **une seule** matrice 2×3 autour du centre de l'image :

$$M = T_{+c} \cdot R(\theta) \cdot \begin{pmatrix} 1 & k \\ 0 & 1 \end{pmatrix} \cdot S(s) \cdot T_{-c}$$

- $S(s)$ avec $s \le 1$ rétrécit légèrement le contenu : c'est ce qui libère la
  place pour tourner et pencher sans sortir du cadre.
- La pente $k$ (cisaillement horizontal) déplace chaque rangée de $k \cdot (y - y_c)$ :
  c'est l'écriture penchée, l'« italique ».
- Composer en une matrice, c'est **une seule interpolation**. Enchaîner trois
  `warpAffine` floute trois fois le trait.

Ensuite, la **vérification** : prends la boîte englobante de l'encre (pixels au-dessus
de 0,05), transforme ses 4 coins par $M$, et regarde s'ils restent dans le cadre.
Si non, retire de nouveaux paramètres (5 essais, par exemple), puis renvoie
l'image intacte. Conséquence voulue : sur une ligne large, les rotations
acceptées sont automatiquement plus petites. C'est la contrainte 2 qui décide,
pas une valeur en degrés fixée à l'avance.

Interpolation `cv2.INTER_LINEAR`, `borderMode=cv2.BORDER_CONSTANT`, `borderValue=0`.

### Élastique : un champ de déplacement lisse

1. Tire deux champs `dx`, `dy` de forme `(H, W)`, uniformes dans [-1, 1].
2. Lisse-les avec `cv2.GaussianBlur` (σ = 6 px). Sans lissage, chaque pixel part
   dans une direction différente : c'est du bruit, pas une déformation du trait.
3. **Remets à l'échelle après le lissage** : le flou écrase l'amplitude (le
   maximum tombe très en dessous de 1). Divise par le maximum de `|dx|, |dy|`,
   puis multiplie par l'amplitude voulue (2 px).
4. `cv2.remap(img, map_x, map_y, ...)` avec `map_x = x + dx`, `map_y = y + dy`
   (grilles de `np.meshgrid`, en `float32`).

Avec 2 px d'amplitude et 4 px de marge, l'encre ne sort pas du cadre.

### Épaisseur du trait

Avec encre = 1, `cv2.dilate` **épaissit** le trait et `cv2.erode` l'**amincit**
(c'est l'inverse sur une image papier = 255 : attention si tu changes l'ordre).
Le trait de MathWriting fait de 1 à 4 px de large : un noyau 3×3 ajoute 2 px,
ce qui double un trait fin. Reste sur 2×2.

Piège : l'érosion peut **effacer** un trait de 1 px. Mesure la somme d'encre
avant et après ; si plus de 40 % ont disparu, garde l'image d'avant.

### Flou et JPEG

- Flou : `cv2.GaussianBlur(img, (0, 0), sigma)`, la taille du noyau se déduit de σ.
- JPEG : passe en `uint8` (`round(img * 255)`), encode avec
  `[cv2.IMWRITE_JPEG_QUALITY, q]`, décode, repasse en `float32 / 255`. Termine
  par `np.clip(img, 0, 1)` : l'interpolation et les artefacts sortent un peu de [0, 1].

### Ce qu'on ne fait pas (encore) : éclairage, ombres, texture du papier

Ces effets rendent le **papier** non nul. Or le padding de `collate` vaut 0 :
le modèle verrait une frontière nette entre le papier gris et le padding. La
bonne réponse dépend de ce que fera le prétraitement des vrais scans
(`crop_scans.py` sort pour l'instant des niveaux de gris bruts, papier = 255).
Si on normalise les lignes réelles (papier ramené à 0 par un étirement de
contraste ou une binarisation douce), ces augmentations deviennent inutiles. À
trancher quand on aura les premiers scans, en janvier.

### Le hasard dans les workers du DataLoader

N'utilise **pas** le générateur global de numpy (`np.random.rand`). Selon la
façon dont les workers démarrent, ils peuvent hériter du même état et produire
**les mêmes augmentations** en parallèle, sans aucune erreur visible. Chaque
fonction reçoit un `rng` (`np.random.Generator`) en argument. Dans le Dataset,
crée-le **paresseusement**, au premier appel dans le worker, à partir de
`torch.initial_seed()`. PyTorch donne une graine différente à chaque worker.

### Interface proposée

```python
def affine(img, rng, scale=(0.85, 1.0), max_deg=3.0, max_slant=0.25, tries=5): ...
def elastic(img, rng, alpha=2.0, sigma=6.0): ...
def stroke(img, rng, p_dilate=0.3, p_erode=0.3, max_loss=0.4): ...
def blur(img, rng, sigma=(0.3, 1.0)): ...
def jpeg(img, rng, quality=(40, 90)): ...

class Augment:
    """Compose les transformations ci-dessus, chacune avec sa probabilité."""
    def __call__(self, img, rng): ...   # (H, W) float32 -> (H, W) float32
```

Branchement : `LineDataset(..., augment=None)`. Si `augment` est donné, on
l'applique dans `__getitem__` entre l'inversion et `torch.from_numpy`. Dans
`train.py`, seul le Dataset d'entraînement le reçoit.

### Ce que les tests vérifieront

- Pour chaque transformation et pour `Augment` : même forme, `float32`, valeurs
  dans [0, 1], sur des largeurs de 64 à 1024 px.
- Une image toute à 0 reste toute à 0.
- Amplitude nulle (`scale=(1, 1)`, `max_deg=0`, `max_slant=0`, `alpha=0`) :
  l'image ressort identique.
- Aucune encre perdue : sur une image dont l'encre respecte la marge de 4 px,
  les rangées et colonnes du bord restent à 0 après `affine` et `elastic`,
  y compris pour une ligne de 1024 px.
- `dilate` augmente la somme d'encre, `erode` la diminue, et un trait de 1 px
  n'est jamais effacé.
- Même graine → même sortie ; deux graines → deux sorties différentes.

Et une vérification à l'œil, indispensable : `python -m m2t.augment` enregistre
une planche de 8 variantes d'une même ligne (une ligne de MathWriting sur le
fixe, un texte tracé avec `cv2.putText` sur le portable). Si tu ne peux plus
lire la formule sur une variante, les amplitudes sont trop fortes.
