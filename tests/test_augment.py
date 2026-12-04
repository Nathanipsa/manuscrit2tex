"""Tests des augmentations, d'après le §12 de docs/architecture.md.

Une fonction pas encore codée (NotImplementedError, ou corps `...` qui renvoie None)
est sautée, pas en échec.
  venv/bin/python -m unittest tests.test_augment -v
  venv/bin/python -m unittest tests.test_augment.Affine -v
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m2t import augment as A  # noqa: E402

H = 96
MARGIN = 4  # celle de scripts/rasterize_mathwriting.py
WIDTHS = (64, 256, 1024)


def run(fn, *args, **kwargs):
    try:
        out = fn(*args, **kwargs)
    except NotImplementedError:
        raise unittest.SkipTest(f"{fn.__qualname__} pas encore codée") from None
    if out is None:
        raise unittest.SkipTest(f"{fn.__qualname__} ne renvoie rien (pas encore codée ?)")
    return out


def line(w, seed=0, thickness=2, bars=True):
    """Fausse ligne : traits au hasard, encre = 1, en respectant la marge de 4 px.

    bars=True ajoute une barre verticale à chaque bout, sur toute la hauteur
    utile : c'est le pire cas pour la rotation, l'encre touche la marge partout.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((H, w), np.float32)
    lo, hi = MARGIN + thickness, H - 1 - MARGIN - thickness
    for _ in range(max(3, w // 20)):
        pts = np.stack([rng.integers(MARGIN + thickness, w - MARGIN - thickness, 4),
                        rng.integers(lo, hi, 4)], axis=1).astype(np.int32)
        cv2.polylines(img, [pts], False, 1.0, thickness, cv2.LINE_AA)
    if bars:
        img[MARGIN:H - MARGIN, MARGIN] = 1.0
        img[MARGIN:H - MARGIN, w - 1 - MARGIN] = 1.0
    return img


def border(img):
    return np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])


class Commun:
    """Vérifications valables pour toute transformation. Sous-classes : définir apply."""

    def apply(self, img, rng):
        raise NotImplementedError

    def test_forme_type_bornes(self):
        for w in WIDTHS:
            for seed in range(3):
                img = line(w, seed)
                out = run(self.apply, img, np.random.default_rng(seed))
                self.assertEqual(out.shape, (H, w))
                self.assertEqual(out.dtype, np.float32, "repasser en float32 (np.float64 par défaut ?)")
                self.assertGreaterEqual(out.min(), 0.0)
                # 1e-5 : un flou en float32 dépasse 1 d'un arrondi, sans conséquence.
                self.assertLessEqual(out.max(), 1.0 + 1e-5, "np.clip(img, 0, 1) manquant ?")

    def test_papier_reste_papier(self):
        # Une ligne vide doit rester vide : c'est la convention du padding de collate.
        # Tolérance de 2/255 : le JPEG peut rendre 1/255 sur un fond uni.
        img = np.zeros((H, 256), np.float32)
        out = run(self.apply, img, np.random.default_rng(0))
        self.assertLessEqual(np.abs(out).max(), 2 / 255)

    def test_entree_intacte(self):
        img = line(256)
        copie = img.copy()
        run(self.apply, img, np.random.default_rng(0))
        np.testing.assert_array_equal(img, copie, "l'image reçue a été modifiée sur place")

    def test_meme_graine(self):
        img = line(256)
        a = run(self.apply, img, np.random.default_rng(7))
        b = run(self.apply, img, np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)

    def test_rng_global_intouche(self):
        np.random.seed(123)
        avant = np.random.get_state()[1].copy()
        run(self.apply, line(256), np.random.default_rng(0))
        np.testing.assert_array_equal(np.random.get_state()[1], avant,
                                      "utilise le rng reçu, pas np.random.*")


class Affine(Commun, unittest.TestCase):
    def apply(self, img, rng):
        return A.affine(img, rng)

    def test_identite(self):
        img = line(256)
        out = run(A.affine, img, np.random.default_rng(0), scale=(1.0, 1.0), max_deg=0.0, max_slant=0.0)
        np.testing.assert_allclose(out, img, atol=1e-6)

    def test_transforme_vraiment(self):
        # Sur une ligne de 256 px, les tirages ne doivent pas tous être refusés.
        img = line(256, bars=False)
        changes = sum(not np.allclose(run(A.affine, img, np.random.default_rng(s)), img)
                      for s in range(5))
        self.assertGreater(changes, 0, "toujours l'image intacte : vérification des coins trop stricte ?")

    def test_deux_graines(self):
        img = line(256, bars=False)
        a = run(A.affine, img, np.random.default_rng(1))
        b = run(A.affine, img, np.random.default_rng(2))
        self.assertFalse(np.array_equal(a, b))

    def test_aucune_encre_perdue(self):
        # Barres collées à la marge, rotation forte : sur 1024 px, presque tout est refusé,
        # et ce qui passe doit laisser le bord vide.
        for w in WIDTHS:
            for seed in range(10):
                out = run(A.affine, line(w, seed), np.random.default_rng(seed), max_deg=5.0)
                self.assertLess(border(out).max(), 0.05,
                                f"encre sur le bord (W={w}, graine {seed}) : coins mal vérifiés ?")

    def test_encre_conservee(self):
        # Rétrécir d'un facteur s divise l'aire d'encre par s² ; sans échelle, rotation
        # et pente conservent l'aire. La somme ne doit pas s'effondrer (encre coupée).
        img = line(256, bars=False)
        for seed in range(5):
            out = run(A.affine, img, np.random.default_rng(seed), scale=(1.0, 1.0))
            self.assertAlmostEqual(out.sum() / img.sum(), 1.0, delta=0.1)


class Elastic(Commun, unittest.TestCase):
    def apply(self, img, rng):
        return A.elastic(img, rng)

    def test_identite(self):
        img = line(256)
        out = run(A.elastic, img, np.random.default_rng(0), alpha=0.0)
        np.testing.assert_allclose(out, img, atol=1e-6)

    def test_deforme_vraiment(self):
        # Avec 2 px d'amplitude, l'écart moyen est d'environ 0,05 ; sans la remise à
        # l'échelle après le lissage, le déplacement tombe à 0,3 px et l'écart à 0,006.
        img = line(256, bars=False)
        out = run(A.elastic, img, np.random.default_rng(0))
        self.assertGreater(np.abs(out - img).mean(), 0.02, "amplitude écrasée par le lissage ?")

    def test_aucune_encre_perdue(self):
        for w in WIDTHS:
            out = run(A.elastic, line(w), np.random.default_rng(w))
            self.assertLess(border(out).max(), 0.05)


class Stroke(Commun, unittest.TestCase):
    def apply(self, img, rng):
        return A.stroke(img, rng, p_dilate=0.5, p_erode=0.5)

    def test_dilater_epaissit(self):
        img = line(256, thickness=2, bars=False)
        out = run(A.stroke, img, np.random.default_rng(0), p_dilate=1.0, p_erode=0.0)
        self.assertGreater(out.sum(), img.sum() * 1.1)

    def test_eroder_amincit(self):
        img = line(256, thickness=4, bars=False)
        out = run(A.stroke, img, np.random.default_rng(0), p_dilate=0.0, p_erode=1.0)
        self.assertLess(out.sum(), img.sum())

    def test_trait_fin_jamais_efface(self):
        # Trait de 1 px : l'érosion l'efface presque, la garde max_loss doit garder l'original.
        img = np.zeros((H, 256), np.float32)
        img[H // 2, 20:236] = 1.0
        img[20:76, 128] = 1.0
        out = run(A.stroke, img, np.random.default_rng(0), p_dilate=0.0, p_erode=1.0)
        self.assertGreaterEqual(out.sum(), 0.6 * img.sum() - 1e-3)

    def test_rien(self):
        img = line(256)
        out = run(A.stroke, img, np.random.default_rng(0), p_dilate=0.0, p_erode=0.0)
        np.testing.assert_array_equal(out, img)


class Blur(Commun, unittest.TestCase):
    def apply(self, img, rng):
        return A.blur(img, rng)

    def test_conserve_l_encre(self):
        # Un noyau gaussien est normalisé : la quantité d'encre ne change pas (loin des bords).
        img = line(256, bars=False)
        out = run(A.blur, img, np.random.default_rng(0))
        self.assertAlmostEqual(out.sum() / img.sum(), 1.0, delta=0.02)

    def test_floute(self):
        # Trait de 1 px : le flou étale l'encre, le maximum baisse.
        img = np.zeros((H, 256), np.float32)
        img[H // 2, 20:236] = 1.0
        out = run(A.blur, img, np.random.default_rng(0), sigma=(1.0, 1.0))
        self.assertLess(out.max(), img.max())


class Jpeg(Commun, unittest.TestCase):
    def apply(self, img, rng):
        return A.jpeg(img, rng)

    def test_proche_de_l_original(self):
        img = line(256, bars=False)
        out = run(A.jpeg, img, np.random.default_rng(0), quality=(90, 90))
        self.assertLess(np.abs(out - img).mean(), 0.02, "inversion ou facteur 255 oublié ?")


class Compose(Commun, unittest.TestCase):
    def apply(self, img, rng):
        return run(A.Augment)(img, rng)

    def test_varie(self):
        img = line(256, bars=False)
        aug = run(A.Augment)
        outs = [run(aug, img, np.random.default_rng(s)) for s in range(10)]
        distinctes = {o.tobytes() for o in outs}
        self.assertGreater(len(distinctes), 1)

    def test_tout_desactive(self):
        img = line(256)
        aug = run(A.Augment, p_affine=0.0, p_elastic=0.0, p_blur=0.0, p_jpeg=0.0)
        # stroke reste tiré : on ne vérifie que la forme, pas l'égalité.
        self.assertEqual(run(aug, img, np.random.default_rng(0)).shape, img.shape)


if __name__ == "__main__":
    unittest.main()
