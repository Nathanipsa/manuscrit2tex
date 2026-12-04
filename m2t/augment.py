import numpy as np
import cv2

def affine(img, rng, scale=(0.85, 1.0), max_deg=3.0, max_slant=0.25, tries=5):
    rows, cols = img.shape()

    cx = (rows - 1) / 2
    cy = (cols - 1) / 2

    s = rng.uniform(scale[0], scale[1])
    theta = rng.uniform(-max_deg, max_deg)
    theta_rad = np.deg2rad(theta)
    k = rng.uniform(-max_slant, max_slant)

    T_mc = np.array([[1, 0, -cx],
                     [0, 1, -cy],
                     [0, 0, 1]])

    T_pc = np.array([[1, 0, cx],
                    [0, 1, cy],
                    [0, 0, 1]])

    R = np.array([[np.cos(theta_rad), -np.sin(theta_rad), 0],
                  [np.sin(theta_rad), np.cos(theta_rad), 0],
                  0, 0, 1])

    S = np.array([[s, 0, 0],
                  [0, s, 0],
                  [0, 0, 1]])

    K = np.array([[1, k, 0],
                  [0, 1, 0],
                  [0, 0, 1]])

    M3 = T_pc @ R @ K @ S @ T_mc
    M = M3[:2]

    encre_pix = np.nonzero(img) if img is not None else img
    x0 = min(img[0])
    x1 = max(img[0])
    y0 = min(img[1])
    y1 = max(img[1])

    boundaries = np.array([[x0, y0, 1],
                          [x1, y0, 1],
                          [x0, y1, 1],
                          [x1, y1, 1]]).transpose()

    bounded_M = M @ boundaries

    


def elastic(img, rng, alpha=2.0, sigma=6.0): ...



def stroke(img, rng, p_dilate=0.3, p_erode=0.3, max_loss=0.4): ...



def blur(img, rng, sigma=(0.3, 1.0)): ...



def jpeg(img, rng, quality=(40, 90)): ...



class Augment:
    """Compose les transformations ci-dessus, chacune avec sa probabilité."""
    def __call__(self, img, rng): ...   # (H, W) float32 -> (H, W) float32