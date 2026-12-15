"""
Shared code for the image experiment.

The sub-experiment folders (end-to-end/, PCA/, raw/) import their image paths and image-trait
helpers from this file. Genotype, key and phenotype data shared with the text experiment live in
Shared/data_utils.py. Image-experiment data that stays in this folder: fullImages.pt and
predicted_traits/ (the conventional rrBLUP outputs).
"""
import os
import sys

import cv2
import numpy as np

IMAGE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_PATH = os.path.join(IMAGE_DIR, "fullImages.pt")
TRAIT_DIR = os.path.join(IMAGE_DIR, "predicted_traits")

sys.path.insert(0, os.path.join(os.path.dirname(IMAGE_DIR), "Shared"))
from data_utils import ensure_download  # noqa: E402  (Zenodo download helper in Shared/)


def require_images():
    """Path of fullImages.pt in Image experiment/, downloading it from Zenodo if needed."""
    return ensure_download(IMAGES_PATH, "fullImages.pt")


def to_bgr(flat):
    """Flat image (3 x 100 x 100, values in [0, 1]) to a uint8 HWC array in BGR channel order.

    The stored images were read with cv2.imread (preprocessImages.ipynb), so channel 0 is blue
    and channel 2 is red. This matches to_img() in VAE.ipynb, which does no colour conversion.
    """
    chw = np.clip(flat.reshape(3, 100, 100), 0, 1)
    return np.moveaxis(chw * 255, 0, -1).astype(np.uint8)


def getLWR(img):
    # Length-to-width ratio of the largest contour (same as VAE.ipynb). Input is BGR.
    if img.shape[2] > 1:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if img[0, 0] == 255:
        img = cv2.bitwise_not(img)
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    w, h = cv2.minAreaRect(contour)[1]
    return max(w, h) / min(w, h)


def getShapeIndex(img):
    # Height/width of the widest point pair on the largest contour (as getCorrelations.ipynb).
    # Vectorized over all i<j pairs; argmax returns the first maximum, matching the loop's strict ">".
    if img.shape[2] > 1:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if img[0, 0] == 255:
        img = cv2.bitwise_not(img)
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    i, j = np.triu_indices(len(contour), k=1)
    dx = np.abs(contour[j, 0] - contour[i, 0])
    dy = np.abs(contour[j, 1] - contour[i, 1])
    k = np.argmax(dx)
    return dy[k] / dx[k]


def getMeanNonBlackColor(img):
    """Mean (R, G, B) over pixels that are not pure black. Input must be RGB channel order."""
    data = img.reshape(-1, img.shape[-1]).astype(np.float64)
    data = data[np.any(data != 0, axis=1)]
    return np.mean(data, axis=0)


RED_REFERENCE_RGB = (160, 20, 20)


def getRedness(img):
    """255 minus the mean RGB Euclidean distance of non-black pixels from red (160, 20, 20).

    Input must be RGB. Larger values mean the pixels are closer to the reference red in RGB space.
    """
    data = img.reshape(-1, img.shape[-1]).astype(np.float64)
    data = data[np.any(data != 0, axis=1)]
    distances = np.linalg.norm(data - np.array(RED_REFERENCE_RGB, dtype=np.float64), axis=1)
    return 255 - np.mean(distances)


def trait_channels(bgr):
    """Mean B, G, R and redness of a BGR uint8 image.

    Converts to RGB once, so the means are taken in RGB order and named by their real colour.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    r, g, b = getMeanNonBlackColor(rgb)
    return {"B": b, "G": g, "R": r, "Redness": getRedness(rgb)}


def reconstruction_traits(bgr):
    """Extracted traits of a BGR image, for reconstruction accuracy (Table 1 and the PCA step)."""
    return {"LWR": getLWR(bgr), **trait_channels(bgr)}


def end_to_end_traits(bgr):
    """Extracted traits of a BGR image, for end-to-end prediction accuracy (steps 09 and 10)."""
    return {"LWR": getLWR(bgr), "ShapeIndex": getShapeIndex(bgr), **trait_channels(bgr)}
