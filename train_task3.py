# Author: Nur Majid
# Last Modified: 2026-09-21


import os
import pickle

import numpy as np
import cv2

from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

#Importing the functions and constants from task3.py
from task3 import (
    DIGIT_TARGET_SHAPE,
    LABEL_TARGET_SHAPE,
    DIGIT_MODEL_PATH,
    LABEL_MODEL_PATH,
    preprocess_digit,
    preprocess_label,
    extract_hog
)


#------BPM-------
SEED = 3007
SYNTH_PER_CLASS = 300
AUGMENT_PROB = 0.5

#----THERMOMETER-----
LABEL_VALUES = [-20, -10, 0, 10, 20, 30, 40, 50]
LABEL_SYNTH_PER_CLASS = 200


#===========================================================================
"""                         SYNTHETIC DIGIT RENDERING                    """
#===========================================================================
"""
 Analysis of the 7-segment LCD digits, from measurements of the real crops.
 A digit is drawn as seven polygons:
      .a.
    :     :
    f     b
    :     :
      .g.
    :     :
    e     c
    :     :
      .d.

 0: a b c d e f     1: b c            2: a b g e d      3: a b g c d
 4: f g b c         5: a f g c d      6: a f g e c d    7: a b c f
 8: a b c d e f g   9: a b c d f g

     (gap, yc) ─┐                   ┌─ (w-gap, yc)
                ▼                   ▼
                ◣━━━━━━━━━━━━━━━━━━━◢   ← y = yc - stroke/2
                ◤━━━━━━━━━━━━━━━━━━━◥   ← y = yc + stroke/2

 -> Horizontal segment: centred on y = yc, tips at x = gap and x = w - gap 
 -> Vertical segment: centred on x = xc, tips at y = y0 + gap and y = y1 - gap
"""

#========Define the segments for each digit========
SEGMENTS = {
    0: "abcdef",
    1: "bc",
    2: "abged",
    3: "abgcd",
    4: "fgbc",
    5: "afgcd",
    6: "afgecd",
    7: "abcf",
    8: "abcdefg",
    9: "abcdfg"
}


"""
 Find the 7 segment polygons for a given box size, stroke and gap.

 segment_polygons(height, width, stroke, gap):
    1. horizontal hexagon (pointed ends) centred at y = stroke/2, h/2, h - stroke/2
    2. vertical hexagon centred at x = stroke/2 (f, e) and w - stroke/2 (b, c)
       f, b span top -> middle; e, c span middle -> bottom
    3. pull each end in by gap, so neighbouring segments never touch
    Returns: the digit segment polygons, keyed by segment letter
"""
def segment_polygons(h, w, stroke, gap):
    half = stroke / 2.0

    #horizontal segment
    def horizontal(yc):
        x0, x1 = gap, w - gap
        return np.array(
            [
            [x0, yc],   #left point
            [x0 + half, yc - half],
            [x1 - half, yc - half],
            [x1, yc],     #right point
            [x1 - half, yc + half],
            [x0 + half, yc + half]], dtype=np.float32)
    
    #define the horizontal segment polygons
    a = horizontal(half)
    g = horizontal(h / 2.0)
    d = horizontal(h - half)

    #vertical segment
    def vertical(xc, y0, y1):
        ytop, ybot = y0 + gap, y1 - gap
        return np.array([
            [xc, ytop],     #top point
            [xc + half, ytop + half],
            [xc + half, ybot - half],
            [xc, ybot],     #bottom point
            [xc - half, ybot - half],
            [xc - half, ytop + half]], dtype=np.float32)
    
    #define the vertical segment polygons
    f = vertical(half, half, h / 2.0)
    b = vertical(w - half, half, h / 2.0)
    e = vertical(half, h / 2.0, h - half)
    c = vertical(w - half, h / 2.0, h - half)

    segment_dict = {'a': a, 'b': b, 'c': c, 'd': d, 'e': e, 'f': f, 'g': g}

    return segment_dict


"""
 Generate one synthetic digit crop that looks like a Task 2 crop of this LCD.

 render_digit(digit 0-9, numpy random Generator):
    1. random h (~100-260), w = h * ~0.50-0.58, stroke = h * ~0.11-0.14
    2. draw lit segments white-on-black at 4x size, downscale &smooth edges
    3. small rotation + shear with cv2.warpAffine
    4. tight-crop to the ink bbox, jitter each edge a few px
    5. mask -> grey: background ~120-215, segment darker by 45-140 levels
    6. illumination gradient + Gaussian noise + random blur
    Returns: BGR crop
"""
def render_digit(digit, rng):
    #Define the digit size and stroke width
    h = int(rng.integers(100, 261))
    w = int(h * rng.uniform(0.50, 0.58))
    stroke = h * rng.uniform(0.11, 0.14)
    gap = h * rng.uniform(0.005, 0.02)

    #draw and then downscale the segments
    scale = 4
    pad = 12
    canvas = np.zeros(((h + 2 * pad) * scale, (w + 2 * pad) * scale), np.uint8)
    polys = segment_polygons(h * scale, w * scale, stroke * scale, gap * scale)

    #fill the segments that are lit for the given digit
    for seg in SEGMENTS[digit]:
        pts = (polys[seg] + pad * scale).astype(np.int32)
        cv2.fillPoly(canvas, [pts], 255)

    canvas = cv2.resize(canvas, (w + 2 * pad, h + 2 * pad), interpolation=cv2.INTER_AREA)

    #small rotation + shear
    canvas_h, canvas_w = canvas.shape
    angle = rng.uniform(-5, 5)
    shear = rng.uniform(-0.08, 0.08)
    rotation_mtx = cv2.getRotationMatrix2D((canvas_w / 2, canvas_h / 2), angle, 1.0)
    rotation_mtx[0, 1] += shear
 
    canvas = cv2.warpAffine(canvas, rotation_mtx, (canvas_w, canvas_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    #crop to the ink bounding box
    ys, xs = np.nonzero(canvas > 127)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1

    #jitter the crop edges
    y0 = max(0, y0 + int(rng.integers(-2, 5)))
    x0 = max(0, x0 + int(rng.integers(-2, 5)))
    y1 = min(canvas_h, y1 + int(rng.integers(-4, 5)))
    x1 = min(canvas_w, x1 + int(rng.integers(-4, 5)))
    if y1 - y0 < 8 or x1 - x0 < 4:
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    canvas = canvas[y0:y1, x0:x1]

    #mask -> grey
    alpha = canvas.astype(np.float32) / 255.0
    background = rng.uniform(120, 215)
    contrast = rng.uniform(45, 140)
    digit_segment = max(15.0, background - contrast)
    img = background + (digit_segment - background) * alpha

    #image formation artifacts
    #a soft illumination ramp across a random axis
    if rng.random() < 0.5:
        ramp = np.linspace(-1, 1, img.shape[1])
    else:
        ramp = np.linspace(-1, 1, img.shape[0])

    ramp = ramp * rng.uniform(0, 25)

    if ramp.size == img.shape[1]:
        img = img + ramp[None, :]
    else:
        img = img + ramp[:, None]

    #Add some sensor noise
    img = img + rng.normal(0, rng.uniform(2, 10), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    #sigma based blur (derive kernel size from sigma)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.0))

    digit_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    return digit_img


#===========================================================================
"""                    SYNTHETIC THERMOMETER LABELS                      """
#===========================================================================

#define the fonts to randomly choose from for the printed scale numbers
LABEL_FONTS = [cv2.FONT_HERSHEY_SIMPLEX,
               cv2.FONT_HERSHEY_DUPLEX,
               cv2.FONT_HERSHEY_TRIPLEX,
               cv2.FONT_HERSHEY_COMPLEX,
               cv2.FONT_HERSHEY_PLAIN]

"""
 Generate synthetic crop of a printed scale number thermometer.

 render_label(value from LABEL_VALUES, numpy random Generator):
    1. draw the text white-on-black with a random Hershey font, size, thickness
    2. small rotation + shear
    3. tight-crop to the ink bbox, jitter each edge a few px
    4. mask -> grey: light card, dark ink
    5. Gaussian noise + random blur
    Returns: BGR crop
"""
def render_label(value, rng):
    text = str(value)
    font = LABEL_FONTS[int(rng.integers(len(LABEL_FONTS)))]
    font_scale = float(rng.uniform(1.6, 3.2))
    thickness = int(rng.integers(2, 6))

    #draw the text on a black canvas, with padding to avoid clipping
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 16
    canvas = np.zeros((text_h + baseline + 2 * pad, text_w + 2 * pad), np.uint8)
    cv2.putText(canvas, text, (pad, pad + text_h), font, font_scale, 255, thickness, cv2.LINE_AA)

    #small rotation + shear, same reasoning as the digits
    canvas_h, canvas_w = canvas.shape
    rotation_mtx = cv2.getRotationMatrix2D((canvas_w / 2, canvas_h / 2), float(rng.uniform(-6, 6)), 1.0)
    rotation_mtx[0, 1] += float(rng.uniform(-0.12, 0.12))
    canvas = cv2.warpAffine(canvas, rotation_mtx, (canvas_w, canvas_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    #crop to the ink bounding box & jitter each edge a few px
    ys, xs = np.nonzero(canvas > 127)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    y0 = max(0, y0 + int(rng.integers(-3, 7)))
    x0 = max(0, x0 + int(rng.integers(-3, 7)))
    y1 = min(canvas_h, y1 + int(rng.integers(-3, 7)))
    x1 = min(canvas_w, x1 + int(rng.integers(-3, 7)))
    if y1 - y0 < 10 or x1 - x0 < 10:
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    canvas = canvas[y0:y1, x0:x1]

    #mask -> grey with higher background and darker ink than the digits
    alpha = canvas.astype(np.float32) / 255.0
    background = rng.uniform(150, 235)
    ink = max(10.0, background - rng.uniform(80, 180))
    img = background + (ink - background) * alpha

    img = img + rng.normal(0, rng.uniform(2, 8), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.8))

    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


#===========================================================================
"""                     AUGMENTATION & DATASET BUILDING                  """
#===========================================================================

"""
 Generate a random, label-safe variation of a crop (digits or labels).

 augmented_img(BGR crop, numpy random Generator):
    1. rotate like +/-5 deg, border filled with the BACKGROUND colour
    2. scale 0.5-1.2x
    3. brightness & contrast, blur, noise
    4. pad jitter a few px
 Returns: BGR crop
"""
def augmented_img(bgr, rng):
    h, w = bgr.shape[:2]

    #estmate the bg colour
    frame = np.concatenate(
        [bgr[:2].reshape(-1, 3), 
         bgr[-2:].reshape(-1, 3),
         bgr[:, :2].reshape(-1, 3), 
         bgr[:, -2:].reshape(-1, 3)])
    bg_colour = np.median(frame, axis=0).astype(np.uint8).tolist()

    #apply rotation
    angle = rng.uniform(-5, 5)
    rotation_mtx = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    bgr = cv2.warpAffine(bgr, rotation_mtx, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=bg_colour)

    #apply scaling
    scale = rng.uniform(0.5, 1.2)
    if scale < 1.0:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LINEAR
    bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=interp)

    #apply brightness & contrast, blur, noise
    alpha = rng.uniform(0.8, 1.2)  #contrast
    beta = float(rng.integers(-30, 31)) #brightness
    bgr = cv2.convertScaleAbs(bgr, alpha=alpha, beta=beta)
    if rng.random() < 0.5: #randomly apply gaussian blur
        bgr = cv2.GaussianBlur(bgr, (0, 0), rng.uniform(0.5, 1.5))

    noise = rng.normal(0, rng.uniform(2, 10), bgr.shape)
    bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    #add padding to the edges
    pads = rng.integers(0, 5, size=4)
    bgr = cv2.copyMakeBorder( bgr, 
        int(pads[0]), 
        int(pads[1]), 
        int(pads[2]), 
        int(pads[3]), cv2.BORDER_CONSTANT, value=bg_colour)

    return bgr


"""
 Generate the synthetic training set for one device

 build_synthetic(render function, class list, per_class count, Generator):
    1. render per_class crops of every class
    2. push a fraction of them (AUGMENT_PROB) through augmented_img for extra
       scale and padding variety
 Returns: (images, labels)
"""
def build_synthetic(render, classes, per_class, rng):
    images, labels = [], []

    #for each class, render per_class crops and augment a fraction of them
    for value in classes:
        for _ in range(per_class):
            crop = render(value, rng)
            if rng.random() < AUGMENT_PROB:
                crop = augmented_img(crop, rng)
            images.append(crop)
            labels.append(value)

    return images, np.array(labels)


#===========================================================================
"""                        FEATURES DESCRIPTION & TRAINING               """
#===========================================================================

"""
 Extract HOG features from a list of BGR images.

 build_features(list of BGR crops, preprocessing function, (h, w) target shape):
    1. preprocess each crop with the SAME function task3.py will use
    2. extract_hog on each mask
 Returns: X, float array of shape (n, n_features)
"""
def build_features(images, preprocess=preprocess_digit, target_shape=DIGIT_TARGET_SHAPE):
    features = []
    for img in images:
        #preprocess the crop to the same size and format
        preprocessed = preprocess(img, target_shape=target_shape)
        hog_features = extract_hog(preprocessed)
        features.append(hog_features)

    return np.array(features)


"""
TRAINING:
 --> Apply a grid search to find the best SVM hyperparameters C and gamma.
    => C = 1 / (n * lambda) n = sample size, lambda = regularization strength
    => gamma = 1 / (2 * sigma^2) sigma = RBF kernel width

 train_svm(feature matrix, labels):
    1. 5-fold GridSearchCV over C and gamma

 Returns: (fitted SVC, best parameter dict)
"""
def train_svm(X, y):
    grid = GridSearchCV(SVC(kernel='rbf'), {'C': [1, 10, 100], 'gamma': ['scale', 1e-2, 1e-3]}, cv=5, n_jobs=-1) 

    #fit the grid search to the data
    grid.fit(X, y)
    print(f"5-fold CV accuracy: {grid.best_score_:.4f}")

    #model
    model_svm = grid.best_estimator_
    model_params = grid.best_params_

    return model_svm, model_params


"""
 Save the trained model and related data.

 save_model(fitted SVM, (height, width) target shape, class list, output path):
     1. store the target shape and classes ALONGSIDE the model, so inference can
       never preprocess at a size the model was not trained on
"""
def save_model(svm, target_shape, classes, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, 'wb') as f:
        pickle.dump({'svm': svm, 'target_shape': target_shape, 'classes': classes}, f)

    print(f"Model saved at: {path}")


#===========================================================================
"""                              TRAINING RUN                             """
#===========================================================================
"""
 Train and save the classifier for BPM segments

 train_digit_model(numpy random Generator):
    1. render SYNTH_PER_CLASS crops for each digit 0-9
    2. HOG features through task3.preprocess_digit
    3. grid-searched RBF SVM
    4. save the model
"""
def train_digit_model(rng):
    print("rendering synthetic digits ...")
    images, labels = build_synthetic(render_digit, list(range(10)), SYNTH_PER_CLASS, rng)
    shape_arr = build_features(images, preprocess_digit, DIGIT_TARGET_SHAPE)
    print(f"digit training set: {shape_arr.shape[0]} crops, {shape_arr.shape[1]} features each")

    svm, best = train_svm(shape_arr, labels)
    print(f"digit SVM best params: {best}")

    save_model(svm, DIGIT_TARGET_SHAPE, list(range(10)), DIGIT_MODEL_PATH)


"""
 Train and save the classifier for thermometer scale labels.

 train_label_model(numpy random Generator):
    1. render LABEL_SYNTH_PER_CLASS crops for each value in LABEL_VALUES
    2. HOG features through task3.preprocess_label
    3. grid-searched RBF SVM
    4. save the model
"""
def train_label_model(rng):
    print("rendering synthetic scale labels ...")
    images, labels = build_synthetic(render_label, LABEL_VALUES, LABEL_SYNTH_PER_CLASS, rng)
    shape_arr = build_features(images, preprocess_label, LABEL_TARGET_SHAPE)
    print(f"label training set: {shape_arr.shape[0]} crops, {shape_arr.shape[1]} features each")

    svm, best = train_svm(shape_arr, labels)
    print(f"label SVM best params: {best}")

    save_model(svm, LABEL_TARGET_SHAPE, LABEL_VALUES, LABEL_MODEL_PATH)


"""
 ENTRY POINT:
    1. seed the generator
"""
def main():
    rng = np.random.default_rng(SEED)

    train_digit_model(rng)
    train_label_model(rng)


if __name__ == "__main__":
    main()
