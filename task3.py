

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# Author: Nur Majid
# Last Modified: 2026-09-25


import os
import sys
import glob
import pickle

import numpy as np
import cv2
from skimage.feature import hog


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_ROOT = os.path.join("output", "task3")

DIGIT_MODEL_PATH = os.path.join(DATA_DIR, "task3_digit_svm.pkl")
LABEL_MODEL_PATH = os.path.join(DATA_DIR, "task3_label_svm.pkl")


#===========================================================================
"""                         DEFINE PARAMETERS                            """
#===========================================================================

#-----------------Digit recognition parameters-----------------------------------------
DIGIT_TARGET_SHAPE = (64, 40)
LABEL_TARGET_SHAPE = (32, 64)
TARGET_MARGIN = 4
 
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

GAUSSIAN_K = 5
SPECK_AREA_FRAC = 0.10

#----------Thermometer reading parameters---------------------------------------------
TICK_MIN_ASPECT = 2.5 
INK_MIN_AREA_FRAC = 0.0005 
LONG_TICK_RATIO = 1.4
GLYPH_MAX_ASPECT = 1.5
GLYPH_MIN_HEIGHT_FRAC = 0.08
LABEL_CROP_MARGIN = 6
TUBE_CORE_FRAC = 0.75 
PROFILE_SMOOTH_FRAC = 0.8
ENDPOINT_RUN_DEG = 1.0 



#===========================================================================
"""                         ENTRY POINT OF TASK 3                            """
#===========================================================================

def save_output(output_path, content, output_type='txt'):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if output_type == 'txt':
        with open(output_path, 'w') as f:
            f.write(content)
        print(f"Text file saved at: {output_path}")
    elif output_type == 'image':
        # Assuming 'content' is a valid image object, e.g., from OpenCV
        cv2.imwrite(output_path, content)
        print(f"Image saved at: {output_path}")
    else:
        print("Unsupported output type. Use 'txt' or 'image'.")


"""
 Unpickle one trained model bundle.
    load_model(path):
        1. check the file exists
        2. open and unpickle
"""
def load_model(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} missing\nModel file is missing.")

    with open(path, "rb") as f:
        return pickle.load(f)


"""
 LCD digit classification pipeline.
    process_lcd(path, digit model bundle):
        1. list the img files
        2. classify_digit -> write the integer to output/task3/lcdX/dY.txt
"""
def process_lcd(lcd_dir, digit_model):
    name = os.path.basename(os.path.normpath(lcd_dir))

    for img_path in sorted(glob.glob(os.path.join(lcd_dir, "d*.png"))):
        bgr = cv2.imread(img_path)
        if bgr is None:
            print(f"Could not read {img_path}")
            continue

        digit = classify_digit(bgr, digit_model)
        stem = os.path.splitext(os.path.basename(img_path))[0]
        save_output(os.path.join(OUTPUT_ROOT, name, f"{stem}.txt"), str(digit))


"""
 Thermometer reading classification pipeline.
    process_thermo(path, label model bundle):
        1. read img
        2. read_temperature -> write the integer to output/task3/thermoX/t.txt
"""
def process_thermo(thermo_dir, label_model):
    name = os.path.basename(os.path.normpath(thermo_dir))

    bgr = cv2.imread(os.path.join(thermo_dir, "t.png"))
    if bgr is None:
        raise FileNotFoundError(f"t.png missing in {thermo_dir}")

    temp_c = read_temperature(bgr, label_model)
    save_output(os.path.join(OUTPUT_ROOT, name, "t.txt"), str(int(temp_c)))


"""
    ---------------ENTRY POINT OF TASK 3----------------
"""
def run_task3(image_path, config):

    models = {}

    for sub in sorted(os.listdir(image_path)):
        sub_dir = os.path.join(image_path, sub)
        if not os.path.isdir(sub_dir):
            continue

        try:
            if sub.startswith("lcd"):
                if "digit" not in models:
                    models["digit"] = load_model(DIGIT_MODEL_PATH)
                process_lcd(sub_dir, models["digit"])

            elif sub.startswith("thermo"):
                if "label" not in models:
                    models["label"] = load_model(LABEL_MODEL_PATH)
                process_thermo(sub_dir, models["label"])

            else:
                print(f"Skipping unknown folder: {sub}")

        #exceptional handing for inappropriate input
        except Exception as e:
            print(f"[Task3] {sub} failed: {e}")




#===========================================================================
"""                     BPM DIGIT RECOGNITION                            """
#===========================================================================
"""
Fit a binary mask onto the fixed canvas without distorting it

 fit_to_canvas(uint8 mask with ink = 255, (height, width) target shape):
    1. crop to the bounding box of the ink
    2. ONE scale factor for both axes (aspect preserving)
    3. paste centred on a zero canvas
 Returns: resized mask to canvas shape
"""
def fit_to_shape(mask, target_shape):
    target_h, target_w = target_shape

    #crop to the bounding box of the ink
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((target_h, target_w), np.uint8)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    #resize with respect aspect preservation ratio
    h, w = mask.shape
    s = min((target_h - TARGET_MARGIN) / h, (target_w - TARGET_MARGIN) / w)
    new_h = max(1, int(round(h * s)))
    new_w = max(1, int(round(w * s)))

    #interpolation: downscale = INTER_AREA, upscale = INTER_LINEAR
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(mask, (new_w, new_h), interpolation=interp)

    #remove any other anti-aliasing greyscale pixels
    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)

    scaled_segment = np.zeros((target_h, target_w), np.uint8)
    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    scaled_segment[y0:y0 + new_h, x0:x0 + new_w] = resized

    return scaled_segment


"""
Preprocess the digit segments to remove uninted features and normalise the size.

 preprocess_digit(uint8 BGR crop, (height, width) target shape):
    1. grayscale + small blur --> Otsu INVERSE 
    2. drop specks, then crop to the bounding box of the surviving ink
    3. aspect-preserving resize into (canvas - margin)
    4. paste centred on a zero canvas
 Returns: cleaned segment
"""
def preprocess_digit(bgr, target_shape=DIGIT_TARGET_SHAPE):
    #binarisation
    if bgr.ndim == 3:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr
    gray = cv2.GaussianBlur(gray, (GAUSSIAN_K, GAUSSIAN_K), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    #remove specks and crop to bounding box
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if num <= 1:
        return np.zeros(target_shape, np.uint8)

    #keep only the CC with an area greater than a fraction of the largest component
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= SPECK_AREA_FRAC * areas.max()) + 1

    # create a new mask with only the kept components
    lut = np.zeros(num, np.uint8)
    lut[keep] = 255
    mask = lut[labels]

    cleaned_segment = fit_to_shape(mask, target_shape)

    return cleaned_segment

"""
 Extract HOG features from a preprocessed image as feature description.

 extract_hog(normalised mask):
    1. skimage HOG with the HOG_* constants
    2. assert the length matches the hand calculation
 Returns: 1-D float array of feature description
"""
def extract_hog(mask):
    features = hog(mask,
                orientations=HOG_ORIENTATIONS,
                pixels_per_cell=HOG_PIXELS_PER_CELL,
                cells_per_block=HOG_CELLS_PER_BLOCK,
                block_norm='L2-Hys',
                feature_vector=True
            )

    #check if HOG feature vector has the expected length 
    cells_y = mask.shape[0] // HOG_PIXELS_PER_CELL[0]
    cells_x = mask.shape[1] // HOG_PIXELS_PER_CELL[1]
    blocks_y = cells_y - HOG_CELLS_PER_BLOCK[0] + 1
    blocks_x = cells_x - HOG_CELLS_PER_BLOCK[1] + 1

    expected = (blocks_y * blocks_x * HOG_CELLS_PER_BLOCK[0] * HOG_CELLS_PER_BLOCK[1] * HOG_ORIENTATIONS)
    #notify if the feature vector lenghth unmatched
    assert features.size == expected, f"HOG length {features.size} != {expected}"

    return features


"""
 Classify the digit

 classify_digit(BGR digit crop, digit model bundle):
    1. read the model canvas and preprocess the image
    2. extract HOG features.
    3. reshape features into one SVM sample.
    4. predict and convert the result int
 Returns: int digit
"""
def classify_digit(bgr, digit_model):

    target_shape = tuple(digit_model["target_shape"])
    mask = preprocess_digit(bgr, target_shape)

    hog_features = extract_hog(mask)

    sample = hog_features.reshape(1, -1)

    prediction = digit_model["svm"].predict(sample)
    digit = int(prediction[0])

    return digit


#===========================================================================
"""                     THERMOMETER READING                              """
#===========================================================================

"""
 Binary mask of printed ink (ticks + numbers)

 ink_mask(BGR thermo crop):
    1. grayscale -> small blur
    2. Otsu + THRESH_BINARY_INV
 Returns: binary mask
"""
def ink_mask(bgr):
    if bgr.ndim == 3:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    #otsu inverse thresholding
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    return mask


"""
Locate the glass tube between the two tick columns.

find_tube(ticks, width):
    1. count how many tick boxes cover each image column
    2. find columns not covered by any tick box
    3. split those columns into consecutive run.
    4. discard runs touching the left or right image edge
    5. select the widest remaining internal run as the tube
Returns: (tube_x0, tube_x1), the start and end column of the tube
"""
def find_tube(ticks, width):
    #count the number of ticks covering each column
    covered = np.zeros(width, np.int32)
    for (x, y, w, h) in ticks:
        covered[x:x + w] += 1

    #find the columns that are not covered by any tick
    uncovered_columns = np.flatnonzero(covered == 0)
    if len(uncovered_columns) == 0:
        raise ValueError("no gap between tick columns")

    #split the uncovered columns into consecutive runs
    run_breaks = np.flatnonzero(np.diff(uncovered_columns) > 1) + 1
    uncovered_runs = np.split(uncovered_columns, run_breaks)

    # Remove runs that touch the image edges.
    internal_runs = []
    for run in uncovered_runs:
        starts_inside_image = run[0] > 0
        ends_inside_image = run[-1] < width - 1

        if starts_inside_image and ends_inside_image:
            internal_runs.append(run)

    if len(internal_runs) == 0:
        raise ValueError("no inner tick-free gap")

    #select the widest internal run as the tube
    tube_run = max(internal_runs, key=len)
    tube_start = int(tube_run[0])
    tube_end = int(tube_run[-1])

    return tube_start, tube_end


"""
 Find every tick dash and split into Celsius and Fahrenheit

 find_ticks(ink mask):
    1. cv2.connectedComponentsWithStats
    2. drop specks
    3. keep w/h >= TICK_MIN_ASPECT
    4. tube = find_tube(ticks, W)
    5. box ends left of the tube -> C; box starts right of it -> F
 Returns: (c_ticks, f_ticks, tube)
"""
def find_ticks(ink):
    H, W = ink.shape[:2]
    num, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)

    #drop specks and keep only the tick dashes
    ticks = []
    min_area = INK_MIN_AREA_FRAC * H * W
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue

        if w / max(h, 1) >= TICK_MIN_ASPECT:
            ticks.append((int(x), int(y), int(w), int(h)))

    if len(ticks) < 2:
        raise ValueError(f"only {len(ticks)} tick dashes found")

    tube = find_tube(ticks, W)
    tube_mid = (tube[0] + tube[1]) / 2.0

    #classify each tick according to which side of the tube it is on
    celsius_ticks = []
    fahrenheit_ticks = []
    for tick in ticks:
        x, y, w, h = tick
        tick_centre_x = x + w / 2.0

        if tick_centre_x < tube_mid:
            celsius_ticks.append(tick)
        else:
            fahrenheit_ticks.append(tick)

    #sort the ticks by their y-coordinate
    celsius_ticks.sort(key=lambda tick: tick[1])
    fahrenheit_ticks.sort(key=lambda tick: tick[1])

    return celsius_ticks, fahrenheit_ticks, tube


"""
 Separate long ticks (every 5 C) from short ones.

 find_long_ticks(Celsius tick boxes):
    1. median tick width
    2. long = w > LONG_TICK_RATIO * median
 Returns: list of long-tick centre y values
 Trap   : the 15 tick is long too - long does NOT mean labelled
"""
def find_long_ticks(celsius_ticks):

    #extract the widths of the Celsius ticks
    tick_widths = []
    for tick in celsius_ticks:
        tick_widths.append(tick[2])

    widths = np.array(tick_widths, float)

    #calculate the cutoff for long ticks based on the median width
    cutoff = LONG_TICK_RATIO * np.median(widths)

    #collect the centre y values of the long ticks
    long_tick_centres = []
    for tick in celsius_ticks:
        if tick[2] > cutoff:
            centre_y = tick[1] + tick[3] / 2.0
            long_tick_centres.append(centre_y)

    return long_tick_centres


"""
 Find each printed Celsius number and the long tick it belongs to.

 find_labels(ink mask, Celsius tick boxes, long-tick centre ys):
    1. drop glyphs that are too small, too wide, or on the wrong side of the tube
    2. group glyphs that share the same rows into one box
    3. attach each box to the nearest long tick by y
 Returns: list of (box, tick_y), box = (x0, y0, x1, y1)
"""
def find_labels(ink, c_ticks, long_ys):
    H, W = ink.shape[:2]
    num, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)

    #find the leftmost tick
    left_limit = c_ticks[0][0]
    for tick in c_ticks[1:]:
        if tick[0] < left_limit:
            left_limit = tick[0]

    #drop glyphs that are too small, too wide, or on the wrong side of the tube
    glyphs = []
    min_area = INK_MIN_AREA_FRAC * H * W
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area or h < GLYPH_MIN_HEIGHT_FRAC * H:
            continue
        if w / max(h, 1) > GLYPH_MAX_ASPECT:
            continue
        if x + w > left_limit: 
            continue
        glyphs.append((int(x), int(y), int(w), int(h)))

    if not glyphs or not long_ys:
        return []

    #group glyphs that share the same rows into one box
    glyphs.sort(key=lambda g: g[1])
    groups = [[glyphs[0]]]
    for g in glyphs[1:]:
        last = groups[-1][-1]
        overlap = min(g[1] + g[3], last[1] + last[3]) - max(g[1], last[1])
        if overlap > 0.5 * min(g[3], last[3]):
            groups[-1].append(g)
        else:
            groups.append([g])

    labels = []
    for group in groups:
        x0 = min(g[0] for g in group)
        y0 = min(g[1] for g in group)
        x1 = max(g[0] + g[2] for g in group)
        y1 = max(g[1] + g[3] for g in group)

        #attach each box to the nearest long tick by y
        centre_y = (y0 + y1) / 2.0
        tick_y = min(long_ys, key=lambda t: abs(t - centre_y))
        labels.append(((x0, y0, x1, y1), tick_y))

        labels.sort(key=lambda item: item[1])

    return labels


"""
 Preprocess a label for classification.

 preprocess_label(BGR image, (x0, y0, x1, y1) box, (h, w) target shape):
    1. crop the box + small margin
    2. Otsu inverse
    3. aspect-preserving resize, centred
 Returns: target shape
"""
def preprocess_label(bgr, box=None, target_shape=LABEL_TARGET_SHAPE):
    if box is not None:
        x0, y0, x1, y1 = box
        m = LABEL_CROP_MARGIN
        bgr = bgr[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]

    if bgr.size == 0:
        return np.zeros(target_shape, np.uint8)

    if bgr.ndim == 3:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    return fit_to_shape(mask, target_shape)


"""
 Classify one label box.

 read_label(BGR image, label box, label model bundle):
    preprocess_label -> extract_hog -> svm.predict -> int
 Returns: int degrees of celsius
"""
def read_label(bgr, box, label_model):
    mask = preprocess_label(bgr, box, tuple(label_model["target_shape"]))
    features = extract_hog(mask).reshape(1, -1)
    predicted_label = int(label_model["svm"].predict(features)[0])

    return predicted_label


"""
 Detect the fluid endpoint by the darkest dip in each row of the tube.

 find_fluid_endpoint(grayscale t.png, tube x-range, px_per_deg, (lo, hi) search band):
    1. crop to the tube core
    2. find how deep the darkest dip is; profile[y] = row median - row minimum
    3. apply 1-D Gaussian smooth; length = PROFILE_SMOOTH_FRAC * px_per_deg
    4. search for the first row that stays above the half-way point between the
 Returns: int y coordinate of the endpoint
"""
def find_fluid_endpoint(gray, tube_x0, tube_x1, px_per_deg, search=None):
    gray = gray.astype(np.float32)

    #crop the tube core
    width = tube_x1 - tube_x0
    core0 = int(tube_x0 + width * (1 - TUBE_CORE_FRAC) / 2)
    core1 = int(tube_x1 - width * (1 - TUBE_CORE_FRAC) / 2)
    window = gray[:, core0:core1 + 1]

    #find the depth of the darkest dip in each row
    profile = np.median(window, axis=1) - window.min(axis=1)
    kernel = int(round(PROFILE_SMOOTH_FRAC * px_per_deg)) | 1
    kernel = max(3, kernel)
    profile = cv2.GaussianBlur(profile.reshape(-1, 1), (1, kernel), 0).ravel()

    #search for the endpoint
    if search is None:
        lo = 0
        hi = len(profile)
    else:
        lo = search[0]
        hi = search[1]

    lo = max(0, int(lo))
    hi = min(len(profile), int(hi))
    band = profile[lo:hi]
    if len(band) < 4:
        raise ValueError("endpoint search band too small")


    empty = np.median(band[:max(3, len(band) // 10)])
    fluid = np.median(band[-max(3, len(band) // 4):])
    half = (empty + fluid) / 2.0

    run = max(2, int(round(ENDPOINT_RUN_DEG * px_per_deg)))
    above = band >= half
    for i in range(max(1, len(band) - run)):
        if above[i:i + run].all():
            return lo + i

    #endpoint y_coordinate
    endpoint_y = lo + int(np.argmax(np.gradient(band)))

    return endpoint_y


"""
Interpolate the temperature from the printed ticks and the pixel scale.

 calculate_temperature(endpoint y, sorted C tick ys, anchor value, anchor tick y, px_per_deg):
    1. tick value = anchor_value + round((anchor_y - tick_y) / px_per_deg)
    2. y_above = largest tick y <= end_y ; y_below = smallest tick y > end_y
    3. T = v_below + (y_below - end_y)/(y_below - y_above) * (v_above - v_below)
 Returns: float degrees Celsius
"""
def calculate_temperature(end_y, c_tick_ys, anchor_value, anchor_y, px_per_deg):
    #pre-calculate the Celsius value of each tick
    values = {}
    for tick_y in c_tick_ys:
        tick_value= anchor_value + int(round((anchor_y - tick_y) / px_per_deg))
        values[tick_y] = tick_value

    above = [ty for ty in c_tick_ys if ty <= end_y]
    below = [ty for ty in c_tick_ys if ty > end_y]

    # check if the endpoint is outside the range of the ticks 
    if not above or not below:
        print("Endpoint is outside the range of the ticks.")
        return anchor_value + (anchor_y - end_y) / px_per_deg

    # find the nearest ticks above and below the endpoint
    y_above= max(above)
    y_below = min(below)
    range = y_below - y_above

    #calculate the interpolated temperature
    temp= values[y_below] + (y_below - end_y) / range * (values[y_above] - values[y_below])

    return temp


"""
 Recognise the thermometer reading pipeline.

 read_temperature(uint8 BGR, label model bundle):
    1. ink_mask -> find_ticks
    2. px_per_deg = median(np.diff(C tick centre ys))
    3. find_long_ticks -> find_labels -> read_label per label
    4. find_fluid_endpoint
    5. anchor = the label whose tick is NEAREST the endpoint
    6. consistency check on the other label, warn on mismatch
    7. calculate_temperature -> int(np.floor(T + 0.5))
 Returns: int degrees Celsius
"""
def read_temperature(bgr, label_model):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    #find the tick dashes and the tube
    c_ticks, _, tube = find_ticks(ink_mask(bgr))
    if len(c_ticks) < 2:
        raise ValueError("fewer than two Celsius ticks - cannot build a scale")

    #find median pixel spacing between the ticks
    tick_ys = np.array([t[1] + t[3] / 2.0 for t in c_ticks])
    px_per_deg = float(np.median(np.diff(tick_ys)))
    if px_per_deg <= 0:
        raise ValueError("degenerate tick spacing")

    #find the long ticks and the printed labels; then read each label
    long_ys = find_long_ticks(c_ticks)
    labels = find_labels(ink_mask(bgr), c_ticks, long_ys)
    if not labels:
        raise ValueError("no printed label found")

    readings = []
    for box, tick_y in labels:
        label_value = read_label(bgr, box, label_model)
        readings.append((label_value, tick_y))

    #finding the fluid endpoint
    end_y = find_fluid_endpoint(gray, tube[0], tube[1], px_per_deg, (tick_ys.min(), tick_ys.max()))


    value, tick_y = min(readings, key=lambda r: abs(r[1] - end_y))

    #Check that the other label is consistent with the scale, warn if not
    for other_value, other_y in readings:
        if other_y == tick_y:
            continue
        expected = value + int(round((tick_y - other_y) / px_per_deg))
        if expected != other_value:
            print(f"Label mismatch: read {other_value}\n scale says {expected}")

    #calculate the interpolated temperature
    temp_c = calculate_temperature(end_y, tick_ys, value, tick_y, px_per_deg)

    temp_c = int(np.floor(temp_c + 0.5))

    return temp_c


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("USAGE: python task3.py <input directory>")
        sys.exit(1)
    run_task3(sys.argv[1], {})