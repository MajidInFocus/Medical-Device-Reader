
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
# Last Modified: 2026-09-15
#
# TASK 2 - Reading region segmentation
#
#   Input : directory with lcdX.png and thermoX.png (corrected regions from Task 1)
#   Output: lcdX --> output/task2/lcdX/d1.png, d2.png, ... (top->bottom, left->right)
#           thermoX --> output/task2/thermoX/t.png (scale region around the fluid endpoint)
#
#   ***PIPELINE***
"""
    FOR EACH INPUT IMAGE:
        --> lcdX: black-hat + Otsu mask -> remove bezel and specks -> row bands
                -> close each band -> digit boxes -> save each padded digit crop
        --> thermoX: saturation mask -> fluid column -> ink mask -> ticks
                    -> fluid endpoint -> labels -> pixels per degree -> save scale crop
"""

import os
import sys

import cv2
import numpy as np

#===========================================================================
"""                         DEFINE PARAMETERS                            """
#===========================================================================

#------BPM MONITOR------------

# ---Pre-processing ---
GAUSSIAN_BLUR_K = 5
BLACKHAT_FRAC = 0.17

#---Component filtering---
FRAME_FRAC = 0.9 
SPECK_AREA_FRAC = 0.02
SPECK_MIN_AREA_PX = 8

# ---Row banding---
CLOSE_V_FRAC = 0.20
ROW_ON_FRAC = 0.03
MIN_ROW_H_FRAC = 0.05

DIGIT_H_FRAC = 0.6
DIGIT_MIN_ASPECT = 1.4
DIGIT_MAX_ASPECT = 10.0


# ---Output---
PAD_PX = 2


# --- THERMOMETER ---

#----fluid column---
FLUID_OPEN_FRAC = 0.01
COLUMN_MAX_WIDTH_FRAC = 0.45
COLUMN_CORE_FRAC = 0.5

#---endpoint detection---
PROFILE_SMOOTH_FRAC = 0.01
GRADIENT_HALF_FRAC = 0.0125

#scale markings (ticks)
TICK_MIN_ASPECT = 2.5
TICK_MIN_WIDTH_FRAC = 0.4
MAJOR_TICK_FRAC = 0.7
MAJOR_TICKS_PER_LABEL = 2

#---labels---
LABEL_MIN_H_FRAC = 0.25
LABEL_MIN_W_FRAC = 0.10
LABEL_MATCH_FRAC = 0.4

#---Crop---
LABEL_STEP_C = 10
LABELS_EACH_SIDE = 1
CROP_MARGIN_FRAC = 0.35

#extra padding to add to the crop if the label is missing
FALLBACK_PAD_DEG = 5


#===========================================================================
"""                TASK 2 SEGMENTATION PIPELINE ENTRY POINT              """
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


def process_lcd(input_image, file_stem):
    digit_rows = segment_lcd(input_image)
    image_height, image_width = input_image.shape[:2]

    digit_number = 0
    for row in digit_rows:
        for (x, y, w, h) in row:
            digit_number += 1

            #pad the box and clamp it to the image border
            crop_left = max(0, x - PAD_PX)
            crop_top = max(0, y - PAD_PX)
            crop_right = min(image_width, x + w + PAD_PX)
            crop_bottom = min(image_height, y + h + PAD_PX)

            digit_crop = input_image[crop_top:crop_bottom, crop_left:crop_right]
            save_output(f"output/task2/{file_stem}/d{digit_number}.png", digit_crop, output_type='image')


def process_thermo(input_image, file_stem):
    scale_crop = segment_thermo(input_image)
    save_output(f"output/task2/{file_stem}/t.png", scale_crop, output_type='image')


def run_task2(image_path, config):
    if os.path.isdir(image_path):
        file_names = sorted(os.listdir(image_path))
        input_paths = [os.path.join(image_path, file_name) for file_name in file_names]
    else:
        input_paths = [image_path]

    for input_path in input_paths:
        file_stem = os.path.splitext(os.path.basename(input_path))[0]
        lowercase_stem = file_stem.lower()

        #choose the device by file name; anything else is not a Task 2 input
        if lowercase_stem.startswith("lcd"):
            process_device = process_lcd
        elif lowercase_stem.startswith("thermo"):
            process_device = process_thermo
        else:
            continue

        input_image = cv2.imread(input_path)
        if input_image is None:
            print(f"[TASK-2] could not read {input_path}")
            continue

        #one bad image must not abort the whole directory
        try:
            process_device(input_image, file_stem)
        except Exception as error:
            print(f"[TASK-2] {file_stem}: segmentation failed ({error})")



#===========================================================================
"""                      BLOOD PRESSURE MONITOR PIPELINE                 """
#           binarise -> clean -> row bands -> close each band ->
#                    digit boxes -> save each padded digit crop
#===========================================================================
'''
    Create a binary mask of the LCD digits in the image.
        1. grayscale + Gaussian blur
        2. black-hat with a square kernel of size ~BLACKHAT_FRAC * min(height, width)
        3. Otsu threshold on the black-hat image.
    Returns: digit_mask
'''
def helper_binarise_lcd(input_image):
    #convert the BGR image to grayscale and apply Gaussian blur
    gray_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)
    blurred_image = cv2.GaussianBlur(gray_image, (GAUSSIAN_BLUR_K, GAUSSIAN_BLUR_K), 0)

    #derive the kernel size from the smaller image side
    image_height, image_width = blurred_image.shape
    kernel_size = int(BLACKHAT_FRAC * min(image_height, image_width))
    if kernel_size % 2 == 0:
        kernel_size += 1 #odd size so the kernel has a centre pixel
    structuring_element = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))

    #black-hat = closing - image: keeps dark strokes thinner than the kernel, flattens uneven lighting
    blackhat_image = cv2.morphologyEx(blurred_image, cv2.MORPH_BLACKHAT, structuring_element)

    #Otsu picks the threshold that best splits strokes from background
    _, digit_mask = cv2.threshold(blackhat_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return digit_mask


'''
    Remove the bezel and the noise specks.
        1. label components: stats[i] = [x, y, w, h, area] with label 0 = background
        2. remove large frame components: drop the frame, and collect the areas of everything that is left
        3. calculate adaptive noise threshold based on the median area of the surviving components
        4. remove small components
        5. rebuild from the survivors instead of erasing in place and return the cleaned mask
    RETURN: cleaned_mask
'''
def helper_clean_lcd_mask(digit_mask):
    image_height, image_width = digit_mask.shape

    #label the connected components in the mask and get their statistics
    component_count, label_image, component_stats, _ = cv2.connectedComponentsWithStats(digit_mask, connectivity=8)

    #drop the bezel/edge-shadow components and collect the areas of the remaining components
    survivors = []
    for component in range(1, component_count):
        _, _, w, h, area = component_stats[component]
        if w >= FRAME_FRAC * image_width or h >= FRAME_FRAC * image_height:
            continue
        survivors.append((component, area))

    #nothing left after removing the frame -> empty mask
    if not survivors:
        return np.zeros_like(digit_mask)

    #speck threshold adapts to the typical component size of this image
    median_area = float(np.median([area for _, area in survivors]))
    speck_area = max(SPECK_MIN_AREA_PX, SPECK_AREA_FRAC * median_area)

    #mark which component labels survive the speck filter (255 = keep, 0 = drop)
    keep_lookup = np.zeros(component_count, dtype=np.uint8)
    for component, area in survivors:
        if area >= speck_area:
            keep_lookup[component] = 255

    #look-up: every pixel takes the keep value of its component label
    cleaned_mask = keep_lookup[label_image]

    return cleaned_mask


'''
    Find the horizontal bands that contain digits.
        1. find the row projection profile by counting the number of white pixels in each row
        2. determine which rows are considered "ink" based on the threshold
        3. find the start and end of each run of consecutive ink rows
        4. check if the run is long enough to be considered a valid row
    RETURN: list of (band_top, band_bottom) y-coordinates
'''
def helper_find_lcd_rows(cleaned_mask):

    image_height, image_width = cleaned_mask.shape
    white_pixels_per_row = np.count_nonzero(cleaned_mask, axis=1)

    #a row is "ink" if enough of its pixels are white
    row_has_ink = white_pixels_per_row > ROW_ON_FRAC * image_width

    #append a False so a band touching the bottom edge is still closed
    row_has_ink = np.append(row_has_ink, False)

    #find the start and end of each run of consecutive ink rows
    row_bands = []
    band_start = None
    for row_y in range(image_height + 1):
        if row_has_ink[row_y] and band_start is None:
            band_start = row_y
        elif not row_has_ink[row_y] and band_start is not None:
            #keep the run only if it is tall enough to be a row of digits
            if row_y - band_start >= MIN_ROW_H_FRAC * image_height:
                row_bands.append((band_start, row_y))
            band_start = None

    return row_bands


'''
    Find the digits within a given row.
        1. extract the band corresponding to the row
        2. Join the separated bars into one component
        3. Label the connected components in the closed band and get their statistics
        4. Filter the components based on size and shape to identify valid digits
        5. Sort the bounding boxes from L->R based on the x-coordinate
    RETURN: list of (x, y, w, h) digit boxes of the row
'''
def helper_find_digits_in_row(cleaned_mask, band_top, band_bottom):
    #extract the band corresponding to the row
    row_band = cleaned_mask[band_top:band_bottom]
    band_height = band_bottom - band_top

    #1-pixel-wide vertical kernel; "| 1" forces an odd size
    kernel_height = max(3, int(CLOSE_V_FRAC * band_height) | 1)
    structuring_element = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_height))

    #CLOSE = dilate then erode: bridges the vertical gaps between the segments of one digit
    closed_band = cv2.morphologyEx(row_band, cv2.MORPH_CLOSE, structuring_element)

    #label the connected components in the closed band and get their statistics
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(closed_band, connectivity=8)

    #filter the components based on size and shape
    digit_boxes = []
    for component in range(1, component_count):
        x, y, w, h, _ = component_stats[component]

        if h < DIGIT_H_FRAC * band_height:
            continue

        if h < DIGIT_MIN_ASPECT * w or h > DIGIT_MAX_ASPECT * w:
            continue

        #y is measured inside the band, so shift it back to full-image coordinates
        digit_boxes.append((int(x), int(y + band_top), int(w), int(h)))

    digit_boxes.sort(key=lambda box: box[0])

    return digit_boxes


#---------------BPM segmentation pipeline----------------
'''
    BPM segmentation pipeline:
        1. binarise the image to create a mask of the LCD digits
        2. clean the mask to remove the bezel and noise specks
        3. find the horizontal bands that contain digits
        4. for each row, find the digits within the row
        5. return a list of rows, where each row is a list of bounding boxes of the digits.
'''
def segment_lcd(input_image):
    digit_mask = helper_binarise_lcd(input_image)
    cleaned_mask = helper_clean_lcd_mask(digit_mask)

    #find the digits inside each horizontal band
    digit_rows = []
    for (band_top, band_bottom) in helper_find_lcd_rows(cleaned_mask):
        row_boxes = helper_find_digits_in_row(cleaned_mask, band_top, band_bottom)
        #only keep the row if it contains at least one digit
        if row_boxes:
            digit_rows.append(row_boxes)

    return digit_rows



#===========================================================================
"""                 WALL THERMOMETER SEGMENTATION PIPELINE               """
#===========================================================================
'''
    Create a binary mask of the coloured fluid
        1. Convert to HSV and take the Saturation chroma channel
        2. Gaussian blur to reduce noise
        3. Otsu threshold to separate fluid from background
        4. MORPH_OPEN to remove small specks and noise
    Returns: fluid_mask
'''
def helper_thermo_fluid_mask(input_image):
    #convert to HSV and take the S channel: the coloured fluid is far more saturated than the white body
    hsv_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2HSV)
    saturation_channel = cv2.GaussianBlur(hsv_image[:, :, 1], (GAUSSIAN_BLUR_K, GAUSSIAN_BLUR_K), 0)
    _, fluid_mask = cv2.threshold(saturation_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    #OPEN = erode then dilate: removes isolated specks of colour
    kernel_size = max(3, int(FLUID_OPEN_FRAC * input_image.shape[1]) | 1)
    opening_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    fluid_mask = cv2.morphologyEx(fluid_mask, cv2.MORPH_OPEN, opening_kernel)

    return fluid_mask


'''
    Find the connected component that is the fluid column, and return its x-range.
        1. use connected components to find all components in the mask
        2. filter out components that are too wide or not taller than they are wide
        3. keep the tallest candidate component as the fluid column
        4. keep only the CORE columns: those at least COLUMN_CORE_FRAC as full as the fullest column
    RETURNS: (column_left, column_right) of the core, or None if no column is found
'''
def helper_find_fluid_column(fluid_mask):
    image_width = fluid_mask.shape[1]
    component_count, label_image, component_stats, _ = cv2.connectedComponentsWithStats(fluid_mask, connectivity=8)
    best_component, best_height = None, -1

    #keep the tallest narrow, vertical component
    for component in range(1, component_count):
        _, _, w, h, _ = component_stats[component]
        if w > COLUMN_MAX_WIDTH_FRAC * image_width:
            continue
        if h <= w:
            continue
        if h > best_height:
            best_component, best_height = component, h
    if best_component is None:
        return None

    #bounding box of the chosen component
    x, y, w, h = component_stats[best_component][:4]

    #count how many pixels of the chosen component sit in each column of its box
    pixels_per_column = (label_image[y:y + h, x:x + w] == best_component).sum(axis=0)

    #core = columns nearly as full as the fullest one; drops thin, partly-filled edge columns
    core_columns = np.where(pixels_per_column >= COLUMN_CORE_FRAC * pixels_per_column.max())[0]

    #core indices are measured inside the box, so shift by x; +1 makes the right edge exclusive for slicing
    column_left = int(x + core_columns.min())
    column_right = int(x + core_columns.max() + 1)

    return column_left, column_right


'''
    Create a binary mask of the inked areas in the thermometer image.
        1. Convert the image to grayscale
        2. Apply Gaussian blur to reduce noise
        3. Apply inverse Otsu thresholding to create a binary mask
    RETURNS: ink_mask
'''
def helper_thermo_ink_mask(input_image):
    gray_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)
    gray_image = cv2.GaussianBlur(gray_image, (GAUSSIAN_BLUR_K, GAUSSIAN_BLUR_K), 0)

    #THRESH_BINARY_INV because ink is DARK and foreground must be white
    _, ink_mask = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    return ink_mask


'''
    Find the tick marks in the ink mask.
        1. extract the part of the image left of the fluid column.
        2. use connected components to find candidate marks.
        3. keep only dash-shaped components (much wider than tall).
        4. use the longest dash as the scale: drop dashes shorter than TICK_MIN_WIDTH_FRAC of it.
        5. dashes at least MAJOR_TICK_FRAC of the longest are major ticks.
    Returns: 4-tuple:
        - y centres of every surviving tick (tick_ys)
        - y centres of the major ticks only (major_ys)
        - MEDIAN pixel gap between consecutive major ticks, or None if <2 found (major_spacing)
        - left edge of the major ticks = right boundary of the label strip (tick_left_edge)
'''
def helper_find_ticks(ink_mask, column_left):
    #only look left of the column: the Celsius scale is printed there
    left_strip = ink_mask[:, :column_left]

    #column touching the left edge -> zero-width strip; OpenCV crashes on an empty image, so stop here
    if left_strip.shape[1] == 0:
        return [], [], None, column_left

    component_count, _, component_stats, centroids = cv2.connectedComponentsWithStats(left_strip, connectivity=8)

    #keep dash-shaped components as (width, y centre, left x)
    ticks = []
    for component in range(1, component_count):
        x, _, w, h, _ = component_stats[component]
        if w < TICK_MIN_ASPECT * h:
            continue
        ticks.append((int(w), float(centroids[component][1]), int(x)))

    if not ticks:
        return [], [], None, column_left

    #measure every dash against the longest one
    longest_width = max(tick[0] for tick in ticks)
    ticks = [tick for tick in ticks if tick[0] >= TICK_MIN_WIDTH_FRAC * longest_width]
    major_ticks = [tick for tick in ticks if tick[0] >= MAJOR_TICK_FRAC * longest_width]

    major_ys = sorted(y_centre for _, y_centre, _ in major_ticks)
    tick_ys = sorted(y_centre for _, y_centre, _ in ticks)

    #leftmost x of the major ticks; the labels sit to the left of this
    tick_left_edge = min(left_x for _, _, left_x in major_ticks)

    #median pixel gap between consecutive major ticks, or None if <2 found
    major_spacing = float(np.median(np.diff(major_ys))) if len(major_ys) >= 2 else None

    return tick_ys, major_ys, major_spacing, tick_left_edge


'''
    Find the y position where the fluid column ends.
        1. convert to HSV, take the Saturation channel and blur it
        2. average the saturation across the column width -> one value per row (a 1-D profile)
        3. smooth the profile with a box filter
        4. take a central-difference gradient of the profile
        5. the endpoint is the row with the largest gradient inside the scale span
    Returns: endpoint_y
'''
def helper_find_fluid_endpoint(input_image, column_left, column_right, scale_top, scale_bottom):
    image_height = input_image.shape[0]
    hsv_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2HSV)
    saturation_channel = cv2.GaussianBlur(hsv_image[:, :, 1], (GAUSSIAN_BLUR_K, GAUSSIAN_BLUR_K), 0).astype(float)

    #average saturation across the column width -> one value per row
    saturation_profile = saturation_channel[:, column_left:column_right].mean(axis=1)

    #box filter: each value becomes the mean of its neighbours, removing small fluctuations
    smooth_window = max(3, int(PROFILE_SMOOTH_FRAC * image_height) | 1)
    saturation_profile = np.convolve(saturation_profile, np.ones(smooth_window) / smooth_window, mode='same')

    #central difference: gradient[y] = profile[y + step] - profile[y - step], large where fluid starts below y
    gradient_step = max(2, int(GRADIENT_HALF_FRAC * image_height))
    gradient = np.zeros(image_height)
    gradient[gradient_step:image_height - gradient_step] = saturation_profile[2 * gradient_step:] - saturation_profile[:image_height - 2 * gradient_step]

    #restrict the search to the rows the printed scale covers
    search_top = max(gradient_step, int(scale_top))
    search_bottom = min(image_height - gradient_step, int(scale_bottom))
    if search_bottom <= search_top: #window collapsed (e.g. only one tick) -> search all valid rows
        search_top, search_bottom = gradient_step, image_height - gradient_step

    #the endpoint is the row with the strongest empty -> fluid change
    endpoint_y = int(search_top + np.argmax(gradient[search_top:search_bottom]))

    return endpoint_y


'''
    Find temperature labels in the ink mask.
        1. Keep the image area to the left of the tick marks
        2. Find connected components that are large enough to be label characters
        3. Merge vertically overlapping characters into complete labels
        4. Keep labels aligned with major tick marks
    Returns: sorted vertical-centre positions of the labels.
'''
def helper_find_labels(ink_mask, tick_left_edge, major_ys, major_spacing):
    #label sizes are measured against the major tick spacing, so without it there is nothing to measure
    if major_spacing is None:
        return []

    #search only left of the tick marks
    label_region = ink_mask[:, :tick_left_edge]

    #ticks touching the left edge -> zero-width region; OpenCV crashes on an empty image, so stop here
    if label_region.shape[1] == 0:
        return []

    component_count, _, component_stats, centroids = cv2.connectedComponentsWithStats(
        label_region,
        connectivity=8
    )

    #minimum size of a component to be a label character
    min_height = LABEL_MIN_H_FRAC * major_spacing
    min_width = LABEL_MIN_W_FRAC * major_spacing

    #keep components big enough to be characters, as (top, bottom, y centre)
    character_blobs = []
    for component in range(1, component_count):
        _, y, width, height, _ = component_stats[component]
        if height < min_height or width < min_width:
            continue

        character_blobs.append((
            int(y),
            int(y + height),
            float(centroids[component][1])
        ))
    character_blobs.sort()

    #merge characters that overlap vertically into one label ("2" and "0" -> "20")
    label_groups = []
    for top, bottom, centre_y in character_blobs:
        if label_groups and top < label_groups[-1][1]:
            group_top, group_bottom, centres = label_groups[-1]
            label_groups[-1] = (
                min(group_top, top),
                max(group_bottom, bottom),
                centres + [centre_y]
            )
        else:
            label_groups.append((top, bottom, [centre_y]))

    #keep only labels whose centre is within tolerance of a major tick
    tolerance = LABEL_MATCH_FRAC * major_spacing
    label_centres = []
    for _, _, centres in label_groups:
        centre_y = float(np.mean(centres))
        if min(abs(centre_y - tick_y) for tick_y in major_ys) > tolerance:
            continue

        label_centres.append(centre_y)

    label_centres.sort()

    return label_centres


'''
    Calculate the image scale in pixels per degree Celsius.
        1. Check if there are >= 2 detected labels and calculate the median pixel gap between them
        2. Otherwise estimate one label interval from the major tick spacing
    RETURNS: pixels per degree Celsius, or None
'''
def helper_calculate_px_per_degree(label_centres, major_spacing):
    #two or more labels: the median gap between neighbouring labels covers LABEL_STEP_C degrees
    if len(label_centres) >= 2:
        return float(np.median(np.diff(label_centres))) / LABEL_STEP_C

    #otherwise: major ticks are LABEL_STEP_C / MAJOR_TICKS_PER_LABEL degrees apart (10 / 2 = 5)
    if major_spacing:
        return major_spacing / (LABEL_STEP_C / MAJOR_TICKS_PER_LABEL)

    #no scale information available
    return None


'''
    Crop the thermometer image to the part of the scale around the endpoint.
        1. split the label centres into those above and below the endpoint
        2. take the nearest LABELS_EACH_SIDE labels on each side
        3. add a margin of CROP_MARGIN_FRAC of one label step so the label text is not cut
        4. no label on a side -> place that edge by degrees instead (FALLBACK_PAD_DEG)
        5. clamp the edges to the image and slice the full width
    RETURNS: scale_crop
'''
def helper_crop_scale_region(input_image, endpoint_y, label_centres, px_per_degree):
    image_height = input_image.shape[0]

    #labels above (smaller y) and below (larger y) the endpoint
    labels_above = [y for y in label_centres if y < endpoint_y]
    labels_below = [y for y in label_centres if y > endpoint_y]

    #nearest labels on each side (label_centres is sorted top -> bottom)
    nearest_above = labels_above[-LABELS_EACH_SIDE:]
    nearest_below = labels_below[:LABELS_EACH_SIDE]

    #margin in pixels around the outer labels
    label_spacing_px = px_per_degree * LABEL_STEP_C
    margin = CROP_MARGIN_FRAC * label_spacing_px

    #top edge of the crop
    if len(nearest_above) >= LABELS_EACH_SIDE:
        crop_top = min(nearest_above) - margin
    else:
        crop_top = endpoint_y - (LABELS_EACH_SIDE * LABEL_STEP_C + FALLBACK_PAD_DEG) * px_per_degree

    #bottom edge of the crop
    if len(nearest_below) >= LABELS_EACH_SIDE:
        crop_bottom = max(nearest_below) + margin
    else:
        crop_bottom = endpoint_y + (LABELS_EACH_SIDE * LABEL_STEP_C + FALLBACK_PAD_DEG) * px_per_degree

    #clamp to the image so the slice is always valid
    crop_top = int(max(0, crop_top))
    crop_bottom = int(min(image_height, crop_bottom))

    #rows crop_top..crop_bottom, all columns
    scale_crop = input_image[crop_top:crop_bottom, :]

    return scale_crop


#-------------Thermometer segmentation pipeline----------------
'''
    Segment thermometer image.
        --> Find the fluid column
        --> Find the ticks in the image
        --> Find the endpoint of the fluid column
        --> Find the labels and calculate the pixel-per-degree value
        --> Crop the image to include only the relevant portion of the scale
    RAISES: ValueError when a step has nothing to work with, so the caller can report it
'''
def segment_thermo(input_image):
    #find the fluid column and keep its x-range
    fluid_column = helper_find_fluid_column(helper_thermo_fluid_mask(input_image))
    if fluid_column is None:
        raise ValueError("no fluid column found")
    column_left, column_right = fluid_column

    #find the tick marks left of the column
    ink_mask = helper_thermo_ink_mask(input_image)
    tick_ys, major_ys, major_spacing, tick_left_edge = helper_find_ticks(ink_mask, column_left)

    #a corrected thermometer region always has scale markings left of the column
    if not tick_ys:
        raise ValueError("no scale markings found left of the fluid column")

    #search for the endpoint only within the printed scale span
    endpoint_y = helper_find_fluid_endpoint(input_image, column_left, column_right, min(tick_ys), max(tick_ys))

    #find the labels and the pixel scale
    label_centres = helper_find_labels(ink_mask, tick_left_edge, major_ys, major_spacing)
    px_per_degree = helper_calculate_px_per_degree(label_centres, major_spacing)

    #without a pixel scale the crop cannot be placed in degrees
    if px_per_degree is None:
        raise ValueError("could not establish pixels per degree from ticks or labels")

    scale_crop = helper_crop_scale_region(input_image, endpoint_y, label_centres, px_per_degree)

    return scale_crop


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python Cleaned_task2_segmentation.py <image_directory>")
        sys.exit(1)
    run_task2(sys.argv[1], {})