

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
# Last Modified: 2026-09-30
#
# TASK 4 - Complete perception pipeline
#
#   Input : directory with img1.jpg ... img5.jpg
#   Output: IF positive --> output/task4/imgX.txt:
#                               bpm: SYS,DIA,PULSE
#                               thermo: TEMP
#           IF negative --> no file
#
#   ***PIPELINE***
"""
    FOR EACH INPUT IMAGE:
        --> STAGE 1 (Task 1): detect device -> confidence gate -> corrected crop
                --> negative? stop, write nothing
        --> STAGE 2 (Task 2): segment the crop
                -> BPM: rows of digit boxes
                -> thermometer: scale region around the fluid endpoint
        --> STAGE 3 (Task 3): recognise
                -> BPM: HOG + SVM per digit -> join digits into SYS, DIA, PULSE
                -> thermometer: ticks + labels + endpoint -> interpolated TEMP
        --> write "class value" to output/task4/imgX.txt
"""


import os
import sys
import glob

import cv2
import numpy as np
 

import task1
import task2
import task3



# ---------------------------------------------------------------------------
"""                         PATH CONFIGURATION                            """
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join("output", "task4")


# ---------------------------------------------------------------------------
"""                         OUTPUT FORMAT SETTINGS                        """
# ---------------------------------------------------------------------------
BPM_CLASS = "bpm"
THERMO_CLASS = "thermo"

#labels from Task 1 detector are mapped to the output class words
DETECTOR_TO_OUTPUT_CLASS = {
    task1.LCD_CLASS: BPM_CLASS,
    task1.THERMO_CLASS: THERMO_CLASS,
}

EXPECTED_BPM_ROWS = 3

#Fallback for a failed positive image
FALLBACK_READING = {
    BPM_CLASS: (0, 0, 0),
    THERMO_CLASS: 0,
}


# ---------------------------------------------------------------------------
"""                         OUTPUT SAVING FUNCTIONALITY                   """
# ---------------------------------------------------------------------------
def save_output(output_path, content, output_type='txt'):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if output_type == 'txt':
        with open(output_path, 'w') as f:
            f.write(content)
        print(f"Text file saved at: {output_path}")
    elif output_type == 'image':
        cv2.imwrite(output_path, content)
        print(f"Image saved at: {output_path}")
    else:
        print("Unsupported output type. Use 'txt' or 'image'.")



# ==============================================================================
"""                       ENTRY POINT & SETUP                                """
#     clear old outputs -> load detector -> list images -> process each image
# ==============================================================================
'''
    Run the Task 4 pipeline on every image in the input directory.
        1. delete old .txt results so a stale file cannot survive a negative
        2. load the YOLO detector ONCE
        3. create an empty model cache for the two Task 3 SVMs
        4. process each image inside try/except so one crash cannot stop the rest
'''
def run_task4(image_path, config):

    #remove previous outputs
    clear_old_outputs(OUTPUT_DIR)

    #load the YOLO detector
    detector = task1.helper_load_detector(task1.DETECTOR_PATH)

    #create a cache for the two Task 3 models, and load them as needed
    models = {}
    for input_path in task1.helper_list_input_images(image_path):
        try:
            process_image(input_path, detector, models)
        except Exception as error:
            #Error print for a failed input image
            print(f"[TASK-4] {os.path.basename(input_path)} failed: {error}")


'''
    Clear the previous Task 4 output file.
'''
def clear_old_outputs(output_directory):
    for old_path in glob.glob(os.path.join(output_directory, "*.txt")):
        os.remove(old_path)


'''
    Load the Task 3 Models.
'''
def get_model(models, model_name):
    #load the model if the cache is empty
    if model_name not in models:
        if model_name == "digit":
            models[model_name] = task3.load_model(task3.DIGIT_MODEL_PATH)
        else:
            models[model_name] = task3.load_model(task3.LABEL_MODEL_PATH)

    return models[model_name]



# ==============================================================================
"""                                 THE PIPELINE                             """
#     read -> BLOCK 1 (detect + crop) -> BLOCK 2&3 (read) -> device reading
# ==============================================================================
'''
    Steps:
        1. read the image as a BGR array
        2. BLOCK 1: 
            i. find the device and its corrected reading region
            ii. crop the image to the reading region
        3. if negative --> ignore and stop
        4. BLOCK 2&3: 
            i. turn the region into a reading (BPM or thermometer route)
            ii. For LCD: extract the digit rows --> crop each digit
            iii. For thermometer: extract the scale region around the fluid endpoint 
        5. if the reading fails: keep the class, *use the fallback reading --> print error
        6. format the output on Class Value
    RETURNS: the saved path or None for a negative image
'''
def process_image(image_path, detector, models):

    image_name = os.path.basename(image_path)
    image_stem = os.path.splitext(image_name)[0]

    #read the image as a BGR array
    bgr_image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr_image is None:
        print(f"[TASK-4] {image_name}: could not read image")
        return None

    #----BLOCK 1: detection + geometric correction (Task 1)----
    output_class, region = locate_reading_region(bgr_image, detector, image_name)

    #handle the negative image case
    if output_class is None:
        print(f"[TASK-4] {image_name}: NEGATIVE -> No File Created.")
        return None

    #----BLOCK 2 & 3: segmentation + recognition (Tasks 2 and 3)----
    try:
        if output_class == BPM_CLASS:
            reading = read_bpm(region, get_model(models, "digit"))
        else:
            reading = read_thermometer(region, get_model(models, "label"))
    #failed reading of +image -> keep the class, use the fallback reading
    except Exception as error:
        print(f"[TASK-4] {image_name}: reading failed")
        reading = FALLBACK_READING[output_class]

    #Format the output
    result_line = format_result_line(output_class, reading)
    output_path = os.path.join(OUTPUT_DIR, f"{image_stem}.txt")
    save_output(output_path, result_line, output_type='txt')

    return output_path



# ==============================================================================
"""                       BLOCK 1: DETECTION (TASK 1)                        """
#   YOLO detection -> CONF_MIN gate -> class route -> corrected crop array
# ==============================================================================
'''
    Apply the Task 1 detector to find the device and its reading region.
        1. run the detector; keep the single most confident box
        2. no box, or confidence < CONF_MIN -> negative
        3. BPM:
             a. try the four-corner perspective correction
             b. geometry passed -> corrected LCD
             c. geometry failed but confidence >= CONF_SURE -> padded box crop
             d. geometry failed and confidence is low -> treat as negative
        4. thermometer: axis estimate + rotated-rectangle warp (always returns a crop)
    RETURNS: (output class word, BGR crop) or (None, None) for a negative
'''
def locate_reading_region(bgr_image, detector, image_name):

    #----Task 1 detection----
    detection = task1.helper_detect_device(detector, bgr_image, image_name)

    #check for no detection or low confidence
    if detection is None or detection["confidence"] < task1.CONF_MIN:
        return None, None

    #create class word
    detector_class = detection["class_name"]
    detector_box = detection["box"]

    #check that the detector class is known; otherwise treat as negative
    if detector_class not in DETECTOR_TO_OUTPUT_CLASS:
        return None, None
    output_class = DETECTOR_TO_OUTPUT_CLASS[detector_class]

    #----BPM route----
    if output_class == BPM_CLASS:
        #mask -> four corners -> validate -> warpPerspective (Task 1 geometry)
        corrected_lcd, geometry_succeeded = task1.helper_extract_lcd(bgr_image, detector_box)
        if geometry_succeeded:
            return BPM_CLASS, corrected_lcd

        #if geometry failed; just crop the padded box*
        if detection["confidence"] >= task1.CONF_SURE:
            x_min, y_min, x_max, y_max = task1.helper_pad_box(
                detector_box,
                bgr_image.shape,
                task1.LCD_PADDING_FRACTIONS[0]
            )
            crop_arr = bgr_image[y_min:y_max, x_min:x_max]

            return BPM_CLASS, crop_arr

        return None, None

    #----thermometer route----
    #Canny + Hough axis -> rotated body rectangle -> warp upright -> red-end check
    upright_thermometer = task1.helper_extract_thermometer(bgr_image, detector_box)

    return THERMO_CLASS, upright_thermometer



# ==============================================================================
"""                       BLOCK 2&3: DEVICE READING                          """

#   corrected LCD -> digit rows (Task 2) -> keep 3 rows -> crop each digit
#       -> HOG + SVM per digit (Task 3) -> join digits -> (SYS, DIA, PULSE)

#   ------------------------------------------------------------------------
#   upright thermometer -> t.png-style scale crop (Task 2)
#       -> ticks + labels + fluid endpoint + interpolation (Task 3) -> int C

# ==============================================================================
'''
    Read the BPM device reading from a corrected image.
    Steps:
        1. Task 2: segment_lcd returns rows (top->bottom) of boxes (left->right)
        2. keep exactly the three reading rows
        3. for each box: crop the digit exactly like Task 2 saved it,
           then classify it with Task 3's HOG + SVM
        4. join each row's digits into one integer
    RETURNS: (systolic, diastolic, pulse) as ints
'''
def read_bpm(lcd_image, digit_model):

    #----Task 2 segmentation----
    rows = task2.segment_lcd(lcd_image)
    rows = select_reading_rows(rows)

    #---Task 3 classification----
    values = []
    for row in rows:
        row_digits = []
        for box in row:
            digit_crop = crop_digit(lcd_image, box)
            #Otsu -> clean -> fit canvas -> HOG -> SVM.predict -> int 0..9
            row_digits.append(task3.classify_digit(digit_crop, digit_model))
        values.append(digits_to_number(row_digits))

    systolic, diastolic, pulse = values

    return systolic, diastolic, pulse


'''
    Select the three rows that contain the SYS, DIA, and PULSE readings.
        1. fewer than 3 rows -> the reading cannot be built -> raise an error
        2. exactly 3 rows    -> use them as they are
        3. more than 3 rows:
            i. measure each row's median digit height
            ii. keep the 3 tallest rows
            iii. put them back in top-to-bottom order
    RETURNS: list of 3 rows, top to bottom
'''
def select_reading_rows(rows):
    if len(rows) < EXPECTED_BPM_ROWS:
        raise ValueError(f"only {len(rows)} digit rows found, need {EXPECTED_BPM_ROWS}")

    if len(rows) == EXPECTED_BPM_ROWS:
        return rows

    #When more than 3 rows are found
    row_heights = []
    for row in rows:
        heights = [box[3] for box in row]
        row_heights.append(float(np.median(heights)))

    tallest_indices = np.argsort(row_heights)[-EXPECTED_BPM_ROWS:]

    kept_rows = []
    for index in sorted(tallest_indices):
        kept_rows.append(rows[index])

    print(f"[WARNING] {len(rows)} digit rows found --> kept the {EXPECTED_BPM_ROWS} tallest")

    return kept_rows


'''
    Ensure that digit crops are representative to supply to the Classifier.
    Steps:
        1. grow the box by task2.PAD_PX on every side
        2. clamp to the image border so the slice is always valid
        3. slice the array [rows y0:y1, columns x0:x1]
    RETURNS: BGR digit crop
'''
def crop_digit(lcd_image, box):
    x, y, w, h = box
    image_height, image_width = lcd_image.shape[:2]

    x0 = max(0, x - task2.PAD_PX )
    y0 = max(0, y - task2.PAD_PX)
    x1 = min(image_width, x + w + task2.PAD_PX)
    y1 = min(image_height, y + h + task2.PAD_PX)

    padded_digit_crop = lcd_image[y0:y1 , x0:x1]

    return padded_digit_crop


'''
    Orgamize a row of digits into one integer.
    Steps: turn each digit into text and join:  [1, 1, 8] -> "118" -->int(118)
    RETURNS: int
'''
def digits_to_number(digits):
    if not digits:
        raise ValueError("a reading row contains no digits")

    digit_strings = []
    for digit in digits:
        digit_strings.append(str(digit))

    number_ints = "".join(digit_strings)

    return int(number_ints)


'''
    Read the thermometer device reading from a corrected image.
    Steps:
        1. Segment the thermometer image to isolate the scale.
        2. Read the temperature from the upright thermometer crop.
    Returns: the temperature reading
'''
def read_thermometer(thermo_image, label_model):
    scale_crop = task2.segment_thermo(thermo_image)
    temperature = task3.read_temperature(scale_crop, label_model)

    reading = int(temperature)

    return reading



# ==============================================================================
"""                       OUTPUT FORMAT                                      """
# ==============================================================================
'''
    Format the final output line as:
        --> if BPM: bpm SYS,DIA,PULSE
        --> if thermometer: thermo TEMP
'''
def format_result_line(output_class, reading):
    if output_class == BPM_CLASS:
        value_text = ",".join(str(int(value)) for value in reading)
    else:
        value_text = str(int(reading))

    return f"{output_class} {value_text}"



if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python task4.py <image_directory>")
        sys.exit(1)
    run_task4(sys.argv[1], {})
