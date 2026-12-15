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
# Last Modified: 2026-10-06
#
# TASK 1 - Device detection and reading-region extraction
#   Input : image directory
#   Output: IF postive 
#                     |
#                      --> lcd1...lcd<n>png
#                      --> thermo1...thermo<n>png
#   ***PIPELINE***
"""
    FOR EACH INPUT IMAGE:
        --> grayscale detector input -> one device detection
        --> if positive:
            -> BPM: mask LCD -> find and validate four corners -> warp
            -> thermometer: estimate axis -> build body rectangle -> warp
            -> save lcdX.png or thermoX.png
        --> if negative: produce no output
"""


import argparse
import glob
import os

import cv2
import numpy as np


# ---------------------------------------------------------------------------
"""                         PATH CONFIGURATION                            """
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DETECTOR_PATH = os.path.join(DATA_DIR, "task1_yolov8n.pt")
OUTPUT_DIR = os.path.join("output", "task1")

LCD_CLASS = "bpm"
THERMO_CLASS = "thermo"

DETECT_IMGSZ = 640
DETECTION_CONFIDENCE = 0.05
CONF_MIN = 0.25
CONF_SURE = 0.60


# ---------------------------------------------------------------------------
"""                         LCD EXTRACTION SETTINGS                       """
# ---------------------------------------------------------------------------
LCD_PADDING_FRACTIONS = (0.10, 0.25)
LCD_BLUR_KERNEL = 7
LCD_OPENING_FRACTION = 0.005
QUAD_EPSILON_START = 0.01
QUAD_EPSILON_STOP = 0.10
QUAD_EPSILON_STEP = 0.005
LCD_ASPECT_MIN = 0.50
LCD_ASPECT_MAX = 0.90
LCD_MAX_TILT_DEGREES = 60.0
MIN_QUAD_AREA_FRACTION = 0.20
LCD_FILL_MIN = 0.90
LCD_FILL_MAX = 1.10
LCD_BORDER_TOLERANCE = 2


# ---------------------------------------------------------------------------
"""                         THERMOMETER EXTRACTION SETTINGS               """
# ---------------------------------------------------------------------------
THERMO_PADDING_FRACTION = 0.05
THERMO_WORK_SIZE = 800
THERMO_CANNY_THRESHOLDS = (30, 90)
THERMO_HOUGH_FRACTIONS = (0.40, 0.30, 0.20, 0.15)
THERMO_MAX_LINES = 20
THERMO_LINE_TOLERANCE_DEGREES = 10.0
THERMO_LENGTH_TO_WIDTH = 5.5
RED_CHANNEL_DIFFERENCE = 25
RED_CHANNEL_MINIMUM = 90


# ---------------------------------------------------------------------------
"""                         OUTPUT SAVING FUNCTIONALITY                   """
# ---------------------------------------------------------------------------
def save_output(output_path, content, output_type="txt"):
	"""Save text or an image to the requested output path."""
	os.makedirs(os.path.dirname(output_path), exist_ok=True)

	if output_type == "txt":
		with open(output_path, "w") as output_file:
			output_file.write(content)
	elif output_type == "image":
		cv2.imwrite(output_path, content)
	else:
		raise ValueError("output_type must be 'txt' or 'image'")



# ==============================================================================
"""                       INPUT & DETECTOR SETUP                             """
#     load detector -> clear previous outputs -> list images -> process images
# ==============================================================================

"""
	Run the Task 1 pipeline on the specified input.
"""
def run_task1(image_path, config):

    #load the trained YOLO model and clear any previous outputs
	detector = helper_load_detector(DETECTOR_PATH)
	helper_clear_old_outputs(OUTPUT_DIR)

    #list all input images and process each one
	for input_path in helper_list_input_images(image_path):
		try:
			helper_process_image(input_path, detector)
		except Exception as error:
			print(f"[task1] {os.path.basename(input_path)} failed: {error}")


"""
    Load the trained YOLO model without downloading or importing it early.
	Steps:
        1. check if the model file exists
        2. import the YOLO class and settings from the ultralytics package
	return: YOLO model object
"""
def helper_load_detector(model_path):
	if not os.path.isfile(model_path):
		raise FileNotFoundError(f"{model_path} is missing.\nObject Dectection Model is needed.")

	from ultralytics import YOLO, settings
	settings.update({"sync": False})
	
	obj_model = YOLO(model_path)
	
	return obj_model


"""
    List all input images in the specified folder or file path.
    Steps:
        1. check if the input is a list or tuple of paths
        2. check if the input is a single file path
        3. if the input is a folder, search for image files with specific extensions
    return: sorted list of image paths based on their numeric order in the filename
"""
def helper_list_input_images(folder):
	
	if isinstance(folder, (list, tuple)):
		image_paths = [os.fspath(path) for path in folder if os.path.isfile(path)]
	elif os.path.isfile(folder):
		image_paths = [folder]
	else:
		image_paths = []
		for extension in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
			image_paths.extend(glob.glob(os.path.join(folder, extension)))

	image_paths = sorted(set(image_paths))
	img_sorted_list = sorted(image_paths, key=lambda path: int(helper_image_number(path) or 0))
	
	return img_sorted_list


"""
    Extract the numeric part of the image filename for sorting.
    Steps:
        1. Get the base filename without extension
        2. Extract and concatenate all digit characters from the filename
    return: string containing the numeric part of the filename
"""
def helper_image_number(path):
	filename = os.path.splitext(os.path.basename(path))[0]
	num_part = "".join(character for character in filename if character.isdigit())
	
	return num_part


"""
    Clear old output files in the specified output directory.
    Steps:
        1. Define lcd*.png andthermo*.png patterns for output files to be cleared
        2. Using glob to find all matching files in the output directory
        3. Remove each matching file
"""
def helper_clear_old_outputs(output_directory):
	for pattern in ("lcd*.png", "thermo*.png"):
		for output_path in glob.glob(os.path.join(output_directory, pattern)):
			os.remove(output_path)



# ===========================================================================
"""                     DEVICE DETECTION                                  """
#   	colour image -> grayscale BGR image -> YOLO predictions 
#       	-> highest-confidence class and bounding box
# ===========================================================================

"""
    Convert a BGR image to grayscale and return a three-channel BGR image.
        1. Convert the input BGR image to grayscale using cv2.cvtColor
        2. Convert the grayscale image back to a three-channel BGR image
	Return: 3-channel BGR image
"""
def prepare_for_detector(bgr_image):
	grayscale = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
	bgr_img = cv2.cvtColor(grayscale, cv2.COLOR_GRAY2BGR)
	
	return bgr_img


"""
    Return the highest-confidence device detection or None.
	Steps:
        1. Prepare the input image for the detector
        2. Run the YOLO detector on the prepared image
        3. If no boxes are detected, return None
        4. Extract the confidences, coordinates, and class IDs from the detected boxes
        5. Find the index of the box with the highest confidence
        6. Extract the coordinates of the best box and round them to integers
        7. Create a detection dictionary containing the class name, confidenc and box coordinates
        8. Print the detection information
	return: detection dictionary or None
"""
def helper_detect_device(detector, bgr_image, image_name=""):

    # prepare the image for the detector and run the model
	predictions = detector.predict(
		source=prepare_for_detector(bgr_image),
		imgsz=DETECT_IMGSZ,
		conf=DETECTION_CONFIDENCE,
		device="cpu",
		verbose=False,
	)
	boxes = predictions[0].boxes

    #check if the object detected; if not, return None
	if boxes is None or len(boxes) == 0:
		print(f"{image_name}: no device detected")
		return None

    #extract the confidences, coordinates, and class IDs from the detected boxes
	confidences = boxes.conf.cpu().numpy()
	coordinates = boxes.xyxy.cpu().numpy()
	class_ids = boxes.cls.cpu().numpy()
	best_index = int(np.argmax(confidences))

    #extract the coordinates of the best box and round them to integers
	x_min, y_min, x_max, y_max = coordinates[best_index]
	detection = {
		"class_name": detector.names[int(class_ids[best_index])],
		"confidence": float(confidences[best_index]),
		"box": (
			int(round(x_min)),
			int(round(y_min)),
			int(round(x_max)),
			int(round(y_max)),
		),
	}
	print(
		f"{image_name}: {detection['class_name']} "
		f"{detection['confidence']:.2f}"
	)
	
	return detection


# ===========================================================================
"""                         LCD EXTRACTION                                """
#  	padded detector box -> Otsu mask -> central LCD blob -> convex hull
#     -> four rough corners -> line-fitted corners -> ordered corners
#           -> geometry checks -> perspective warp
# ===========================================================================

"""
	Pad the detected bounding box with respect to image dimentions.
	Steps:
        1. Extract the coordinates of the bounding box
        2. Calculate the width and height of the bounding box
        3. Calculate the padding amounts based on the padding fraction
    Return: the padded bounding box coordinates
"""
def helper_pad_box(box, image_shape, padding_fraction):
	x_min, y_min, x_max, y_max = box
	image_height, image_width = image_shape[:2]
	x_padding = padding_fraction * (x_max - x_min)
	y_padding = padding_fraction * (y_max - y_min)
	
	coordinate_padded = (
        int(max(0, np.floor(x_min - x_padding))),
        int(max(0, np.floor(y_min - y_padding))),
        int(min(image_width, np.ceil(x_max + x_padding))),
        int(min(image_height, np.ceil(y_max + y_padding))) )

	return coordinate_padded


"""
    Create a filled binary mask for the LCD blob in a padded crop.**
	Steps:
        1. Convert the crop to grayscale and apply Gaussian blur
        2. Apply Otsu's thresholding to separate the LCD from the casing
        3. Perform morphological opening to break thin connections to printed text
        4. Find contours in the binary mask
        5. If no contours are found, return None
        6. Sort the contours by area in descending order
        7. Find the contour that contains the crop center
        8. Create a filled mask for the selected contour
    Return: filled binary mask or None
"""
def helper_create_lcd_mask(crop):

    # convert the crop to grayscale and apply Gaussian blur
	grayscale = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
	blurred = cv2.GaussianBlur(grayscale, (LCD_BLUR_KERNEL, LCD_BLUR_KERNEL), 0)
	_, binary = cv2.threshold( blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU )

    # perform morphological opening
	short_side = min(binary.shape[:2])
	opening_size = max(3, int(round(LCD_OPENING_FRACTION * short_side)))
	opening_kernel = cv2.getStructuringElement( cv2.MORPH_ELLIPSE, (opening_size, opening_size) )
	binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, opening_kernel)

    # find contours in the binary mask
	contours, _ = cv2.findContours( binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	if not contours:
		return None

    # find the contour that contains the crop center
	crop_centre = (binary.shape[1] / 2.0, binary.shape[0] / 2.0)
	contours = sorted(contours, key=cv2.contourArea, reverse=True)
	selected_contour = contours[0]
	for contour in contours:
		if cv2.pointPolygonTest( cv2.convexHull(contour), crop_centre, False ) >= 0:
			selected_contour = contour
			break

    # create a filled mask for the selected contour
	mask = np.zeros_like(binary)
	cv2.drawContours(mask, [selected_contour], -1, 255, cv2.FILLED)
	
	return mask


"""Find and refine four LCD corners from a filled binary mask.
    Steps:
        1. find contours in the binary mask
        2. if no contours are found, return None
        3. select the largest contour and compute its convex hull
        4. approximate the convex hull with a polygon and check for four corners
        5. if four corners are found, refine them using line fitting
        6. if no four corners are found, use the minimum area rectangle as a plan B
    Return: refined corners as a 4x2 array of float32 (or None)
"""
def helper_find_lcd_quad(mask):

    #find contours in the binary mask
	contours, _ = cv2.findContours( mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
	if not contours:
		return None

    #select the largest contour and compute its convex hull
	blob = max(contours, key=cv2.contourArea)
	hull = cv2.convexHull(blob)
	perimeter = cv2.arcLength(hull, True)
	rough_corners = None

    #approximate the convex hull with a polygon and check for four corners
	epsilon = QUAD_EPSILON_START
	while epsilon <= QUAD_EPSILON_STOP + 1e-9:
		approximation = cv2.approxPolyDP(hull, epsilon * perimeter, True)
		if len(approximation) == 4:
			rough_corners = approximation.reshape(4, 2).astype(np.float32)
			break
		if len(approximation) < 4:
			break
		epsilon += QUAD_EPSILON_STEP

	if rough_corners is None:
		# use the minimum area rectangle as a plan B
		rough_corners = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)

	outline = blob.reshape(-1, 2).astype(np.float32)
	refined_corners = helper_refine_lcd_corners(outline, rough_corners)
	
	return refined_corners


"""
    Replace rounded contour corners with intersections of fitted side lines.
	Steps:
        1. For each side of the rough corners, fit a line to the corresponding points
        2. If the side length is too short or not enough points are found, skip the line fitting
        3. Store the fitted lines for each side
        4. For each corner, compute the intersection of the previous and next fitted lines
        5. If the lines are parallel or not enough points are found, keep the rough corner
    Return: refined corners as a 4x2 array of float32
"""
def helper_refine_lcd_corners(outline, rough_corners):

    #for each side of the rough corners, fit a line to the corresponding points
	fitted_lines = []
	for side_index in range(4):
		start = rough_corners[side_index]
		end = rough_corners[(side_index + 1) % 4]
		direction = end - start
		side_length = float(np.linalg.norm(direction))
		if side_length < 1.0:
			fitted_lines.append(None)
			continue
		#normalize the direction vector
		relative_points = outline - start
		position = (relative_points @ direction) / (side_length * side_length)
		distance = np.abs( direction[0] * relative_points[:, 1] - direction[1] * relative_points[:, 0]) / side_length
		side_points = outline[ (position >= 0.2) & (position <= 0.8) & (distance <= 0.05 * side_length)]

        #check if there are enough points to fit a line
		if len(side_points) < 5:
			fitted_lines.append(None)
			continue

		vector_x, vector_y, point_x, point_y = cv2.fitLine( side_points, cv2.DIST_HUBER, 0, 0.01, 0.01 ).ravel()
		fitted_lines.append( (np.array([point_x, point_y]), np.array([vector_x, vector_y])) )

    #for each corner, compute the intersection of the previous and next fitted lines
	refined_corners = rough_corners.copy()
	for corner_index in range(4):
		previous_line = fitted_lines[(corner_index - 1) % 4]
		next_line = fitted_lines[corner_index]
		if previous_line is None or next_line is None:
			continue

		previous_point, previous_direction = previous_line
		next_point, next_direction = next_line
		coefficient_matrix = np.array( [
				[previous_direction[0], -next_direction[0]],
				[previous_direction[1], -next_direction[1]] ])
		if abs(np.linalg.det(coefficient_matrix)) < 1e-6:
			continue

		distance_along_previous, _ = np.linalg.solve( coefficient_matrix, next_point - previous_point )
		refined_corners[corner_index] = ( previous_point + distance_along_previous * previous_direction )

	return refined_corners.astype(np.float32)


"""
    Sort the four corners to a quadrilateral order.
	
	Steps:
        1. Sort points around their centre
        2. Identify the shorter opposite edges
        3. Treat them as the LCD top and bottom
        4. Select the edge with the smaller average y value as the top
        5. Rotate the points into TL, TR, BR, BL order
    Return: ordered corners
"""
def helper_order_lcd_corners(corners):

    #sort points around their centre
	points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
	centre = points.mean(axis=0)
	angles = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
	ordered_by_angle = points[np.argsort(angles)]

	#identify the shorter opposite edges
	edge_lengths = []
	for index in range(4):
		next_index = (index + 1) % 4

		current_point = ordered_by_angle[index]
		next_point = ordered_by_angle[next_index]
		edge_vector = next_point - current_point

		edge_length = np.linalg.norm(edge_vector)
		edge_lengths.append(edge_length)
		
	if edge_lengths[0] + edge_lengths[2] <= edge_lengths[1] + edge_lengths[3]:
		short_edges = (0, 2)
	else:
		short_edges = (1, 3)

	# Select the edge with the smaller average y value as the top
	top_edge = min(
		short_edges,
		key=lambda index: ( ordered_by_angle[index][1] + ordered_by_angle[(index + 1) % 4][1]) / 2.0 
    )

	ordered_corners = np.roll(ordered_by_angle, -top_edge, axis=0)

	return ordered_corners.astype(np.float32)


"""
    Correct the geometric artifacts and crop the LCD.
        1. Calculate the width and height of the quadrilateral
		2. Checks: Aspect ratio, Tilt, Area fraction, Fill, and Border proximity
    Return: True if the quadrilateral passes all checks
"""
def helper_validate_lcd_quad(corners, mask):
	
	top_left, top_right, bottom_right, bottom_left = corners
	crop_height, crop_width = mask.shape[:2]

	width = ( np.linalg.norm(top_right - top_left) + np.linalg.norm(bottom_right - bottom_left)) / 2.0
	height = (np.linalg.norm(bottom_left - top_left) + np.linalg.norm(bottom_right - top_right)) / 2.0
	aspect = width / max(height, 1e-6)
	if not LCD_ASPECT_MIN <= aspect <= LCD_ASPECT_MAX:
		return False

    # Checks: Tilt, Area fraction, Fill, and Border proximity
	tilt = np.degrees(np.arctan2(top_right[1] - top_left[1], top_right[0] - top_left[0]))
	if abs(tilt) > LCD_MAX_TILT_DEGREES:
		return False

	quad_area = cv2.contourArea(corners.astype(np.float32))
	if quad_area / float(crop_height * crop_width) < MIN_QUAD_AREA_FRACTION:
		return False

	fill = cv2.countNonZero(mask) / max(quad_area, 1.0)
	if not LCD_FILL_MIN <= fill <= LCD_FILL_MAX:
		return False

	for x_coordinate, y_coordinate in corners:
		if (
			x_coordinate <= LCD_BORDER_TOLERANCE
			or y_coordinate <= LCD_BORDER_TOLERANCE
			or x_coordinate >= crop_width - 1 - LCD_BORDER_TOLERANCE
			or y_coordinate >= crop_height - 1 - LCD_BORDER_TOLERANCE 
        ): return False

	return True


"""
    Correct the perspective of the LCD and return the crop LCD.
	Steps:
        1. calculate the width and height of the quadrilateral
        2. define the destination points for the perspective transform
        3. compute the perspective transform matrix
        4. apply the perspective warp to the original image
    Return: perspective corrected LCD crop
"""
def helper_warp_quad(bgr_image, corners):
	top_left, top_right, bottom_right, bottom_left = corners
	output_width = max(
		int(round(np.linalg.norm(top_right - top_left))),
		int(round(np.linalg.norm(bottom_right - bottom_left))),
		1 )
	output_height = max(
		int(round(np.linalg.norm(bottom_left - top_left))),
		int(round(np.linalg.norm(bottom_right - top_right))),
		1 )
	destination = np.array(
		[
			[0, 0],
			[output_width - 1, 0],
			[output_width - 1, output_height - 1],
			[0, output_height - 1],
		], dtype=np.float32 )
	transform = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)

    #return the perspective-corrected LCD crop
	perspective_corrected_lcd = cv2.warpPerspective(
        bgr_image,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE )
    
	return perspective_corrected_lcd


"""
    Extract the LCD from the original image using the detector box.
    Steps:
        1. Iterate through the defined padding fractions
        2. Pad the detector box and crop the image
        3. Create a filled binary mask for the LCD blob
        4. Find and refine four LCD corners from the mask
        5. Order the corners and validate the quadrilateral
        6. If valid, warp the quadrilateral to obtain the corrected LCD crop
    Return: corrected LCD crop and a boolean indicator of success
"""
def helper_extract_lcd(bgr_image, detector_box):

    #for each padding fraction, attempt to extract the LCD
	for padding_fraction in LCD_PADDING_FRACTIONS:
		x_min, y_min, x_max, y_max = helper_pad_box( detector_box, bgr_image.shape, padding_fraction )
		crop = bgr_image[y_min:y_max, x_min:x_max]
		if crop.size == 0:
			continue

        #create a filled binary mask for the LCD blob
		mask = helper_create_lcd_mask(crop)
		if mask is None:
			continue
		#find and refine four LCD corners from the mask
		corners = helper_find_lcd_quad(mask)
		if corners is None:
			continue
		#order the corners and validate the quadrilateral
		corners = helper_order_lcd_corners(corners)
		if not helper_validate_lcd_quad(corners, mask):
			continue

        #warp the quadrilateral, and return the corrected LCD crop
		full_image_corners = corners + np.array([x_min, y_min], dtype=np.float32)
		corrected_lcd = helper_warp_quad(bgr_image, full_image_corners)
		
		return corrected_lcd, True

	return None, False


# ===================================================================================
"""                         THERMOMETER EXTRACTION                               """
#     padded detector box -> Canny edges -> Hough lines -> long-axis angle
#     	-> body rectangle from box and known aspect ratio -> vertical warp
#     		-> compare red pixels at both ends -> rotate 180 degrees (if*)
# ===================================================================================
"""
    Estimate the thermometer's long-axis angle.
    Steps:
        1. Convert the cropped image to grayscale and resize if necessary
        2. Apply Gaussian blur and Canny edge detection
        3. Use Hough line transform to detect lines in the edge image
        4. If no lines are detected, return None
        5. Calculate the angles of the detected lines and align them
        6. Compute the average angle using doubled sine and cosine values
    Return: estimated angle in degrees or None
"""
def helper_estimate_thermometer_angle(crop):
	grayscale = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
	scale = THERMO_WORK_SIZE / float(max(grayscale.shape))
	if scale < 1.0:
		grayscale = cv2.resize( grayscale, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA )

	blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
	edges = cv2.Canny(blurred, THERMO_CANNY_THRESHOLDS[0], THERMO_CANNY_THRESHOLDS[1])

    #apply Hough line transform to detect lines in the edge image
	lines = None
	for fraction in THERMO_HOUGH_FRACTIONS:
		vote_threshold = int(fraction * max(grayscale.shape))
		lines = cv2.HoughLines(edges, 1, np.pi / 360, vote_threshold)
		if lines is not None and len(lines) >= 2:
			break
	if lines is None:
		return None

    # Calculate the angles of the detected lines
	directions = lines[:THERMO_MAX_LINES, 0, 1] - np.pi / 2.0
	reference = directions[0]
	differences = np.abs(((directions - reference) + np.pi / 2.0) % np.pi - np.pi / 2.0)
	aligned_directions = directions[differences < np.radians(THERMO_LINE_TOLERANCE_DEGREES)]

    #find the average angle using doubled sine and cosine values
	doubled_cosine = np.mean(np.cos(2.0 * aligned_directions))
	doubled_sine = np.mean(np.sin(2.0 * aligned_directions))
	est_angle = 0.5 * np.degrees(np.arctan2(doubled_sine, doubled_cosine))
	
	return est_angle

"""
    Create a rotated rectangle representing the thermometer body.
    Steps:
        1. Calculate the width and height of the bounding box
        2. Determine the body length and width based on the angle and aspect ratio
        3. Calculate the center of the bounding box
        4. Compute the axis and across vectors based on the angle
    Return: the four corners of the rotated rectangle
"""
def helper_create_thermometer_corners(box, angle_degrees):

    #calculate the width and height of the bounding box
	x_min, y_min, x_max, y_max = box
	box_width = float(x_max - x_min)
	box_height = float(y_max - y_min)

	angle = np.radians(angle_degrees)
	cosine = abs(np.cos(angle))
	sine = abs(np.sin(angle))
	if cosine >= sine:
		body_length = box_width / ( cosine + sine / THERMO_LENGTH_TO_WIDTH )
	else:
		body_length = box_height / ( sine + cosine / THERMO_LENGTH_TO_WIDTH)
	body_width = body_length / THERMO_LENGTH_TO_WIDTH

	centre = np.array([(x_min + x_max) / 2.0, (y_min + y_max) / 2.0])
	axis = np.array([np.cos(angle), np.sin(angle)])
	across = np.array([np.sin(angle), -np.cos(angle)])

    #calculate the four corners
	corners = np.array(
		[
			centre - body_length / 2.0 * axis - body_width / 2.0 * across,
			centre - body_length / 2.0 * axis + body_width / 2.0 * across,
			centre + body_length / 2.0 * axis + body_width / 2.0 * across,
			centre + body_length / 2.0 * axis - body_width / 2.0 * across,
		], dtype=np.float32 )
	
	return corners


"""
    Calculate the fraction of red pixels in a given region.
    Steps:
        1. Extract the blue, green, and red channels from the region
        2. Create a boolean mask for red pixels based on the defined thresholds
        3. Calculate the fraction of red pixels in the region
    Return: fraction of red pixels as a float
"""
def helper_red_fraction(region):
	blue = region[:, :, 0].astype(np.int32)
	green = region[:, :, 1].astype(np.int32)
	red = region[:, :, 2].astype(np.int32)
	red_pixels = ( 
		(red - green > RED_CHANNEL_DIFFERENCE) & 
        (red - blue > RED_CHANNEL_DIFFERENCE) & 
        (red > RED_CHANNEL_MINIMUM))
	
	fraction_red = float(red_pixels.mean())
	
	return fraction_red


"""
    Extract the upright thermometer from the original image using the detector box.
    Steps:
        1. Pad the detector box and crop the image
        2. Estimate the thermometer's long-axis angle
        3. Create a rotated rectangle representing the thermometer body
        4. Warp the quadrilateral to obtain the upright thermometer crop
        5. Compare the fraction of red pixels at the top and bottom of the crop
        6. If the top has more red pixels, rotate the crop by 180 degrees
    Return: upright thermometer crop
"""
def helper_extract_thermometer(bgr_image, detector_box):
	
	#pad the detector box and crop the image
	x_min, y_min, x_max, y_max = helper_pad_box( detector_box, bgr_image.shape, THERMO_PADDING_FRACTION )
	angle = helper_estimate_thermometer_angle( bgr_image[y_min:y_max, x_min:x_max] )
	if angle is None:
		box_width = detector_box[2] - detector_box[0]
		box_height = detector_box[3] - detector_box[1]
		angle = 0.0 if box_width >= box_height else 90.0

    #create a rotated rectangle representing the thermometer body
	corners = helper_create_thermometer_corners(detector_box, angle)
	upright = helper_warp_quad(bgr_image, corners)

	image_height, image_width = upright.shape[:2]
	quarter_height = image_height // 4
	central_start = image_width // 4
	central_end = 3 * image_width // 4
	#compare the fraction of red pixels at the top and bottom of the crop
	top_red = helper_red_fraction( upright[:quarter_height, central_start:central_end])
	bottom_red = helper_red_fraction( upright[image_height - quarter_height :, central_start:central_end])
	if top_red > bottom_red:
		cropped_thermo = cv2.rotate(upright, cv2.ROTATE_180)
	else:
		cropped_thermo = upright

	return cropped_thermo



# ===========================================================================
"""                     IMAGE PROCESSING DECISION                         """
#     read image -> detect device -> confidence gate -> class-specific route
#     -> write a corrected crop for a positive image
# ===========================================================================
"""Apply the Task 1 decision rule to one image.
    Steps:
        1. Read the image from the specified path
        2. Run the device detector on the image
        3. If no device is detected or the confidence is below the minimum threshold, return None
        4. If the detected class is LCD, attempt to extract the LCD crop
        5. If the detected class is Thermometer, extract the upright thermometer crop
        6. Save the extracted crop to the output directory
    Return: path to the saved output image or None
"""
def helper_process_image(image_path, detector):
	
	image_name = os.path.basename(image_path)
	image_number = helper_image_number(image_path)
	bgr_image = cv2.imread(image_path, cv2.IMREAD_COLOR)
	if bgr_image is None:
		print(f"{image_name}: could not read image")
		return None

    #run the device detector on the image and check the confidence level
	detection = helper_detect_device(detector, bgr_image, image_name)
	if detection is None or detection["confidence"] < CONF_MIN:
		return None

	class_name = detection["class_name"]
	detector_box = detection["box"]

    #for LCD class, extract the LCD crop and save it
	if class_name == LCD_CLASS:
		corrected_lcd, geometry_succeeded = helper_extract_lcd(bgr_image, detector_box)
		output_path = os.path.join(OUTPUT_DIR, f"lcd{image_number}.png")
		if geometry_succeeded:
			save_output(output_path, corrected_lcd, "image")
			return output_path

		if detection["confidence"] >= CONF_SURE:
			x_min, y_min, x_max, y_max = helper_pad_box( 
				detector_box, 
                bgr_image.shape, 
                LCD_PADDING_FRACTIONS[0] )
			save_output( output_path, bgr_image[y_min:y_max, x_min:x_max], "image")
			return output_path
		return None

    #for Thermometer class, extract the thermometer crop and save it
	if class_name == THERMO_CLASS:
		upright_thermometer = helper_extract_thermometer(bgr_image, detector_box)
		output_path = os.path.join(OUTPUT_DIR, f"thermo{image_number}.png")
		save_output(output_path, upright_thermometer, "image")
		return output_path

	return None



if __name__ == "__main__":
	
	argument_parser = argparse.ArgumentParser(description= "Run Task 1: Object Detection & Cropping")
	argument_parser.add_argument("images", nargs="+", help="Input directory or image files")
	
	arguments = argument_parser.parse_args()
	if len(arguments.images) > 1:
		input_path = arguments.images
	else:
		input_path = arguments.images[0]
	
	run_task1(input_path, {})