# Author: Nur Majid
# Last Modified: 2026-10-01
#
#(TASK 1) TRAINING Offline: fine-tune COCO-trained WEIGHTS in YOLOv8n for two classes (BPM and thermometer).
#
#   Input :  The path to the source YOLO data.yaml file.
#   Output:  The trained best checkpoint is exported to data/task1_yolov8n.pt.

#The pipeline:
'''
	1. Read command-line training settings.
	2. Resolve the dataset and work-folder paths.
	3. Read the source dataset YAML and class names.
	4. Create [or reuse] a grayscale, median-filtered training copy. (optimisation)
	5. Write a self-contained YAML for that training copy.
	6. Load COCO-pretrained YOLOv8n weights.
	7. Train the detector with the configured augmentation and optimization settings.
	8. Restore the original working directory after training.
	9. Export the best checkpoint to data/task1_yolov8n.pt.
'''



import argparse
import glob
import os
import shutil


DEFAULT_DATA_YAML = "task1_dataset/data.yaml"
BASE_WEIGHTS = "yolov8n.pt"
RUN_NAME = "detector"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DETECTOR_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "yolov8n.pt")

TRAIN_ARGUMENTS = {
	"epochs": 60,
	"patience": 20,
	"imgsz": 640,
	"batch": 16,
	"degrees": 0.0,
	"fliplr": 0.5, 
	"mosaic": 1.0,
	"hsv_h": 0.0,
	"hsv_s": 0.0,
	"hsv_v": 0.4,
	"seed": 0,
	"deterministic": True,
	"plots": True
}

"""
	Read training options from the command line.
	Steps:
		1. Create an argument parser with a description
		2. Add arguments for dataset, work-folder, optimization, device, and rebuild
		3. Parse the command-line arguments 
	Return the parsed arguments as an argparse.Namespace object
"""
def get_training_arguments():

	parser = argparse.ArgumentParser(description="Train the Task 1 YOLOv8n detector.")
	parser.add_argument("--data", default=DEFAULT_DATA_YAML, help="Path to the source YOLO data.yaml")
	parser.add_argument("--work", default=None, help="Training work folder; defaults to <dataset>_work")
	parser.add_argument("--epochs", type=int, default=TRAIN_ARGUMENTS["epochs"])
	parser.add_argument("--batch", type=int, default=TRAIN_ARGUMENTS["batch"])
	parser.add_argument("--device", default=None, help="CUDA device such as 0, or cpu")
	parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
	parser.add_argument("--name", default=RUN_NAME)
	parser.add_argument("--rebuild", action="store_true", help="Rebuild the preprocessed training copy")

	return parser.parse_args()


"""
	Resolve dataset split folders and class names from a YOLO YAML file.

	Steps:
		1. Load the YAML file using PyYAML
		2. Determine the dataset root directory based on the YAML path or listed path
		3. For each split (train, val, test), check if the directory exists
		4. Collect the absolute paths for each split in a dictionary
		5. Extract class names from the YAML

	Returns:
		- split_paths: Dictionary with keys 'train', 'val', 'test' and their corresponding absolute paths (or None if not found)
		- class_names: list of class names
"""
def helper_read_data_yaml(data_yaml):
	import yaml

	with open(data_yaml, "r") as file:
		config = yaml.safe_load(file)

	#determine the dataset root directory
	yaml_folder = os.path.dirname(os.path.abspath(data_yaml))
	dataset_root = yaml_folder
	listed_root = config.get("path")
	if listed_root:
		candidate = listed_root if os.path.isabs(listed_root) else os.path.join(yaml_folder, listed_root)
		if os.path.isdir(candidate):
			dataset_root = os.path.abspath(candidate)

	#find the paths for each split
	split_paths = {}
	for split_name in ("train", "val", "test"):
		split_value = config.get(split_name)
		split_paths[split_name] = None
		if not split_value:
			continue

		candidates = [os.path.join(dataset_root, split_value)]
		if split_value.startswith("../"):
			candidates.append(os.path.join(dataset_root, split_value[3:]))
		for candidate in candidates:
			if os.path.isdir(candidate):
				split_paths[split_name] = os.path.abspath(candidate)
				break

	#extract class names
	class_names = config["names"]
	if isinstance(class_names, dict):
		class_names = [class_names[index] for index in sorted(class_names)]

	return split_paths, list(class_names)


"""
	Find the labels directory corresponding to an images directory.

	Steps:
		1. Split the images_directory path into head, sep, and tail using rpartition
		2. Replace the final "images" component with "labels"

	Returns:
		- The resulting directory path
"""
def helper_labels_directory(images_directory):
	head, _, tail = images_directory.rpartition(os.sep + "images")
	directory_path = head + os.sep + "labels" + tail

	return directory_path


"""
	Return sorted image paths in one directory.

	Steps:
		1. list all files in the specified directory
		2. filter the files to include only those with supported image extensions
		3. sort the filtered filenames
		4. join each filename with the directory path to get full paths
	Returns:
		- list of full paths to the images in the directory
"""
def helper_list_images(directory):
	list_of_files = []
	for filename in sorted(os.listdir(directory)):
		if filename.lower().endswith(IMAGE_EXTENSIONS):
			list_of_files.append(os.path.join(directory, filename))

	return list_of_files


"""
	Create the preprocessed dataset consumed by YOLO.

	Steps:
		1. count the number of source images across all splits
		2. count the number of already copied images in the work directory
		3. If rebuild is False and counts match, return existing YAML path
		4. For each split (train, val, test):
			a. Create output image and label directories in the work folder
			b. For each source image:
				i. Read the image using OpenCV
				ii. Convert to grayscale and apply median filtering
				iii. Save the processed image to the output directory
				iv. Copy the corresponding label file if it exists
		5. write a new YAML file in the work directory with absolute paths to images and labels

		Returns:
			- path to the generated YAML file
"""
def prepare_training_data(split_paths, class_names, work_directory, rebuild=False):
	import cv2
	import yaml

	#count the number of source images and copied images
	output_yaml = os.path.join(work_directory, "data.yaml")
	source_count = sum(
		len(helper_list_images(directory))
		for directory in split_paths.values()
		if directory
	)
	copied_count = len(glob.glob(os.path.join(work_directory, "images", "*", "*.png")))
	if not rebuild and os.path.isfile(output_yaml) and copied_count == source_count:
		return output_yaml

	#create the preprocessed dataset
	for split_name, source_directory in split_paths.items():
		if source_directory is None:
			continue

		output_image_directory = os.path.join(work_directory, "images", split_name)
		output_label_directory = os.path.join(work_directory, "labels", split_name)
		shutil.rmtree(output_image_directory, ignore_errors=True)
		shutil.rmtree(output_label_directory, ignore_errors=True)
		os.makedirs(output_image_directory, exist_ok=True)
		os.makedirs(output_label_directory, exist_ok=True)

		#find the corresponding labels directory for the source images
		source_label_directory = helper_labels_directory(source_directory)
		for image_path in helper_list_images(source_directory):
			stem = os.path.splitext(os.path.basename(image_path))[0]
			image = cv2.imread(image_path, cv2.IMREAD_COLOR)
			if image is None:
				continue

			grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
			filtered = cv2.medianBlur(grayscale, 3)
			cv2.imwrite(os.path.join(output_image_directory, stem + ".png"), filtered)

			source_label = os.path.join(source_label_directory, stem + ".txt")
			if os.path.isfile(source_label):
				shutil.copy(source_label, os.path.join(output_label_directory, stem + ".txt"))

	#write the new YAML file with absolute paths
	config = {
		"path": os.path.abspath(work_directory),
		"train": "images/train",
		"val": "images/val",
		"names": {index: name for index, name in enumerate(class_names)},
	}
	if split_paths.get("test"):
		config["test"] = "images/test"
	with open(output_yaml, "w") as file:
		yaml.safe_dump(config, file, sort_keys=False)


	return output_yaml


"""
	Fine-tune YOLOv8n on the prepared dataset.

	Steps:
		1. disable Ultralytics usage synchronization
		2. change the current working directory to the specified work_directory
		3. load the YOLO model from the base weights file
		4. update training arguments with user-specified values
		5. Train the model using the provided training YAML and arguments
		6. retrieve the path to the best checkpoint after training
		7. restore the original working directory
	Returns:
		- path to the best checkpoint file after training
"""
def train_detector(training_yaml, work_directory, arguments):

	from ultralytics import YOLO, settings

	#disable Ultralytics usage synchronization to avoid unnecessary network calls
	settings.update({"sync": False, "wandb": False})
	original_directory = os.getcwd()
	os.chdir(work_directory)

	#train the model and retrieve the best checkpoint
	try:
		model = YOLO(os.path.join(work_directory, BASE_WEIGHTS))
		train_arguments = dict(TRAIN_ARGUMENTS)
		train_arguments.update(
			epochs=arguments.epochs,
			batch=arguments.batch,
			device=arguments.device,
			workers=arguments.workers,
		)
		model.train(
			data=training_yaml,
			project=os.path.join(work_directory, "runs"),
			name=arguments.name,
			**train_arguments,
		)
		best_checkpoint = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")

	finally:
		os.chdir(original_directory)

	return best_checkpoint


"""
	Copy the trained best checkpoint to the detector runtime location.

	Steps:
		1. Create the destination directory if it does not exist
		2. Copy the best checkpoint file to the destination path.
	
	Returns:
		- path to the destination file
"""
def export_weights(best_checkpoint, destination):

	os.makedirs(os.path.dirname(destination), exist_ok=True)
	#Copy the best checkpoint to the destination path
	shutil.copy(best_checkpoint, destination)

	return destination


"""
	PIPELINE:
		1. Parse command-line arguments1
		2. Prepare the dataset for YOLO training
		3. Train YOLOv8n on the prepared dataset
		4. Export the best weights
"""
def main():
	arguments = get_training_arguments()

	#Determine the device to use for training (GPU or CPU)
	if arguments.device is None:
		import torch
		if torch.cuda.is_available():
			arguments.device = "0"
		else:
			arguments.device = "cpu"


	dataset_directory = os.path.dirname(os.path.abspath(arguments.data))
	work_directory = os.path.abspath(arguments.work or dataset_directory.rstrip(os.sep) + "_work")
	os.makedirs(work_directory, exist_ok=True)

	#read the dataset YAML and prepare the training data
	split_paths, class_names = helper_read_data_yaml(arguments.data)
	training_yaml = prepare_training_data(
		split_paths,
		class_names,
		work_directory,
		arguments.rebuild,
	)
	best_checkpoint = train_detector(training_yaml, work_directory, arguments)
	export_weights(best_checkpoint, DETECTOR_PATH)


if __name__ == "__main__":
	main()