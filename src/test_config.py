from config import (
    IMAGE_DIR,
    RESULTS_DIR,
    FACE_MODEL,
    get_image_paths,
    create_result_directories
)

create_result_directories()

print("Image directory:", IMAGE_DIR)
print("Results directory:", RESULTS_DIR)
print("Face model exists:", FACE_MODEL.exists())

print("\nInput images:")

for image_path in get_image_paths():
    print(image_path.name)