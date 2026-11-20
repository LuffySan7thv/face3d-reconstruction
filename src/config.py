from pathlib import Path

# مسیر اصلی پروژه
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# مسیر پوشه ها
IMAGE_DIR = PROJECT_ROOT / "images" / "multiview"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# مدل استخراج نقاط چهره
FACE_MODEL = MODEL_DIR / "face_landmarker.task"

# پوشه های خروجی
LANDMARKS_DIR = RESULTS_DIR / "multiview"
GEOMETRY_DIR = RESULTS_DIR / "geometry"
NUMERICAL_DIR = RESULTS_DIR / "numerical"
RECONSTRUCTION_DIR = RESULTS_DIR / "reconstruction"

# فرمت های قابل قبول تصویر
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def get_image_paths():
    """دریافت خودکار تمام تصاویر ورودی"""

    return sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )


def create_result_directories():
    """ساخت پوشه های خروجی در صورت نیاز"""

    for directory in [
        LANDMARKS_DIR,
        GEOMETRY_DIR,
        NUMERICAL_DIR,
        RECONSTRUCTION_DIR
    ]:
        directory.mkdir(parents=True, exist_ok=True)

