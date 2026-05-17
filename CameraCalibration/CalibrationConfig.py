from pathlib import Path

# Calibration board inner-corner layout.
calibration_size = (8, 6)

BASE_DIR = Path(__file__).resolve().parent

# Captured chessboard photos.
save_path = str(BASE_DIR / 'calibration_images') + '/'

# Camera calibration parameters without extension.
calibration_param_path = str(BASE_DIR / 'calibration_param')
