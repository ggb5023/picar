$ErrorActionPreference = "Stop"

$python = "E:\Miniconda\envs\ml\python.exe"
$conda = "E:\Miniconda\Scripts\conda.exe"

Write-Host "[1/4] Install CPU dlib with conda-forge..."
& $conda install -n ml -c conda-forge dlib=20.0.1=cpu_py311h65327d2_0 click -y

Write-Host "[2/4] Repair numpy and opencv with tested pip wheels..."
& $python -m pip install --force-reinstall numpy==2.4.4 opencv-python==4.13.0.92

Write-Host "[3/4] Install face_recognition runtime packages..."
& $python -m pip install --force-reinstall "setuptools<81"
& $python -m pip install face_recognition_models==0.3.0 face_recognition==1.3.0 --no-deps

Write-Host "[4/4] Verify imports..."
& $python -c "import cv2, dlib, face_recognition; print('opencv', cv2.__version__); print('dlib', dlib.__version__); print('face_recognition ok')"

Write-Host "Environment setup completed."
