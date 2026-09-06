#! /bin/bash

set -e 

echo "===========Starting setup for Assignment 1=============="

if ! command -v python3 &> /dev/null
then
    echo "Python3 could not be found. Please install Python3 to continue."
    exit 1
fi


python3 -m venv assignment_1_env 
echo "Activating virtual Environment"
source assignment_1_env/bin/activate

echo "===============================Installing required packages====================================="

echo "Installing required packages"
python -m pip install -U setuptools pip
pip install -r requirements.txt

echo "===============================Detecting CUDA====================================="

if ! command -v nvidia-smi &> /dev/null; then
    echo "nvidia-smi not found. No NVIDIA driver detected."
    echo "Skipping CuPy install - code will fall back to NumPy CPU path."
else
    CUDA_VERSION=$(nvidia-smi 2>/dev/null | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+' | head -1) || CUDA_VERSION=""

    if [ -z "$CUDA_VERSION" ]; then
        echo "Could not parse CUDA version from nvidia-smi output."
        echo "Skipping CuPy install - code will fall back to NumPy CPU path."
    else
        CUDA_MAJOR=$(echo "$CUDA_VERSION" | cut -d. -f1)
        echo "Detected CUDA driver version: $CUDA_VERSION (major=$CUDA_MAJOR)"

        case $CUDA_MAJOR in
            11) CUPY_PKG="cupy-cuda11x" ;;
            12) CUPY_PKG="cupy-cuda12x" ;;
            13) CUPY_PKG="cupy-cuda13x" ;;
            *)
                echo "Unsupported CUDA major version: $CUDA_MAJOR (supported: 11, 12, 13)."
                echo "Skipping CuPy install - code will fall back to NumPy CPU path."
                CUPY_PKG=""
                ;;
        esac

        if [ -n "$CUPY_PKG" ]; then
            echo "Installing $CUPY_PKG (pre-built binary wheel, no CUDA toolkit needed)..."
            pip install "$CUPY_PKG"

            echo "Verifying CuPy install..."
            python -c "import cupy as cp; print('CuPy', cp.__version__, '- device count:', cp.cuda.runtime.getDeviceCount())"
        fi
    fi
fi

echo "Please run source assignment/bin/activate to activate the created environment"

echo "===============================Setup complete====================================="