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