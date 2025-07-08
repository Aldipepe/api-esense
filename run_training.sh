#!/bin/bash

echo "==============================================="
echo "ESense SVR Manual Training Script"
echo "==============================================="
echo

echo "Checking Python installation..."
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "Error: Python not found. Please install Python first."
    exit 1
fi

# Use python3 if available, otherwise python
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
    PIP_CMD="pip3"
else
    PYTHON_CMD="python"
    PIP_CMD="pip"
fi

$PYTHON_CMD --version

echo
echo "Installing/updating required packages..."
$PIP_CMD install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "Error: Failed to install packages. Please check your pip installation."
    exit 1
fi

echo
echo "Starting model training..."
echo "==============================================="
echo "Options:"
echo "1. Full training with hyperparameter tuning (recommended but slower)"
echo "2. Quick training with default parameters (faster)"
echo "3. Help - show all available options"
echo "==============================================="
read -p "Please choose an option (1-3): " choice

case $choice in
    1)
        echo "Running full training with hyperparameter tuning..."
        $PYTHON_CMD train_manual.py
        ;;
    2)
        echo "Running quick training with default parameters..."
        $PYTHON_CMD train_manual.py --no-hyperparameter-tuning
        ;;
    3)
        echo "Showing help..."
        $PYTHON_CMD train_manual.py --help
        ;;
    *)
        echo "Invalid choice. Running default training..."
        $PYTHON_CMD train_manual.py
        ;;
esac

echo
echo "==============================================="
echo "Training script completed."
echo "==============================================="