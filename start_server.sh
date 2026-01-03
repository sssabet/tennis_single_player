#!/bin/bash
# Start the Tennis Swing 3D Analysis API Server

echo "🎾 Starting Tennis Swing 3D Analysis API Server..."
echo ""

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tennis-3d-analysis

# Check if activation was successful
if [ $? -ne 0 ]; then
    echo "❌ Failed to activate conda environment"
    echo "Please run: conda activate tennis-3d-analysis"
    exit 1
fi

echo "✅ Environment activated: tennis-3d-analysis"
echo ""
echo "Starting server at http://0.0.0.0:8000"
echo "API Documentation: http://0.0.0.0:8000/docs"
echo ""
echo "Press CTRL+C to stop the server"
echo ""

# Start the server
python viewer/app.py








