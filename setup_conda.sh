#!/bin/bash
# Conda Setup Script for Tennis Swing 3D Analysis

echo "🎾 Tennis Swing 3D Analysis - Conda Setup"
echo "=========================================="
echo ""

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "❌ Error: Conda is not installed or not in PATH"
    echo ""
    echo "Please install Miniconda or Anaconda:"
    echo "  https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

conda_version=$(conda --version)
echo "Found: $conda_version"
echo ""

# Create conda environment from environment.yml
echo "Creating conda environment: tennis-3d-analysis"
echo "This may take several minutes..."
conda env create -f environment.yml

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Environment creation failed"
    echo ""
    echo "If the environment already exists, update it with:"
    echo "  conda env update -f environment.yml --prune"
    exit 1
fi

echo ""
echo "✅ Conda environment created successfully!"
echo ""

# Check if Node.js is installed
if command -v node &> /dev/null; then
    node_version=$(node --version)
    echo "Found Node.js $node_version"
    
    # Setup frontend
    echo ""
    echo "Setting up frontend..."
    cd viewer/frontend
    
    echo "Installing Node dependencies..."
    npm install
    
    cd ../..
    echo ""
    echo "✅ Frontend setup complete!"
else
    echo "⚠️  Node.js not found. Frontend setup skipped."
    echo "To set up the web viewer, install Node.js and run:"
    echo "  cd viewer/frontend && npm install"
fi

echo ""
echo "=========================================="
echo "Setup complete! 🎉"
echo ""
echo "To activate the environment:"
echo "  conda activate tennis-3d-analysis"
echo ""
echo "Next steps:"
echo "1. Activate environment: conda activate tennis-3d-analysis"
echo "2. Test installation: python test_system.py"
echo "3. Analyze a video: python main.py path/to/video.mp4"
echo "4. Start web viewer:"
echo "   - Backend: python viewer/app.py"
echo "   - Frontend: cd viewer/frontend && npm start"
echo ""


