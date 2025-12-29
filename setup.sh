#!/bin/bash
# Setup script for Tennis Swing 3D Analysis

echo "🎾 Tennis Swing 3D Analysis - Setup Script"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Found Python $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install Python dependencies
echo ""
echo "Installing Python dependencies..."
pip install -r requirements.txt

echo ""
echo "✅ Backend setup complete!"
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
echo "Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Test with a video: python main.py path/to/video.mp4"
echo "3. Start web viewer:"
echo "   - Backend: python viewer/app.py"
echo "   - Frontend: cd viewer/frontend && npm start"
echo ""







