#!/usr/bin/env python3
"""
RoadGenius AI - Setup Script

This script handles the installation of the RoadGenius AI package and its dependencies.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path
from setuptools import setup, find_packages

# Check Python version
if sys.version_info < (3, 8):
    print("RoadGenius AI requires Python 3.8 or higher")
    sys.exit(1)

# Check if running on Windows
IS_WINDOWS = platform.system() == 'Windows'

# Define package metadata
PACKAGE_NAME = 'roadgenius'
VERSION = '0.1.0'
DESCRIPTION = 'AI-powered traffic management and simulation system'
LONG_DESCRIPTION = (
    'RoadGenius AI is an advanced traffic management system that uses computer vision, '
    'reinforcement learning, and simulation to model and optimize urban traffic flow.'
)
AUTHOR = 'Your Name'
AUTHOR_EMAIL = 'your.email@example.com'
URL = 'https://github.com/yourusername/roadgenius-ai'
LICENSE = 'MIT'

# Define dependencies
INSTALL_REQUIRES = [
    'numpy>=1.21.0',
    'matplotlib>=3.3.0',
    'opencv-python>=4.5.0',
    'torch>=1.9.0',
    'torchvision>=0.10.0',
    'scikit-learn>=0.24.2',
    'pandas>=1.3.0',
    'scipy>=1.7.0',
    'opencv-python-headless>=4.5.0',
    'Pillow>=8.3.1',
    'imageio>=2.9.0',
    'tensorflow>=2.6.0',
    'stable-baselines3>=1.3.0',
    'gym>=0.21.0',
    'geopandas>=0.9.0',
    'shapely>=1.7.1',
    'rtree>=0.9.7',
    'networkx>=2.6.2',
    'plotly>=5.3.1',
    'seaborn>=0.11.2',
    'ipywidgets>=7.6.5',
    'python-dotenv>=0.19.0',
    'pyyaml>=5.4.1',
    'tqdm>=4.62.0',
]

# Platform-specific dependencies
if IS_WINDOWS:
    INSTALL_REQUIRES.extend([
        'pywin32>=300;platform_system=="Windows"',
    ])

# Development dependencies
EXTRAS_REQUIRE = {
    'dev': [
        'pytest>=6.2.5',
        'pytest-cov>=2.12.1',
        'black>=21.12b0',
        'isort>=5.10.1',
        'mypy>=0.910',
        'pylint>=2.12.2',
        'jupyter>=1.0.0',
        'ipykernel>=6.5.0',
    ],
    'docs': [
        'sphinx>=4.3.0',
        'sphinx-rtd-theme>=1.0.0',
        'sphinx-autodoc-typehints>=1.12.0',
        'nbsphinx>=0.8.8',
    ],
}

# Define package data
PACKAGE_DATA = {
    'roadgenius': [
        'data/*.json',
        'data/maps/*.geojson',
        'data/models/*.pth',
        'data/scenarios/*.yaml',
    ]
}

# Create necessary directories
def create_directories():
    """Create necessary directories for the package."""
    directories = [
        'data',
        'data/maps',
        'data/models',
        'data/scenarios',
        'docs',
        'tests',
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

# Check for MATLAB installation
def check_matlab_installation():
    """Check if MATLAB is installed and accessible."""
    try:
        import matlab.engine
        print("✓ MATLAB Engine for Python is installed")
        return True
    except ImportError:
        print("⚠ MATLAB Engine for Python is not installed")
        print("  To install MATLAB Engine for Python, run:")
        print("  cd matlabroot/extern/engines/python")
        print("  python setup.py install")
        return False

# Install MATLAB Engine for Python
def install_matlab_engine():
    """Install MATLAB Engine for Python."""
    if not IS_WINDOWS:
        print("MATLAB Engine installation is only supported on Windows")
        return False
    
    try:
        import matlab.engine
        print("✓ MATLAB Engine is already installed")
        return True
    except ImportError:
        print("Installing MATLAB Engine for Python...")
        try:
            # This assumes MATLAB is installed in the default location on Windows
            matlab_root = os.environ.get('MATLAB_ROOT', 'C:\\Program Files\\MATLAB')
            matlab_versions = [d for d in os.listdir(matlab_root) if d.startswith('R20')]
            
            if not matlab_versions:
                print("❌ No MATLAB installation found. Please install MATLAB first.")
                return False
            
            # Use the latest MATLAB version
            matlab_version = sorted(matlab_versions)[-1]
            engine_path = os.path.join(matlab_root, matlab_version, 'extern', 'engines', 'python')
            
            if not os.path.exists(engine_path):
                print(f"❌ MATLAB Engine not found at {engine_path}")
                return False
            
            # Change to the MATLAB Engine directory and install
            current_dir = os.getcwd()
            os.chdir(engine_path)
            subprocess.check_call([sys.executable, 'setup.py', 'install'])
            os.chdir(current_dir)
            
            print("✓ MATLAB Engine installed successfully")
            return True
            
        except Exception as e:
            print(f"❌ Failed to install MATLAB Engine: {e}")
            return False

# Main setup function
def main():
    """Main setup function."""
    print(f"Setting up {PACKAGE_NAME} {VERSION}")
    print("=" * 50)
    
    # Create necessary directories
    print("\nCreating directories...")
    create_directories()
    print("✓ Directories created")
    
    # Check MATLAB installation
    print("\nChecking MATLAB installation...")
    if not check_matlab_installation():
        if IS_WINDOWS:
            print("\nAttempting to install MATLAB Engine for Python...")
            if not install_matlab_engine():
                print("\n⚠ MATLAB Engine installation failed. Some features may not work.")
                print("  You can install it manually later by following the instructions at:")
                print("  https://www.mathworks.com/help/matlab/matlab_external/install-the-matlab-engine-for-python.html")
    
    # Install Python dependencies
    print("\nInstalling Python dependencies...")
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'])
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("✓ Dependencies installed")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        sys.exit(1)
    
    # Install the package in development mode
    print("\nInstalling RoadGenius AI package...")
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-e', '.'])
        print("✓ Package installed in development mode")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install package: {e}")
        sys.exit(1)
    
    print("\n✅ Setup completed successfully!")
    print("\nTo get started, you can run:")
    print("  python -m roadgenius.demo  # Run the demo")
    print("  python -m roadgenius.cli   # Use the command-line interface")
    print("  python -m roadgenius.gui   # Launch the graphical user interface")
    print("\nFor development, install additional dependencies with:")
    print("  pip install -e '.[dev]'")
    print("  pip install -e '.[docs]'")

if __name__ == "__main__":
    # Run the setup
    setup(
        name=PACKAGE_NAME,
        version=VERSION,
        description=DESCRIPTION,
        long_description=LONG_DESCRIPTION,
        author=AUTHOR,
        author_email=AUTHOR_EMAIL,
        url=URL,
        license=LICENSE,
        packages=find_packages(include=['roadgenius*']),
        package_data=PACKAGE_DATA,
        install_requires=INSTALL_REQUIRES,
        extras_require=EXTRAS_REQUIRE,
        python_requires='>=3.8',
        entry_points={
            'console_scripts': [
                'roadgenius=roadgenius.cli:main',
            ],
        },
        classifiers=[
            'Development Status :: 3 - Alpha',
            'Intended Audience :: Science/Research',
            'License :: OSI Approved :: MIT License',
            'Programming Language :: Python :: 3.8',
            'Programming Language :: Python :: 3.9',
            'Programming Language :: Python :: 3.10',
            'Topic :: Scientific/Engineering :: Artificial Intelligence',
            'Topic :: Scientific/Engineering :: Visualization',
            'Topic :: Software Development :: Libraries :: Python Modules',
        ],
        keywords=[
            'traffic', 'simulation', 'ai', 'reinforcement-learning',
            'computer-vision', 'autonomous-vehicles', 'smart-cities'
        ],
    )
    
    # Run the main setup
    main()
