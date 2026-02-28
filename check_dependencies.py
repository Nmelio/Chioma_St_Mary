#!/usr/bin/env python3
"""
Check if required dependencies are installed for the Age Group Recognition System
"""

import sys
import importlib

def check_dependency(package_name, import_name=None):
    """Check if a Python package is installed"""
    if import_name is None:
        import_name = package_name.lower().replace('-', '_')
    
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        return False

def main():
    """Main dependency check function"""
    print("🔍 Checking Dependencies for Age Group Recognition System")
    print("=" * 60)
    
    # Required packages from requirements.txt
    required_packages = [
        ("tensorflow", "tensorflow"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("scikit-learn", "sklearn"),
        ("opencv-python", "cv2"),
        ("Pillow", "PIL"),
        ("Flask", "flask"),
        ("Flask-CORS", "flask_cors"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("datasets", "datasets"),
        ("huggingface-hub", "huggingface_hub"),
        ("requests", "requests"),
        ("python-dotenv", "dotenv")
    ]
    
    installed = []
    missing = []
    
    print("\n📦 Package Status:")
    print("-" * 30)
    
    for package_name, import_name in required_packages:
        if check_dependency(package_name, import_name):
            print(f"✅ {package_name}")
            installed.append(package_name)
        else:
            print(f"❌ {package_name} - MISSING")
            missing.append(package_name)
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 SUMMARY")
    print("=" * 60)
    print(f"Total packages: {len(required_packages)}")
    print(f"Installed: {len(installed)}")
    print(f"Missing: {len(missing)}")
    print(f"Installation rate: {(len(installed)/len(required_packages))*100:.1f}%")
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("\n🔧 To install missing packages, run:")
        print("pip install -r requirements.txt")
        
        # Alternative installation commands
        print("\n🔄 Alternative commands if above doesn't work:")
        print("python -m pip install -r requirements.txt")
        print("python3 -m pip install -r requirements.txt")
        
        return False
    else:
        print("\n🎉 All dependencies are installed!")
        print("✅ System is ready to run.")
        return True

def check_python_version():
    """Check Python version compatibility"""
    print("\n🐍 Python Version Check:")
    print("-" * 30)
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("✅ Python version is compatible (3.8+)")
        return True
    else:
        print("⚠️  Python 3.8+ recommended for best compatibility")
        return False

if __name__ == "__main__":
    print("🚀 Age Group Recognition System - Dependency Checker")
    print("=" * 60)
    
    # Check Python version
    python_ok = check_python_version()
    
    # Check dependencies
    deps_ok = main()
    
    if python_ok and deps_ok:
        print("\n🎯 Ready to start the application!")
        print("Run: python app.py")
    else:
        print("\n❌ Please install missing dependencies before running the application.")
        sys.exit(1)
