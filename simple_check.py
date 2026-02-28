import sys

# Essential packages for Age Group Recognition System
packages = [
    'tensorflow',      # Deep learning framework
    'flask',           # Web framework
    'cv2',             # OpenCV for computer vision
    'numpy',           # Numerical operations
    'PIL',             # Pillow for image processing
    'requests',        # HTTP requests
    'pandas',          # Data processing
    'sklearn',         # Machine learning utilities
    'matplotlib',      # Plotting and visualization
    'seaborn'          # Statistical visualization
]

print("Checking essential dependencies...")
print("=" * 40)

all_ok = True
for package in packages:
    try:
        __import__(package)
        print(f"✅ {package}: OK")
    except ImportError:
        print(f"❌ {package}: MISSING")
        all_ok = False

print("=" * 40)
if all_ok:
    print("🎉 All essential dependencies are installed!")
    print("You can run: python app.py")
else:
    print("⚠️  Some dependencies are missing.")
    print("Run: pip install -r requirements.txt")
    print("Or install missing packages individually.")
