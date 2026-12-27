import importlib

packages = {
    "deepface": "deepface",
    "opencv-python": "cv2",
    "numpy": "numpy",
    "pillow": "PIL",
    "streamlit": "streamlit",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
}

print("Checking installed packages...\n")

for pkg_name, import_name in packages.items():
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, "__version__", "Installed (no version attribute)")
        print(f"✅ {pkg_name:<15} -> import {import_name:<12} | Version: {version}")
    except ImportError as e:
        print(f"❌ {pkg_name:<15} -> import {import_name:<12} | Failed: {e}")

