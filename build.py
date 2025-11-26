#!/usr/bin/env python3
import os
import sys
import subprocess
import shutil
import platform


def clean_build_directories():
    """Remove old build and dist directories"""
    dirs_to_clean = ['build', 'dist', '__pycache__']
    for dir_name in dirs_to_clean:
        if os.path.exists(dir_name):
            print(f"Removing {dir_name}/...")
            shutil.rmtree(dir_name)


def check_files_exist():
    """Verify all required files are present"""
    required_files = [
        'main.py',
        'process_audio.py',
        'sneeze_net.py',
        'main_window.ui',
        'sneeze_detector.spec'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    # Check for .pth file
    pth_files = [f for f in os.listdir('.') if f.endswith('.pth')]
    if not pth_files:
        missing_files.append('*.pth (model file)')
    
    if missing_files:
        print("ERROR: Missing required files:")
        for file in missing_files:
            print(f"  - {file}")
        sys.exit(1)
    
    print("[OK] All required files found")


def build_application():
    """Run PyInstaller to build the application"""
    print("\nBuilding application...")
    print(f"Platform: {platform.system()}")
    print(f"Python: {sys.version}")
    
    try:
        # Run PyInstaller with the spec file
        subprocess.run([
            sys.executable,
            '-m',
            'PyInstaller',
            'sneeze_detector.spec',
            '--clean',
            '--noconfirm'
        ], check=True)
        
        print("\n[OK] Build completed successfully!")
        
        # Show output location
        if platform.system() == 'Darwin':  # macOS
            print(f"\nApplication bundle created at: dist/SneezeDetector.app")
            print("You can run it by double-clicking or with: open dist/SneezeDetector.app")
        else:  # Windows
            print(f"\nExecutable created at: dist/SneezeDetector/SneezeDetector.exe")
            print("You can distribute the entire 'dist/SneezeDetector' folder")
        
    except subprocess.CalledProcessError as e:
        print(f"\n[NO] Build failed with error: {e}")
        sys.exit(1)


def create_distributable():
    """Create a distributable package"""
    print("\nCreating distributable package...")
    
    if platform.system() == 'Darwin':  # macOS
        # Create DMG (requires additional tools)
        print("To create a DMG:")
        print("  1. Install create-dmg: brew install create-dmg")
        print("  2. Run: create-dmg --volname 'Sneeze Detector' --window-pos 200 120 --window-size 600 400 --icon-size 100 --icon 'SneezeDetector.app' 175 120 --hide-extension 'SneezeDetector.app' --app-drop-link 425 120 'SneezeDetector.dmg' 'dist/'")
    else:  # Windows
        # Create ZIP
        import zipfile
        zip_name = 'SneezeDetector_Windows.zip'
        if os.path.exists(zip_name):
            os.remove(zip_name)
        
        print(f"Creating {zip_name}...")
        with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk('dist/SneezeDetector'):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, 'dist')
                    zipf.write(file_path, arcname)
        
        print(f"[OK] Created {zip_name}")


def main():
    print("=" * 60)
    print("Sneeze Detector - Build Script")
    print("=" * 60)
    
    # Check if PyInstaller is installed
    try:
        import PyInstaller
    except ImportError:
        print("\nERROR: PyInstaller not found!")
        print("Install it with: pip install pyinstaller")
        sys.exit(1)
    
    # Clean old builds
    clean_build_directories()
    
    # Check required files
    check_files_exist()
    
    # Build the application
    build_application()
    
    # Create distributable
    create_distributable()
    
    print("\n" + "=" * 60)
    print("Build process completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()