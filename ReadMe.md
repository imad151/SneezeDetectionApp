# Sneeze detector

A desktop app that listens to the microphone and detects sneezes. Audio is sampled at 16 kHz, turned into log-mel features and classified by a small convolutional network in PyTorch (`sneeze_net.py`, weights in `best_model.pth`).

```bash
pip install -r requirements.txt
python main.py
```

The packaged Windows and macOS builds have not been tested.

## Build instructions

This guide will help you build standalone executables for Windows and macOS.

## Prerequisites

### Both Platforms
- Python 3.8 or higher
- All project files in the same directory

### Windows Only
- Visual C++ Redistributable (usually already installed)

### macOS Only
- Xcode Command Line Tools: `xcode-select --install`

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the Application

Simply run:

```bash
python build.py
```

This will:
- Clean old build directories
- Verify all required files are present
- Build the application using PyInstaller
- Create a distributable package

## Manual Build Instructions

If you prefer to build manually:

### Windows

```bash
# Clean previous builds
rmdir /s /q build dist

# Build
pyinstaller sneeze_detector.spec --clean --noconfirm

# The executable will be at: dist/SneezeDetector/SneezeDetector.exe
```

### macOS

```bash
# Clean previous builds
rm -rf build dist

# Build
pyinstaller sneeze_detector.spec --clean --noconfirm

# The app bundle will be at: dist/SneezeDetector.app
```

## Distribution

### Windows
- Distribute the entire `dist/SneezeDetector` folder
- Users can run `SneezeDetector.exe`
- Alternatively, use the generated `SneezeDetector_Windows.zip`

### macOS
- Distribute `dist/SneezeDetector.app`
- Users can drag it to their Applications folder
- **Important**: Users may need to right-click → Open on first run due to Gatekeeper

#### Creating a DMG (macOS)

For a professional installer:

```bash
# Install create-dmg
brew install create-dmg

# Create DMG
create-dmg \
  --volname "Sneeze Detector" \
  --window-pos 200 120 \
  --window-size 600 400 \
  --icon-size 100 \
  --icon "SneezeDetector.app" 175 120 \
  --hide-extension "SneezeDetector.app" \
  --app-drop-link 425 120 \
  "SneezeDetector.dmg" \
  "dist/"
```

## Troubleshooting

### "Module not found" errors
- Make sure all imports in your code use the exact module names
- Add missing modules to `hiddenimports` in the `.spec` file

### Large executable size
- This is normal with PyTorch applications (500MB-2GB)
- PyTorch includes CUDA libraries even if not used
- Consider using CPU-only torch: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu`

### Microphone permissions (macOS)
- Users will be prompted for microphone access on first run
- If denied, they need to enable it in System Preferences → Security & Privacy → Privacy → Microphone

### Windows Defender warnings
- Your app may trigger SmartScreen warnings as it's unsigned
- Users need to click "More info" → "Run anyway"
- To avoid this, sign your executable with a code signing certificate

### Console window showing
- To hide the console window, edit `sneeze_detector.spec`:
  - Change `console=True` to `console=False` in the EXE section
  - Note: This will hide all print statements

## Optimizing Build Size

### Use CPU-only PyTorch
If you don't need CUDA:

```bash
pip uninstall torch torchaudio
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

This can reduce the size by ~1GB.

### Exclude unnecessary modules

Add to the `excludes` list in `.spec` file:
- `'jupyter'`
- `'notebook'`
- `'IPython'`
- `'PIL'` (Not used currently)

## Testing the Build

### Windows
1. Navigate to `dist/SneezeDetector/`
2. Double-click `SneezeDetector.exe`
3. Grant microphone permissions if prompted

### macOS
1. Navigate to `dist/`
2. Double-click `SneezeDetector.app`
3. If you get a security warning:
   - Right-click → Open
   - Click "Open" in the dialog
4. Grant microphone permissions when prompted

## Cross-Platform Building

**Important**: You cannot build for Windows on macOS or vice versa. You need:
- A Windows machine to build the Windows executable
- A macOS machine to build the macOS app bundle

Alternatives:
- Use virtual machines
- Use CI/CD services (GitHub Actions, CircleCI)
- Use cloud build services

## File Structure After Build

```
project/
├── dist/
│   ├── SneezeDetector/          (Windows)
│   │   ├── SneezeDetector.exe
│   │   ├── model.pth
│   │   ├── main_window.ui
│   │   └── [many DLLs and libraries]
│   └── SneezeDetector.app/      (macOS)
│       └── Contents/
│           ├── MacOS/
│           ├── Resources/
│           └── Info.plist
├── build/                        (temporary, can delete)
└── SneezeDetector_Windows.zip   (if created)
```
