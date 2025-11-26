# -*- mode: python ; coding: utf-8 -*-
import sys
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

# Collect PyQt5 data files
pyqt5_datas = collect_data_files('PyQt5')

# Collect torch and related libraries
torch_hidden_imports = collect_submodules('torch')
torchaudio_hidden_imports = collect_submodules('torchaudio')
from PyInstaller.utils.hooks import collect_dynamic_libs
binaries = collect_dynamic_libs('torch')
a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=binaries,
    datas=[
        ('main_window.ui', '.'),  # Include UI file
        ('*.pth', '.'),  # Include model file
    ] + pyqt5_datas,
    hiddenimports=[
        'PyQt5',
        'PyQt5.QtCore',
        'PyQt5.QtGui',
        'PyQt5.QtWidgets',
        'PyQt5.uic',
        'matplotlib.backends.backend_qtagg',
        'matplotlib.backends.backend_qt5agg',
        'torch',
        'torchaudio',
        'torchaudio.transforms',
        'pyaudio',
        'numpy',
        'sneeze_net',
        'process_audio',
    ] + torch_hidden_imports + torchaudio_hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter',
        'PIL',
        'IPython',
        'jupyter',
        'onnxruntime', 'onnx', 'onnxscript', 'ml_dtypes',
        'torch.distributed', 'torch.distributed.elastic', 'torch.distributed.rpc',
        'torch.testing', 'sympy', 'networkx'
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='SneezeDetector',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # Set to False to hide console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='icon.png' if sys.platform == 'win32' else 'icon.png', 
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='SneezeDetector',
)

# For macOS, create an app bundle
if sys.platform == 'darwin':
    app = BUNDLE(
        coll,
        name='SneezeDetector.app',
        icon='icon.icns',  # Optional: add your icon
        bundle_identifier='com.yourcompany.sneezedetector',
        info_plist={
            'NSPrincipalClass': 'NSApplication',
            'NSHighResolutionCapable': 'True',
            'NSMicrophoneUsageDescription': 'This app needs microphone access to detect sneezes.',
        },
    )