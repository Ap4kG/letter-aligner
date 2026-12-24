# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for standalone Letter Aligner (Windows / Linux).

Build from the repository root:
    pyinstaller --noconfirm --clean packaging/letter-aligner.spec
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parent
ICON = ROOT / "packaging" / "icons" / ("icon.ico" if sys.platform == "win32" else "icon.png")

hiddenimports = (
    collect_submodules("uvicorn")
    + collect_submodules("letter_aligner")
    + [
        "server",
        "install_pulse_addon",
        "multipart",
        "python_multipart",
        "anyio",
        "h11",
    ]
)

datas = [
    (str(ROOT / "web"), "web"),
    (str(ROOT / "pulse-addon"), "pulse-addon"),
    (str(ROOT / "checkpoints" / "gpu_base.pt"), "checkpoints"),
    (str(ROOT / "packaging" / "icons" / "icon.png"), "icons"),
]
datas += copy_metadata("letter-aligner")

a = Analysis(
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "PIL",
        "IPython",
        "pytest",
        "piper_tts",
        "soxr",
        "tqdm",
        "edge_tts",
        "torch.utils.tensorboard",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="letter-aligner",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON) if ICON.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="letter-aligner",
)
