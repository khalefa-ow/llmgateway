# -*- mode: python ; coding: utf-8 -*-
# PyInstaller build of llmswitchboard.exe. Run windows\build.ps1, which calls:
#   pyinstaller --noconfirm --clean --distpath dist --workpath build windows\llmswitchboard.spec
import os

from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import collect_all
from PyInstaller.utils.win32 import winmanifest

ROOT = os.path.abspath(os.path.join(SPECPATH, '..'))  # the repository; SPECPATH is this folder

datas = [(os.path.join(ROOT, 'llmswitchboard.example.yaml'), '.'), (os.path.join(ROOT, 'policy.example.yaml'), '.')]
binaries = []
hiddenimports = ['uvicorn.logging', 'uvicorn.loops.auto', 'uvicorn.protocols.http.auto', 'uvicorn.protocols.websockets.auto']
hiddenimports += collect_submodules('llmswitchboard')
hiddenimports += ['python_multipart', 'multipart']  # file uploads (/v1/audio/transcriptions); imported lazily by Starlette
tmp_ret = collect_all('litellm')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('tiktoken')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('tiktoken_ext')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('wandb')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('weave')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
# Local Whisper (local/whisper-<size>): CTranslate2's DLLs, PyAV's FFmpeg, faster-whisper's VAD model.
for package in ('faster_whisper', 'ctranslate2', 'av', 'tokenizers'):
    tmp_ret = collect_all(package)
    datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    [os.path.join(ROOT, 'src', 'llmswitchboard', 'cli.py')],
    pathex=[os.path.join(ROOT, 'src')],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# One console program that never opens a window of its own. Started from a terminal it uses that terminal;
# started at logon it gets no console, so there is no window whose closing would end the tray (and with it
# every gateway). Needs Windows 11 24H2 or later; older versions ignore the setting and show a window.
MANIFEST = winmanifest._DEFAULT_MANIFEST_XML.decode('utf-8').replace(
    '<windowsSettings>',
    '<windowsSettings>\n      <consoleAllocationPolicy xmlns="http://schemas.microsoft.com/SMI/2024/WindowsSettings">'
    'detached</consoleAllocationPolicy>')
if 'consoleAllocationPolicy' not in MANIFEST:
    raise SystemExit('PyInstaller changed its default manifest: update MANIFEST in llmswitchboard.spec')

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='llmswitchboard',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    manifest=MANIFEST,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='llmswitchboard',
)
