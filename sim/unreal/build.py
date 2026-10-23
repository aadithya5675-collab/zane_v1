"""Build the Unreal side of the simulator: once, and after changing its C++
or its materials (sim/unreal/ZaneArena).

    python sim/unreal/build.py              # compile the module, make the materials
    python sim/unreal/build.py --package    # also a standalone ZaneArena.exe
    python sim/unreal/build.py --engine "D:\\Epic\\UE_5.8"

Needs Unreal Engine 5.8 (Epic Games Launcher) and Visual Studio 2026 (MSVC
v145) with the .NET Framework 4.8.1 SDK component.
"""
import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(HERE, 'ZaneArena')
PROJECT = os.path.join(PROJECT_DIR, 'ZaneArena.uproject')


def engine_root(explicit=None):
    """The engine folder (holding Engine/): --engine, $ZANE_UE_ROOT, or the
    newest launcher install."""
    for path in (explicit, os.environ.get('ZANE_UE_ROOT')):
        if path and os.path.isdir(os.path.join(path, 'Engine')):
            return path
    found = sorted(glob.glob(r'C:\Program Files\Epic Games\UE_5.*'))
    if not found:
        sys.exit('Unreal Engine 5 not found: install 5.8 from the Epic Games Launcher, '
                 'or pass --engine <folder holding Engine\\>')
    return found[-1]


def run(cmd, marker=None):
    """Run a step, echoing its output; stop the build if it fails."""
    print('>', ' '.join(f'"{c}"' if ' ' in c else c for c in cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors='replace')
    seen = False
    for line in proc.stdout:
        if marker and marker in line:
            seen = True
        if 'error' in line.lower() or 'warning' in line.lower() or 'zane:' in line \
                or line.startswith(('Building', 'Total', 'Result', '[')):
            print('  ' + line.rstrip())
    if proc.wait() != 0 or (marker and not seen):
        sys.exit(f'step failed (exit {proc.returncode}): {cmd[0]}')


def main():
    """Compile, make the materials, optionally package."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--engine', help='engine folder, e.g. C:\\Program Files\\Epic Games\\UE_5.8')
    parser.add_argument('--package', action='store_true', help='also build ZaneArena.exe')
    parser.add_argument('--skip-compile', action='store_true')
    args = parser.parse_args()
    root = engine_root(args.engine)
    print(f'engine: {root}')
    if not os.path.isdir(r'C:\Program Files (x86)\Windows Kits\NETFXSDK'):
        sys.exit('the .NET Framework SDK is missing: add Microsoft.Net.Component.4.8.1.SDK '
                 'in the Visual Studio Installer (see sim/unreal/README.md)')
    batch = os.path.join(root, 'Engine', 'Build', 'BatchFiles')
    if not args.skip_compile:
        run([os.path.join(batch, 'Build.bat'), 'ZaneArenaEditor', 'Win64', 'Development',
             f'-Project={PROJECT}', '-WaitMutex', '-NoHotReloadFromIDE'])
    run([os.path.join(root, 'Engine', 'Binaries', 'Win64', 'UnrealEditor-Cmd.exe'), PROJECT,
         '-run=pythonscript', f'-script={os.path.join(PROJECT_DIR, "Scripts", "setup_content.py")}',
         '-unattended', '-nosplash', '-nopause', '-stdout', '-FullStdOutLogOutput'],
        marker='ZANE_SETUP_OK')
    if args.package:
        run([os.path.join(batch, 'RunUAT.bat'), 'BuildCookRun', f'-project={PROJECT}',
             '-platform=Win64', '-clientconfig=Development', '-build', '-cook', '-stage',
             '-pak', '-archive', f'-archivedirectory={os.path.join(PROJECT_DIR, "Packaged")}',
             '-unattended', '-utf8output'])
    print('done: python sim/view_unreal.py')


if __name__ == '__main__':
    main()
