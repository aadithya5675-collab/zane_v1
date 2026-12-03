"""Fetch the public datasets into C:/Users/Aadithya/zane_ml/datasets/<name>/.

Keys are never passed on the command line: ROBOFLOW_API_KEY from the user's
environment (or the Windows registry, for a shell opened before setx) and
~/.kaggle/kaggle.json. Prints each source's licence as Roboflow/Kaggle report it.

    python sim/vision/download.py
"""
import os
import sys

OUT = r'C:\Users\Aadithya\zane_ml\datasets'
ROBOFLOW = [  # (workspace, project); latest version is taken
    ('jeevanathan', 'heap-detection'),
    ('ali-alsamty-vpw3s', 'saudi_improvement_eye'),
    ('ritesh-laf7m', 'mars-rocks-detection'),        # rover-view Mars rocks
    ('nakshatra-desai', 'stockpile-detection'),     # coal stockpiles -> heap
    ('mars-rover-uwcnv', 'ai4mars-selected-6dhbj'),  # Mars navcam rocks, public domain
    ('origincar', 'obstacle-eoxoy'),                 # v6 obstacles: cones, robot camera
    ('yahias-workspace-w1i3v', 'obstacle-hnb4o'),    # road barrels
    ('ucsd-dsc190', 'obstacle-detection-j5gdo'),     # robot cars, floor camera
    ('car-vghth', 'concrete-block-detection-xk2dr'), # kerbs / concrete blocks
    ('abhishek-amlid', 'rover-kvctr'),               # cubes, cylinders on a floor
] + [tuple(a.split('/')) for a in sys.argv[1:]]   # extra workspace/project args
KAGGLE = ['shuaebnixon/tregional-construction-sand-image-dataset',
          'romainpessia/artificial-lunar-rocky-landscape-dataset']  # 5.4 GB: ground-level lunar renders + rock boxes


def roboflow_key():
    key = os.environ.get('ROBOFLOW_API_KEY')
    if not key and os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as k:
            key = winreg.QueryValueEx(k, 'ROBOFLOW_API_KEY')[0]
    if not key:
        sys.exit('ROBOFLOW_API_KEY is not set')
    return key


def main():
    os.makedirs(OUT, exist_ok=True)
    import roboflow
    rf = roboflow.Roboflow(api_key=roboflow_key())
    for ws, name in ROBOFLOW:
        dest = os.path.join(OUT, name)
        if os.path.isdir(dest):
            print('have', name)
            continue
        try:
            project = rf.workspace(ws).project(name)
            version = max(project.versions(), key=lambda v: int(str(v.version).split('/')[-1]))
            print(f'{ws}/{name}: v{version.version}, licence: {getattr(project, "license", "?")}, '
                  f'classes: {getattr(project, "classes", "?")}')
            version.download('yolov11', location=dest)
        except Exception as e:                   # no downloadable version, removed, ...: skip it
            print(f'{ws}/{name}: SKIPPED ({type(e).__name__}: {str(e)[:120]})')
    import kaggle
    kaggle.api.authenticate()
    for ref in KAGGLE:
        dest = os.path.join(OUT, ref.split('/')[1])
        if os.path.isdir(dest):
            print('have', ref)
            continue
        meta = kaggle.api.dataset_metadata(ref, path=None) if hasattr(kaggle.api, 'dataset_metadata') else None
        print(ref, 'metadata:', meta)
        kaggle.api.dataset_download_files(ref, path=dest, unzip=True)


if __name__ == '__main__':
    main()
