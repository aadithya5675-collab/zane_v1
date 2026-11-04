#INCLUDE branch.py
import math
import os

REPO = r'C:\Users\Aadithya\Desktop\zane_v1'   # edit if the repo lives elsewhere
OUT = os.path.join(REPO, 'cad', 'zane_v2_rear_excavator')
# whole-rover meshes, one per pose (7 MB each): for render_stl.py, not git
TMP = os.path.join(os.environ.get('TEMP', OUT), 'zane_v2_poses')
AXIS_Y, AXIS_Z = 288.6, 55.2
POSES = [('stow', 0.0, 0.0), ('dig', -25.0, -35.0), ('carry', 30.0, 75.0),
         ('dump', 30.0, -120.0)]


def pose_matrix(base, lift_mm, deg):
    t = base.copy()
    up = adsk.core.Matrix3D.create()
    up.translation = adsk.core.Vector3D.create(0, 0, lift_mm / 10)
    t.transformBy(up)
    turn = adsk.core.Matrix3D.create()
    turn.setToRotation(math.radians(deg), adsk.core.Vector3D.create(1, 0, 0),
                       adsk.core.Point3D.create(0, AXIS_Y / 10, (AXIS_Z + lift_mm) / 10))
    t.transformBy(turn)
    return t


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    em = design.exportManager
    os.makedirs(TMP, exist_ok=True)
    rover = design.rootComponent.occurrences.item(0)
    lift = rover.component.asBuiltJoints.itemByName('Bucket Lift (lead screw)')
    carriage = rover.childOccurrences.itemByName('Lift Carriage:1')
    bucket = carriage.childOccurrences.itemByName('Bucket v1:1')
    lift.jointMotion.slideValue = 0.0
    base = bucket.transform2.copy()
    # the bucket itself, for fabrication: shell and both side plates
    names = {'Body1': 'bucket_shell', 'Body2': 'bucket_side_plate_a',
             'Body3': 'bucket_side_plate_b'}
    for body in bucket.bRepBodies:
        path = os.path.join(OUT, 'stl', names[body.name] + '.stl')
        opts = em.createSTLExportOptions(body, path)
        opts.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementMedium
        em.execute(opts)
    for name, lift_mm, deg in POSES:
        lift.jointMotion.slideValue = lift_mm / 10
        bucket.transform2 = pose_matrix(base, lift_mm, deg)
        path = os.path.join(TMP, f'{name}.stl')
        opts = em.createSTLExportOptions(design.rootComponent, path)
        opts.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementLow
        opts.isOneFilePerBody = False
        em.execute(opts)
        print(name, os.path.getsize(path))
    lift.jointMotion.slideValue = 0.0
    bucket.transform2 = base
