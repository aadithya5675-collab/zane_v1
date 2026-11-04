#INCLUDE branch.py
import math

AXIS_Y, AXIS_Z = 288.6, 55.2        # bucket pivot (servo output), mm, at lift 0
GROUND = -12.9                      # tyre contact plane, mm
POSES = [('dig', -25.0, -15.0), ('dig_deep', -25.0, -35.0),
         ('carry', 30.0, 75.0), ('dump', 30.0, -120.0), ('stow', 0.0, 0.0)]


def pose_matrix(base, lift_mm, deg):
    """The bucket's world placement for a lift height and a servo angle:
    where the lift carries it, then turned about the servo axis there."""
    t = base.copy()
    up = adsk.core.Matrix3D.create()
    up.translation = adsk.core.Vector3D.create(0, 0, lift_mm / 10)
    t.transformBy(up)
    turn = adsk.core.Matrix3D.create()
    turn.setToRotation(math.radians(deg), adsk.core.Vector3D.create(1, 0, 0),
                       adsk.core.Point3D.create(0, AXIS_Y / 10, (AXIS_Z + lift_mm) / 10))
    t.transformBy(turn)
    return t


def label(e):
    ctx = e.assemblyContext.fullPathName if e.assemblyContext else ''
    return f'{ctx.split("+")[-1] if ctx else "chassis"}/{e.name}'


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    rover = design.rootComponent.occurrences.item(0)
    lift = rover.component.asBuiltJoints.itemByName('Bucket Lift (lead screw)')
    carriage = rover.childOccurrences.itemByName('Lift Carriage:1')
    bucket = carriage.childOccurrences.itemByName('Bucket v1:1')
    lift.jointMotion.slideValue = 0.0
    base = bucket.transform2.copy()
    others = []
    for body in rover.bRepBodies:
        others.append(body)
    for occ in rover.childOccurrences:
        if occ.name != 'Lift Carriage:1':
            others.append(occ)
    for name, lift_mm, deg in POSES:
        lift.jointMotion.slideValue = lift_mm / 10
        bucket.transform2 = pose_matrix(base, lift_mm, deg)
        bb = bucket.boundingBox
        ents = adsk.core.ObjectCollection.create()
        for item in others + [carriage]:
            ents.add(item)
        inter_in = design.createInterferenceInput(ents)
        inter_in.areCoincidentFacesIncluded = False
        found = design.analyzeInterference(inter_in)
        clashes = []
        for r in found:
            a, b = label(r.entityOne), label(r.entityTwo)
            if any(k in a + b for k in ('Lift Carriage', 'Bucket', 'Servo', 'Lift Tower')):
                clashes.append(f'{a} x {b} {r.interferenceBody.volume * 1000:.0f}mm3')
        print(f'{name}: lift {lift_mm:+.0f} mm, bucket {deg:+.0f} deg -> lowest '
              f'{bb.minPoint.z * 10:.1f} mm ({bb.minPoint.z * 10 - GROUND:+.1f} vs tyre '
              f'contact), top {bb.maxPoint.z * 10:.1f}, back reach y {bb.maxPoint.y * 10:.1f}; '
              f'clashes: {clashes or "none"}')
    lift.jointMotion.slideValue = 0.0
    bucket.transform2 = base
