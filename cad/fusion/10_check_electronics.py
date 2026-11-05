"""Step 10: the electronics against the rest of the rover, in every
mechanism pose (stow, dig, carry, dump): any clash is printed.
Also: the LiDAR's scan plane against everything at the front."""
#INCLUDE branch.py
import math

AXIS_Y, AXIS_Z = 288.6, 55.2
POSES = [('stow', 0.0, 0.0), ('dig', -25.0, -35.0), ('carry', 30.0, 75.0), ('dump', 30.0, -120.0)]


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


def label(e):
    ctx = e.assemblyContext.fullPathName if e.assemblyContext else ''
    return f'{ctx.split("+")[-1] if ctx else "root"}/{e.name}'


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    root = design.rootComponent
    rover = root.occurrences.item(0)
    elec = [o for o in root.occurrences if o.component.name == 'Electronics & sensors'][0]
    lift = rover.component.asBuiltJoints.itemByName('Bucket Lift (lead screw)')
    carriage = rover.childOccurrences.itemByName('Lift Carriage:1')
    bucket = carriage.childOccurrences.itemByName('Bucket v1:1')
    old_slide = lift.jointMotion.slideValue
    base = bucket.transform2.copy()
    ents = adsk.core.ObjectCollection.create()
    for body in rover.bRepBodies:
        ents.add(body)
    for occ in rover.childOccurrences:
        ents.add(occ)
    for occ in elec.childOccurrences:
        ents.add(occ)
    try:
        for name, lift_mm, deg in POSES:
            lift.jointMotion.slideValue = lift_mm / 10
            bucket.transform2 = pose_matrix(base, lift_mm, deg)
            inp = design.createInterferenceInput(ents)
            inp.areCoincidentFacesIncluded = False
            found = design.analyzeInterference(inp)
            clashes = []
            for r in found:
                a, b = label(r.entityOne), label(r.entityTwo)
                if 'Electronics' in r.entityOne.assemblyContext.fullPathName + r.entityTwo.assemblyContext.fullPathName \
                        if r.entityOne.assemblyContext and r.entityTwo.assemblyContext else False:
                    clashes.append(f'{a} x {b} {r.interferenceBody.volume * 1000:.1f} mm3')
                elif any(k in a + b for k in ('LiDAR', 'Webcam', 'Pi', 'Battery', 'ESC', 'GY-521', 'Buck', 'BEC', 'driver')):
                    clashes.append(f'{a} x {b} {r.interferenceBody.volume * 1000:.1f} mm3')
            print(f'{name}: {len(clashes)} clash(es) with electronics', clashes)
    finally:
        lift.jointMotion.slideValue = old_slide
        bucket.transform2 = base
    # the scan plane: anything of the rover crossing it, other than the LiDAR
    plane_z = 206.1
    crossing = []
    for occ in list(rover.childOccurrences) + list(elec.childOccurrences):
        for body in occ.bRepBodies:
            bb = body.boundingBox
            if bb.minPoint.z * 10 < plane_z + 5 and bb.maxPoint.z * 10 > plane_z - 5 and 'LIDAR' not in occ.name.upper():
                crossing.append(f'{occ.name}/{body.name} z {bb.minPoint.z*10:.0f}..{bb.maxPoint.z*10:.0f}')
    for body in rover.bRepBodies:
        bb = body.boundingBox
        if bb.minPoint.z * 10 < plane_z + 5 and bb.maxPoint.z * 10 > plane_z - 5:
            crossing.append(f'chassis/{body.name}')
    print('within 5 mm of the scan plane (z 206):', crossing or 'nothing')
    lo = min(o.boundingBox.minPoint.z for o in elec.childOccurrences) * 10
    print(f'lowest electronics point z {lo:.1f} mm = {lo + 12.9:.1f} mm above the tyre contact plane')
