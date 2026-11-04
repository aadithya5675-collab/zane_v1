#INCLUDE branch.py

MM = 0.1   # cm per mm
EXTEND = 33.0          # rods and screw grow this far down, mm
LIFT_MIN = -25.0       # new bottom of the lift's travel, mm (was 0)
REAR_HOLES = [         # (x, y, radius) mm: the front lift's holes, turned half
    (32.0, 195.0, 4.1), (-32.0, 195.0, 4.1), (0.0, 195.0, 6.0),
    (38.0, 182.0, 1.6), (-38.0, 182.0, 1.6), (38.0, 208.0, 1.6), (-38.0, 208.0, 1.6),
    (0.0, 150.0, 4.0), (8.5, 150.0, 1.6), (-8.5, 150.0, 1.6)]


def vi(mm):
    return adsk.core.ValueInput.createByReal(mm * MM)


def pt(x, y, z=0.0):
    return adsk.core.Point3D.create(x * MM, y * MM, z * MM)


def bottom_face(body):
    best = None
    for face in body.faces:
        if isinstance(face.geometry, adsk.core.Plane):
            z = face.boundingBox.minPoint.z
            if best is None or z < best[0]:
                best = (z, face)
    return best[1]


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    rover_comp = design.rootComponent.occurrences.item(0).component
    deck = rover_comp.bRepBodies.itemByName('Body1')

    # 1. The deck: holes for the rods, screw, top-housing screws and the lift
    #    motor at the rear (the front ones stay; they are under the camera).
    sketch = rover_comp.sketches.add(rover_comp.xYConstructionPlane)
    sketch.name = 'Rear lift holes'
    for x, y, r in REAR_HOLES:
        sketch.sketchCurves.sketchCircles.addByCenterRadius(pt(x, y), r * MM)
    profiles = adsk.core.ObjectCollection.create()
    for p in sketch.profiles:
        profiles.add(p)
    cut = rover_comp.features.extrudeFeatures.createInput(
        profiles, adsk.fusion.FeatureOperations.CutFeatureOperation)
    cut.setDistanceExtent(False, vi(100.0))
    cut.participantBodies = [deck]
    feature = rover_comp.features.extrudeFeatures.add(cut)
    feature.name = 'Cut rear lift holes in chassis'
    print('deck faces now', deck.faces.count)

    # 2. Longer guide rods and lead screw: the carriage can go 25 mm lower,
    #    so the bucket lip reaches below the tyres' contact plane and digs.
    tower = rover_comp.occurrences.itemByName('Lift Tower:1').component
    renames = {'Guide Rod L 8x78': 'Guide Rod L 8x111',
               'Guide Rod R 8x78': 'Guide Rod R 8x111',
               'T8x2 Lead Screw (cut 83)': 'T8x2 Lead Screw (cut 116)'}
    for old, new in renames.items():
        body = tower.bRepBodies.itemByName(old)
        face = bottom_face(body)
        ext = tower.features.extrudeFeatures.createInput(
            face, adsk.fusion.FeatureOperations.JoinFeatureOperation)
        ext.setDistanceExtent(False, vi(EXTEND))
        ext.participantBodies = [body]
        feature = tower.features.extrudeFeatures.add(ext)
        feature.name = f'Extend {old} down {EXTEND:.0f} mm'
        body.name = new
        bb = body.boundingBox
        print(new, 'z', round(bb.minPoint.z * 10, 1), '..', round(bb.maxPoint.z * 10, 1))

    # 3. A printed tie plate across the rod ends, carrying a 608ZZ for the
    #    screw's lower end: without it the rods hang 110 mm from one clamp.
    rod = tower.bRepBodies.itemByName('Guide Rod L 8x111').boundingBox
    y_axis = (rod.minPoint.y + rod.maxPoint.y) / 2 / MM          # -195 in its frame
    z_bottom = rod.minPoint.z / MM
    planes = tower.constructionPlanes
    plane_in = planes.createInput()
    plane_in.setByOffset(tower.xYConstructionPlane, vi(z_bottom))
    plane = planes.add(plane_in)
    plane.name = 'Tie plate bottom'
    sk = tower.sketches.add(plane)
    sk.name = 'Rod tie plate'
    sk.sketchCurves.sketchLines.addTwoPointRectangle(
        pt(-50.0, y_axis - 15.0), pt(50.0, y_axis + 15.0))
    ext = tower.features.extrudeFeatures.createInput(
        sk.profiles.item(0), adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    ext.setDistanceExtent(False, vi(8.0))
    plate_feature = tower.features.extrudeFeatures.add(ext)
    plate = plate_feature.bodies.item(0)
    plate.name = 'Rod Tie Plate - bottom (print)'
    plate_feature.name = 'Rod tie plate'
    # rod bores (press fit) and the screw's bearing seat
    holes = tower.sketches.add(plane)
    holes.name = 'Tie plate bores'
    for x in (-32.0, 32.0):
        holes.sketchCurves.sketchCircles.addByCenterRadius(pt(x, y_axis), 4.0 * MM)
    holes.sketchCurves.sketchCircles.addByCenterRadius(pt(0.0, y_axis), 4.25 * MM)
    bores = adsk.core.ObjectCollection.create()
    for p in holes.profiles:
        bores.add(p)
    cut = tower.features.extrudeFeatures.createInput(
        bores, adsk.fusion.FeatureOperations.CutFeatureOperation)
    cut.setDistanceExtent(False, vi(8.0))
    cut.participantBodies = [plate]
    tower.features.extrudeFeatures.add(cut).name = 'Tie plate rod and screw bores'
    top_in = planes.createInput()
    top_in.setByOffset(tower.xYConstructionPlane, vi(z_bottom + 8.0))
    top = planes.add(top_in)
    top.name = 'Tie plate top'
    seat = tower.sketches.add(top)
    seat.name = '608ZZ seat'
    seat.sketchCurves.sketchCircles.addByCenterRadius(pt(0.0, y_axis), 11.05 * MM)
    seat_profiles = adsk.core.ObjectCollection.create()
    for p in seat.profiles:
        seat_profiles.add(p)
    pocket = tower.features.extrudeFeatures.createInput(
        seat_profiles, adsk.fusion.FeatureOperations.CutFeatureOperation)
    pocket.setDistanceExtent(False, vi(-7.0))
    pocket.participantBodies = [plate]
    tower.features.extrudeFeatures.add(pocket).name = '608ZZ seat in tie plate'
    bb = plate.boundingBox
    print('tie plate z', round(bb.minPoint.z * 10, 1), '..', round(bb.maxPoint.z * 10, 1),
          'volume', round(plate.volume * 1000), 'mm3')

    # 4. The lift's travel: now -25 .. +30 mm.
    joint = rover_comp.asBuiltJoints.item(0)
    limits = joint.jointMotion.slideLimits
    limits.isMinimumValueEnabled = True
    limits.minimumValue = LIFT_MIN * MM
    print('lift limits', limits.minimumValue * 10, '..', limits.maximumValue * 10, 'mm')
