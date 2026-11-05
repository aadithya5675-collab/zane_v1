"""Step 10: the electronics against the rest of the rover -- any clash is
printed -- and the LiDAR's scan plane against everything on the rover.

(Until 2026-11-05 this also moved the excavator through stow, dig, carry and
dump; the excavator is out of the design until the new mechanism arrives.)"""
#INCLUDE branch.py

SCAN_PLANE_Z = 206.1        # mm: A1M8 base + 30 (step 9)


def label(e):
    ctx = e.assemblyContext.fullPathName if e.assemblyContext else ''
    return f'{ctx.split("+")[-1] if ctx else "root"}/{e.name}'


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    root = design.rootComponent
    rover = root.occurrences.item(0)
    elec = [o for o in root.occurrences if o.component.name == 'Electronics & sensors'][0]
    ents = adsk.core.ObjectCollection.create()
    for body in rover.bRepBodies:
        ents.add(body)
    for occ in list(rover.childOccurrences) + list(elec.childOccurrences):
        ents.add(occ)
    inp = design.createInterferenceInput(ents)
    inp.areCoincidentFacesIncluded = False
    clashes = []
    for r in design.analyzeInterference(inp):
        a, b = label(r.entityOne), label(r.entityTwo)
        paths = ''.join(e.assemblyContext.fullPathName for e in (r.entityOne, r.entityTwo)
                        if e.assemblyContext)
        if 'Electronics' in paths:
            clashes.append(f'{a} x {b} {r.interferenceBody.volume * 1000:.1f} mm3')
    print(f'{len(clashes)} clash(es) with electronics', clashes)

    crossing = []
    for occ in list(rover.childOccurrences) + list(elec.childOccurrences):
        if 'LIDAR' in occ.name.upper():
            continue
        for body in occ.bRepBodies:
            bb = body.boundingBox
            if bb.minPoint.z * 10 < SCAN_PLANE_Z + 5 and bb.maxPoint.z * 10 > SCAN_PLANE_Z - 5:
                crossing.append(f'{occ.name}/{body.name} z {bb.minPoint.z * 10:.0f}..{bb.maxPoint.z * 10:.0f}')
    for body in rover.bRepBodies:
        bb = body.boundingBox
        if bb.minPoint.z * 10 < SCAN_PLANE_Z + 5 and bb.maxPoint.z * 10 > SCAN_PLANE_Z - 5:
            crossing.append(f'chassis/{body.name}')
    print(f'within 5 mm of the scan plane (z {SCAN_PLANE_Z}):', crossing or 'nothing')
    lo = min(o.boundingBox.minPoint.z for o in elec.childOccurrences) * 10
    print(f'lowest electronics point z {lo:.1f} mm = {lo + 12.9:.1f} mm above the tyre contact plane')
    bb = rover.boundingBox
    print('rover outline mm: x %.1f..%.1f  y %.1f..%.1f  z %.1f..%.1f' % tuple(
        v * 10 for v in (bb.minPoint.x, bb.maxPoint.x, bb.minPoint.y, bb.maxPoint.y,
                         bb.minPoint.z, bb.maxPoint.z)))
