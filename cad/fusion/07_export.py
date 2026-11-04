#INCLUDE branch.py
import json
import os

REPO = r'C:\Users\Aadithya\Desktop\zane_v1'   # edit if the repo lives elsewhere
OUT = os.path.join(REPO, 'cad', 'zane_v2_rear_excavator')
PRINTED = {   # body name -> file name (the printed parts of the mechanism)
    'Rod Tie Plate - bottom (print)': 'rod_tie_plate_bottom',
    'Top Housing - rod clamp + bearing (print)': 'top_housing_rod_clamp',
    'Spur Gear m1.5 30T - screw (print)': 'spur_gear_m1.5_30T_screw',
    'Spur Gear m1.5 30T - motor (print)': 'spur_gear_m1.5_30T_motor',
    'Carriage Yoke - one piece (print)': 'carriage_yoke',
}


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    os.makedirs(os.path.join(OUT, 'stl'), exist_ok=True)
    em = design.exportManager
    root = design.rootComponent
    rover = root.occurrences.item(0)

    archive = os.path.join(OUT, 'zane_v2_rear_excavator.f3d')
    em.execute(em.createFusionArchiveExportOptions(archive, root))
    step = os.path.join(OUT, 'zane_v2_rear_excavator.step')
    em.execute(em.createSTEPExportOptions(step, root))
    print('archive', os.path.getsize(archive), 'step', os.path.getsize(step))

    parts = {}
    for occ in rover.childOccurrences:
        stack = [occ]
        while stack:
            o = stack.pop()
            stack.extend(o.childOccurrences)
            for body in o.bRepBodies:
                if body.name in PRINTED:
                    path = os.path.join(OUT, 'stl', PRINTED[body.name] + '.stl')
                    opts = em.createSTLExportOptions(body, path)
                    opts.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementMedium
                    em.execute(opts)
                    bb = body.boundingBox
                    parts[PRINTED[body.name]] = {
                        'body': body.name, 'volume_cm3': round(body.volume, 2),
                        'size_mm': [round((bb.maxPoint.x - bb.minPoint.x) * 10, 1),
                                    round((bb.maxPoint.y - bb.minPoint.y) * 10, 1),
                                    round((bb.maxPoint.z - bb.minPoint.z) * 10, 1)]}
    # every part's volume and box, for the mass budget once weights are in
    inventory = []
    for occ in [rover] + list(rover.childOccurrences):
        if occ is rover:
            bodies = list(rover.bRepBodies)
            name = 'chassis'
        else:
            bodies = []
            stack = [occ]
            while stack:
                o = stack.pop()
                stack.extend(o.childOccurrences)
                bodies.extend(o.bRepBodies)
            name = occ.name
        for body in bodies:
            bb = body.boundingBox
            inventory.append({
                'part': name, 'body': body.name, 'volume_cm3': round(body.volume, 2),
                'material_in_cad': body.material.name if body.material else None,
                'bbox_mm': [round(v * 10, 1) for v in
                            (bb.minPoint.x, bb.minPoint.y, bb.minPoint.z,
                             bb.maxPoint.x, bb.maxPoint.y, bb.maxPoint.z)]})
    with open(os.path.join(OUT, 'parts.json'), 'w') as handle:
        json.dump({'printed': parts, 'all_bodies': inventory}, handle, indent=1)
    print('printed parts', sorted(parts), 'bodies listed', len(inventory))
