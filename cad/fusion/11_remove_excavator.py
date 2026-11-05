"""Step 11 (2026-11-05): take the excavation mechanism out of the v2 design.

A new excavation and dump mechanism is being designed by a team-mate; until it
arrives the rover is the base vehicle: chassis, drive, LiDAR mount and the
electronics. Removed here, as features in the v2 timeline (Fusion keeps the
earlier versions with the mechanism):

* the lead-screw lift joint, the carriage + servo rigid group, and the
  snapshot that turned the lift to the rear;
* the Lift Tower (rods, screw, gears, JGA25-370 motor, top housing, rod tie
  plate) and the Lift Carriage (yoke, LM8UU, nut, 60 kg-cm servo, bucket),
  with their own features;
* the rear lift holes cut in the deck in step 4;
* the two proposed excavator electronics (lift motor driver, servo BEC) and
  their materials.

The master's original front lift holes are filled by step 12.
"""
#INCLUDE branch.py

MECHANISM = ('Lift Carriage:1', 'Lift Tower:1')
PROPOSED = ('Lift motor driver (proposed)', 'Servo BEC 7.4V 10A (proposed)')


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    root = design.rootComponent
    rover = root.occurrences.item(0)
    comp = rover.component
    done = []

    joint = comp.asBuiltJoints.itemByName('Bucket Lift (lead screw)')
    if joint:
        joint.deleteMe()
        done.append('as-built joint Bucket Lift (lead screw)')

    for occ in list(comp.occurrences):
        if occ.name not in MECHANISM:
            continue
        for group in list(occ.component.rigidGroups):
            name = group.name
            group.deleteMe()
            done.append(f'rigid group {name}')

    for feature in list(comp.features.extrudeFeatures):
        if feature.name == 'Cut rear lift holes in chassis':
            feature.deleteMe()
            done.append('cut: rear lift holes')
    sketch = comp.sketches.itemByName('Rear lift holes')
    if sketch:
        sketch.deleteMe()
        done.append('sketch: rear lift holes')

    for name in MECHANISM:
        occ = comp.occurrences.itemByName(name)
        if occ is None:
            raise RuntimeError(f'{name} not found - nothing done')
        occ.deleteMe()
        done.append(f'occurrence {name}')

    timeline = design.timeline
    for i in range(timeline.count - 1, -1, -1):
        item = timeline.item(i)
        if item.name in ('Position1', 'Tie plate bottom', 'Tie plate top') and item.entity:
            label = item.name
            item.entity.deleteMe()
            done.append(f'timeline {label}')

    elec = [o for o in root.occurrences if o.component.name == 'Electronics & sensors'][0]
    for occ in list(elec.component.occurrences):
        if occ.component.name in PROPOSED:
            name = occ.component.name
            occ.deleteMe()
            done.append(f'electronics {name}')
    for i in range(design.materials.count - 1, -1, -1):
        mat = design.materials.item(i)
        if any(mat.name == f'Zane - {p}' for p in PROPOSED):
            label = mat.name
            try:
                mat.deleteMe()
                done.append(f'material {label}')
            except Exception as err:            # in use or not deletable: harmless
                done.append(f'material {label} kept ({err})')

    print('\n'.join(done))
    bad = [(timeline.item(i).name, timeline.item(i).healthState) for i in range(timeline.count)
           if timeline.item(i).healthState not in (0, 5)]
    print('timeline items', timeline.count, 'unhealthy', bad or 'none')
    print('rover parts', [o.name for o in comp.occurrences])
    print('electronics', [o.component.name for o in elec.component.occurrences])
