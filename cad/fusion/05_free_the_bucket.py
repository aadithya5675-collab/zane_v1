"""Step 5: the servo stays fixed to the carriage, the bucket may turn.

The master grouped carriage, servo and bucket rigidly, so the bucket could
not rotate. The revolute joint itself (bucket on the servo axis, +/-135 deg)
is best added in Fusion's UI: through the API it failed on this nested
assembly while the branch was not the active document.
"""
#INCLUDE branch.py


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    comp = design.rootComponent.occurrences.item(0).component
    carriage = comp.occurrences.itemByName('Lift Carriage:1')
    names = [rg.name for rg in comp.rigidGroups]
    for rg in list(comp.rigidGroups):
        rg.deleteMe()
    group = adsk.core.ObjectCollection.create()
    group.add(carriage)
    group.add(carriage.childOccurrences.itemByName('60 Kg Servo v1:1'))
    rigid = comp.rigidGroups.add(group, False)
    rigid.name = 'Lift Carriage + Servo'
    print('in', doc.name, '(active:', app.activeDocument == doc, ') replaced', names,
          'with', rigid.name, [o.name for o in rigid.occurrences])
