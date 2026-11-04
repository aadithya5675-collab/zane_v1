#INCLUDE branch.py
import math

ELECTRONICS = ['Body2', 'Body3', 'Body4', 'Body5', 'Body6', 'Body7', 'Body8',
               'Body9', 'Body10', 'Body11', 'Body12']
OLD_BRACKETS = ['Body13', 'Body14']


def half_turn():
    m = adsk.core.Matrix3D.create()
    m.setToRotation(math.pi, adsk.core.Vector3D.create(0, 0, 1),
                    adsk.core.Point3D.create(0, 0, 0))
    return m


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    comp = design.rootComponent.occurrences.item(0).component
    # The fixed bucket brackets from before the lift: the carriage yoke
    # replaced them, and they sit where the carriage moves.
    for name in OLD_BRACKETS:
        feature = comp.features.removeFeatures.add(comp.bRepBodies.itemByName(name))
        feature.name = f'Remove old fixed bucket bracket {name}'
    # The electronics (Pi with cooler, its standoffs, the USB-camera plate)
    # swap ends with the excavator: a half turn about the deck centre.
    bodies = adsk.core.ObjectCollection.create()
    for name in ELECTRONICS:
        bodies.add(comp.bRepBodies.itemByName(name))
    move = comp.features.moveFeatures.createInput2(bodies)
    move.defineAsFreeMove(half_turn())
    feature = comp.features.moveFeatures.add(move)
    feature.name = 'Electronics to the front (half turn)'
    for name in ('Body2', 'Body12'):
        b = comp.bRepBodies.itemByName(name).boundingBox
        print(name, 'now y', round(b.minPoint.y * 10), '..', round(b.maxPoint.y * 10))
    print('bodies left', comp.bRepBodies.count)
