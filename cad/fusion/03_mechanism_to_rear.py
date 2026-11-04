#INCLUDE branch.py
import math

MECHANISM = ['Lift Tower:1', 'Lift Carriage:1']


def half_turn():
    m = adsk.core.Matrix3D.create()
    m.setToRotation(math.pi, adsk.core.Vector3D.create(0, 0, 1),
                    adsk.core.Point3D.create(0, 0, 0))
    return m


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    rover = design.rootComponent.occurrences.item(0)
    # The lift tower and the carriage with servo and bucket: the same parts,
    # turned half about the deck centre, so the bucket faces back.
    for name in MECHANISM:
        occ = rover.childOccurrences.itemByName(name)     # proxy from root
        t = occ.transform2
        t.transformBy(half_turn())
        occ.transform2 = t
        bb = occ.boundingBox
        print('moved', name, 'bbox y', round(bb.minPoint.y * 10, 1), '..',
              round(bb.maxPoint.y * 10, 1))
    snapshot = design.snapshots.add()
    print('position captured', snapshot is not None)
    print('timeline', design.timeline.count)
