"""Shared preamble: find the v2 design without relying on the active
document (someone else may be using Fusion at the same time).

Since 2026-11-05 the branch is saved as 'Zane v2 - rear excavator'; before
the save it was the unsaved document whose first occurrence is the copy of
the master. Both are recognised."""
import adsk.core
import adsk.fusion

V2_NAME = 'Zane v2 - rear excavator'


def _is_branch(design):
    root = design.rootComponent
    return root.occurrences.count and root.occurrences.item(0).name == "Rover Test'27:1"


def branch_design(app):
    for i in range(app.documents.count):
        doc = app.documents.item(i)
        design = adsk.fusion.Design.cast(
            doc.products.itemByProductType('DesignProductType'))
        if design is None:
            continue
        if doc.name.startswith(V2_NAME) or (not doc.isSaved and _is_branch(design)):
            if _is_branch(design):
                return doc, design
    raise RuntimeError('v2 document not found among the open documents')
