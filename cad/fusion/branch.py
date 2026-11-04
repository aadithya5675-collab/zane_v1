"""Shared preamble: find the branch design without relying on the active
document (someone else may be using Fusion at the same time)."""
import adsk.core
import adsk.fusion


def branch_design(app):
    for i in range(app.documents.count):
        doc = app.documents.item(i)
        if doc.isSaved:
            continue
        design = adsk.fusion.Design.cast(
            doc.products.itemByProductType('DesignProductType'))
        root = design.rootComponent
        if root.occurrences.count and root.occurrences.item(0).name == "Rover Test'27:1":
            return doc, design
    raise RuntimeError('branch document not found')
