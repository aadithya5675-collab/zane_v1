"""Step 12 (2026-11-05): fill the master's original front lift holes in the deck.

The master's deck (Body1) came with the lift's hole pattern at the front:
two rod holes (dia 8.2), the lead screw (dia 12), four M3 for the top housing,
and the motor shaft (dia 8) with its two M3. With the excavator removed (step
11) they serve nothing; the new mechanism will bring its own. One sketch on
the deck's underside and one join, so the deck is solid again.
"""
#INCLUDE branch.py

DECK_BOTTOM_MM, DECK_MM = 87.47, 3.03   # measured: the deck is 3.03 mm, not 3
HOLES = [  # (diameter, x, y) in mm, as found in Body1
    (3.2, -38.0, -208.0), (3.2, 38.0, -208.0), (3.2, -38.0, -182.0), (3.2, 38.0, -182.0),
    (8.2, -32.0, -195.0), (12.0, 0.0, -195.0), (8.2, 32.0, -195.0),
    (3.2, -8.5, -150.0), (8.0, 0.0, -150.0), (3.2, 8.5, -150.0),
]


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    rover = design.rootComponent.occurrences.item(0)
    comp = rover.component
    # re-runnable: take out an earlier fill first
    old = comp.features.extrudeFeatures.itemByName('Fill old front lift holes')
    if old:
        old.deleteMe()
    old = comp.sketches.itemByName('Old front lift holes')
    if old:
        old.deleteMe()
    old = comp.constructionPlanes.itemByName('Deck underside')
    if old:
        old.deleteMe()
    deck = comp.bRepBodies.itemByName('Body1')
    before = deck.volume

    planes = comp.constructionPlanes
    plane_in = planes.createInput()
    plane_in.setByOffset(comp.xYConstructionPlane,
                         adsk.core.ValueInput.createByReal(DECK_BOTTOM_MM / 10))
    plane = planes.add(plane_in)
    plane.name = 'Deck underside'
    sketch = comp.sketches.add(plane)
    sketch.name = 'Old front lift holes'
    for dia, x, y in HOLES:
        centre = sketch.modelToSketchSpace(adsk.core.Point3D.create(x / 10, y / 10, DECK_BOTTOM_MM / 10))
        sketch.sketchCurves.sketchCircles.addByCenterRadius(centre, dia / 20)
    profiles = adsk.core.ObjectCollection.create()
    for i in range(sketch.profiles.count):
        profiles.add(sketch.profiles.item(i))
    if profiles.count != len(HOLES):
        raise RuntimeError(f'{profiles.count} profiles for {len(HOLES)} holes - nothing done')
    extrudes = comp.features.extrudeFeatures
    ext_in = extrudes.createInput(profiles, adsk.fusion.FeatureOperations.JoinFeatureOperation)
    ext_in.setDistanceExtent(False, adsk.core.ValueInput.createByReal(DECK_MM / 10))
    ext_in.participantBodies = [deck]
    feature = extrudes.add(ext_in)
    feature.name = 'Fill old front lift holes'
    plane.isLightBulbOn = False

    holes_left = [f for f in deck.faces if f.geometry.objectType.endswith('Cylinder')]
    added = (deck.volume - before) * 1000          # mm3
    print(f'filled {len(HOLES)} holes, deck volume +{added:.0f} mm3 vs the original deck, '
          f'round faces left in the deck: {len(holes_left)}')
    tl = design.timeline
    bad = [tl.item(i).name for i in range(tl.count) if tl.item(i).healthState not in (0, 5)]
    print('unhealthy timeline items:', bad or 'none')
