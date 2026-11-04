import adsk.core
import adsk.fusion

SOURCE = 'urn:adsk.wipprod:dm.lineage:75VqLf4cSomTxC8JJq7irA'   # Rover Test'27


def run(_context: str):
    app = adsk.core.Application.get()
    source = app.data.findFileById(SOURCE)
    print('source', source.name, 'version', source.versionNumber)
    doc = app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
    design = adsk.fusion.Design.cast(app.activeProduct)
    design.designType = adsk.fusion.DesignTypes.ParametricDesignType
    root = design.rootComponent
    occ = root.occurrences.addByInsert(source, adsk.core.Matrix3D.create(), False)
    print('inserted', occ.name, 'referenced', occ.isReferencedComponent)
    print('doc', doc.name, 'root occurrences', root.occurrences.count,
          'all', root.allOccurrences.count)
    comp = occ.component
    print('component', comp.name, 'bodies', comp.bRepBodies.count,
          'occurrences', comp.occurrences.count, 'joints', comp.asBuiltJoints.count)
    print('timeline', design.timeline.count)
