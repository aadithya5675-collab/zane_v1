"""Step 9: every electronic part and sensor, as a real-size model in the v2 design.

The master had only two labelled pads ('Raspberry Pi with Cooler', 'USB CAM')
and an empty LiDAR tube. This adds, under one new component 'Electronics &
sensors', each part as its own component at its datasheet size (envelopes:
the outline and the parts that stick out, not every pin), with a material
whose density gives the part its real (or estimated) mass, so Fusion's mass
properties for these parts mean something.

Frame (the rover's, mm): X across, Y along with the FRONT at -Y (camera end,
v2), Z up; tyre contact plane z = -12.9, deck top z = 90.5, underside 87.5.
Facing forward (-Y), the rover's right is -X.

Placement decisions (see cad/README.md, 'Electronics and sensors'):
* LiDAR scan plane ~ base + 30 mm (as the sim: top - 25). The webcam stands
  200 mm in front of the LiDAR, so it is kept wholly BELOW the scan plane
  (its top ~20 mm under it): nothing at the front crosses the plane.
* Battery and both ESCs under the deck, between the axles: low centre of
  mass, and the deck top stays clear for the LiDAR.
* The 5 A buck right beside the Pi: the shortest 5 V lead (the Pi already
  reports undervoltage).
* Lift-motor driver and servo BEC are PROPOSED: the excavator is not wired on
  the real rover yet; they sit by the lift, clear of the carriage's travel.
"""
#INCLUDE branch.py
import json
import math

MM = 0.1        # Fusion's internal unit is cm
REBUILD = False # True: delete the group first and build it again

# name: (mass g, mass source)
MASSES = {
    'RPLIDAR A1M8': (170, 'Slamtec A1M8 datasheet'),
    'LiDAR adapter plate (print)': (None, 'PETG, from volume'),
    'LiDAR USB adapter board': (8, 'estimate'),
    'Raspberry Pi 5 4GB + Active Cooler': (64, 'Pi 5 ~46 g + Active Cooler ~18 g (estimate)'),
    'Pi standoffs M2.5x6 brass x4': (None, 'brass, from volume'),
    'Webcam Lenovo FHD': (77, 'estimate - weigh it'),
    'Webcam bracket (print)': (None, 'PETG, from volume'),
    'GY-521 MPU6050': (5, 'estimate'),
    'Battery 6S 3500mAh LiPo': (550, 'estimate for a 6S 3500 mAh pack - weigh it'),
    'ESC right (GPIO 12)': (50, 'estimate - brushed ESC, model to confirm'),
    'ESC left (GPIO 13)': (50, 'estimate - brushed ESC, model to confirm'),
    'Buck 5V 5A (Pi supply)': (30, 'estimate'),
    'Lift motor driver (proposed)': (30, 'estimate - MD10C-class 10 A driver'),
    'Servo BEC 7.4V 10A (proposed)': (25, 'estimate'),
}
DENSITY = {'PETG': 1270.0, 'brass': 8500.0}

COL = {
    'black': 'Plastic - Matte (Black)', 'dark': 'Paint - Enamel Glossy (Dark Grey)',
    'grey': 'Plastic - Matte (Gray)', 'green': 'Plastic - Glossy (Green)',
    'blue': 'Plastic - Matte (Blue)', 'red': 'Plastic - Matte (Red)',
    'yellow': 'Plastic - Matte (Yellow)', 'white': 'Plastic - Matte (White)',
    'brass': 'Brass - Polished', 'alu': 'Aluminum - Anodized Rough (Grey)',
    'print': 'Plastic - Glossy (Grey)',
}


def P(x, y, z):
    return adsk.core.Point3D.create(x * MM, y * MM, z * MM)


def V(x, y, z):
    return adsk.core.Vector3D.create(x, y, z)


class Part:
    def __init__(self, parent, name):
        occ = parent.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        occ.component.name = name
        self.name, self.occ, self.comp = name, occ, occ.component
        self.items = []          # (body name, temporary body, colour)
        self.tbm = adsk.fusion.TemporaryBRepManager.get()

    def box(self, label, x0, y0, z0, x1, y1, z1, colour, xform=None):
        obb = adsk.core.OrientedBoundingBox3D.create(
            P((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), V(1, 0, 0), V(0, 1, 0),
            abs(x1 - x0) * MM, abs(y1 - y0) * MM, abs(z1 - z0) * MM)
        self._add(label, self.tbm.createBox(obb), colour, xform)

    def cyl(self, label, a, b, r, colour, xform=None):
        self._add(label, self.tbm.createCylinderOrCone(P(*a), r * MM, P(*b), r * MM),
                  colour, xform)

    def merge(self, label):
        """One printable solid from all the pieces (they overlap)."""
        first = self.items[0][1]
        for _, body, _ in self.items[1:]:
            self.tbm.booleanOperation(first, body, adsk.fusion.BooleanTypes.UnionBooleanType)
        self.items = [(label, first, self.items[0][2])]

    def _add(self, label, body, colour, xform):
        if xform is not None:
            self.tbm.transform(body, xform)
        self.items.append((label, body, colour))

    def commit(self, design, appearances, material):
        base = self.comp.features.baseFeatures.add()
        base.name = self.name
        base.startEdit()
        for _, body, _ in self.items:
            self.comp.bRepBodies.add(body, base)
        base.finishEdit()
        bodies = [self.comp.bRepBodies.item(i) for i in range(self.comp.bRepBodies.count)]
        for body, (label, _, colour) in zip(bodies, self.items):
            body.name = label
            body.material = material
            body.appearance = appearances[colour]
        return sum(b.volume for b in bodies)        # cm3


def run(_context: str):
    app = adsk.core.Application.get()
    doc, design = branch_design(app)
    root = design.rootComponent
    for i in range(root.occurrences.count):
        if root.occurrences.item(i).component.name == 'Electronics & sensors':
            if REBUILD:
                root.occurrences.item(i).deleteMe()
                break
            raise RuntimeError('already added - nothing done (set REBUILD = True to redo)')

    lib = app.materialLibraries.itemByName('Fusion Appearance Library')
    appearances = {}
    for key, name in COL.items():
        found = design.appearances.itemByName(name)
        appearances[key] = found or design.appearances.addByCopy(lib.appearances.itemByName(name), name)
    matlib = app.materialLibraries.itemByName('Fusion Material Library')
    abs_plastic = matlib.materials.itemByName('ABS Plastic')

    group = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    group.component.name = 'Electronics & sensors'
    E = group.component
    parts = []

    # ---- LiDAR: printed adapter plate on the tube, the A1M8 on it --------
    LX, LY, TUBE_TOP = 0.0, 5.0, 173.1          # tube axis and rim (from the CAD)
    plate = Part(E, 'LiDAR adapter plate (print)')
    plate.box('adapter plate 100x76x3', LX - 38, LY - 38, TUBE_TOP, LX + 38, LY + 66, TUBE_TOP + 3, 'print')
    parts.append(plate)
    z0 = TUBE_TOP + 3
    lidar = Part(E, 'RPLIDAR A1M8')
    # 96.8 x 70.3 x 55 overall; scan core (dia 70.3) centred on the tube,
    # the motor/belt tail towards the rear (+Y)
    lidar.box('base', LX - 35.15, LY - 35.15, z0, LX + 35.15, LY + 61.65, z0 + 18, 'black')
    lidar.cyl('scan core (rotates)', (LX, LY, z0 + 18), (LX, LY, z0 + 55), 35.15, 'dark')
    lidar.cyl('motor housing', (LX, LY + 46, z0 + 18), (LX, LY + 46, z0 + 30), 12, 'black')
    parts.append(lidar)
    scan_plane = z0 + 55 - 25

    usb = Part(E, 'LiDAR USB adapter board')
    usb.box('board + connectors', -82, -5, 90.5, -52, 15, 98.5, 'green')
    parts.append(usb)

    # ---- Raspberry Pi 5 + Active Cooler on the 'Raspberry Pi' pad ---------
    PAD_TOP, PX, PY = 96.5, 0.0, -120.0
    pcb_z = PAD_TOP + 6
    standoffs = Part(E, 'Pi standoffs M2.5x6 brass x4')
    holes = [(PX - 39, PY - 24.5), (PX + 19, PY - 24.5), (PX - 39, PY + 24.5), (PX + 19, PY + 24.5)]
    for k, (hx, hy) in enumerate(holes):
        standoffs.cyl(f'standoff {k + 1}', (hx, hy, PAD_TOP), (hx, hy, pcb_z), 2.5, 'brass')
    parts.append(standoffs)
    pi = Part(E, 'Raspberry Pi 5 4GB + Active Cooler')
    top = pcb_z + 1.6
    pi.box('PCB 85x56', PX - 42.5, PY - 28, pcb_z, PX + 42.5, PY + 28, top, 'green')
    pi.box('USB 2.0 stack', PX + 27.5, PY + 12.5, top, PX + 44.5, PY + 25.6, top + 16, 'alu')
    pi.box('USB 3.0 stack', PX + 27.5, PY - 7.0, top, PX + 44.5, PY + 6.1, top + 16, 'alu')
    pi.box('Ethernet RJ45', PX + 23.5, PY - 26.5, top, PX + 44.5, PY - 10.5, top + 13.5, 'alu')
    pi.box('40-pin header', PX - 35.4, PY + 20.5, top, PX + 15.4, PY + 25.5, top + 8.5, 'black')
    pi.box('Active Cooler (heatsink + fan)', PX - 38, PY - 22, top + 2, PX + 17, PY + 18, top + 13, 'alu')
    parts.append(pi)

    buck = Part(E, 'Buck 5V 5A (Pi supply)')
    buck.box('module + heatsink', 70, -135, 90.5, 130, -105, 108.5, 'blue')
    parts.append(buck)

    # ---- Webcam on the 'USB CAM' pad, below the scan plane, 10 deg up -----
    CAM_TOP_PAD, CAM_Y, CAM_Z, TILT = 93.5, -195.5, 160.0, 10.0
    xf = adsk.core.Matrix3D.create()
    xf.setToRotation(math.radians(-TILT), V(1, 0, 0), adsk.core.Point3D.create(0, 0, 0))
    move = adsk.core.Matrix3D.create()
    move.translation = V(0, CAM_Y * MM, CAM_Z * MM)
    xf.transformBy(move)
    cam = Part(E, 'Webcam Lenovo FHD')
    cam.box('body 95x31x45', -47.5, -15.5, -22.5, 47.5, 15.5, 22.5, 'black', xf)
    cam.cyl('lens', (0, -15.5, 4), (0, -18.5, 4), 7, 'dark', xf)
    parts.append(cam)
    bracket = Part(E, 'Webcam bracket (print)')
    bracket.box('base plate', -25, -213, CAM_TOP_PAD, 25, -177, CAM_TOP_PAD + 3, 'print')
    # the upright runs up into the tilted cradle (its underside is at
    # z 132.4-133.9 over y -194..-186), short of the camera body (z >= 135.4)
    bracket.box('upright', -8, -194, CAM_TOP_PAD + 3, 8, -186, 134.5, 'print')
    bracket.box('cradle (10 deg)', -20, -15.5, -25.5, 20, 15.5, -22.5, 'print', xf)
    bracket.merge('webcam bracket (one piece)')
    parts.append(bracket)

    # ---- IMU: flat and screwed down, beside the LiDAR tube --------------
    imu = Part(E, 'GY-521 MPU6050')
    gx, gy = 70.0, 5.0
    for k, sx in enumerate((-7.6, 7.6)):
        imu.cyl(f'nylon standoff M3 {k + 1}', (gx + sx, gy - 5.2, 90.5), (gx + sx, gy - 5.2, 93.5), 2.5, 'white')
    imu.box('PCB 21x16', gx - 10.6, gy - 8.2, 93.5, gx + 10.6, gy + 8.2, 95.1, 'blue')
    imu.box('MPU6050 chip', gx - 2, gy - 2, 95.1, gx + 2, gy + 2, 96.0, 'black')
    imu.box('8-pin header', gx - 10.2, gy + 5.2, 95.1, gx + 10.2, gy + 7.7, 103.6, 'black')
    parts.append(imu)

    # ---- Under the deck: battery and the two ESCs -------------------------
    UNDER = 87.5
    batt = Part(E, 'Battery 6S 3500mAh LiPo')
    batt.box('pack 48x155x46', -24, -77.5, UNDER - 46, 24, 77.5, UNDER, 'yellow')
    batt.box('strap front', -26, -45, UNDER - 48, 26, -25, UNDER, 'black')
    batt.box('strap rear', -26, 25, UNDER - 48, 26, 45, UNDER, 'black')
    parts.append(batt)
    for name, sx in (('ESC right (GPIO 12)', -100.0), ('ESC left (GPIO 13)', 100.0)):
        esc = Part(E, name)
        esc.box('case 32x46x30', sx - 16, -23, UNDER - 30, sx + 16, 23, UNDER, 'red')
        parts.append(esc)

    # ---- Proposed excavator electronics, by the lift ----------------------
    drv = Part(E, 'Lift motor driver (proposed)')
    drv.box('board 43x75x15', 68.5, 95, 90.5, 111.5, 170, 105.5, 'red')
    parts.append(drv)
    bec = Part(E, 'Servo BEC 7.4V 10A (proposed)')
    bec.box('module 30x50x15', -105, 110, 90.5, -75, 160, 105.5, 'blue')
    parts.append(bec)

    # ---- bodies, materials with the right density, report ----------------
    report = {}
    for part in parts:
        grams, source = MASSES[part.name]
        mat = (design.materials.itemByName(f'Zane - {part.name}')
               or design.materials.addByCopy(abs_plastic, f'Zane - {part.name}'))
        volume = part.commit(design, appearances, mat)
        if grams is None:
            rho = DENSITY['brass' if 'brass' in source else 'PETG']
            grams = rho * volume * 1e-3
        rho = grams / volume * 1000.0               # kg/m3
        prop = mat.materialProperties.itemById('structural_Density')
        density_set = False
        try:
            prop.value = rho
            density_set = True
        except Exception as err:                    # read-only: keep the record
            source += f' (density not settable: {err})'
        mass = part.comp.getPhysicalProperties(adsk.fusion.CalculationAccuracy.MediumCalculationAccuracy).mass
        report[part.name] = {'mass_g': round(mass * 1000, 1), 'target_g': round(grams, 1),
                             'source': source, 'density_set': density_set,
                             'volume_cm3': round(volume, 2)}
    group.component.description = 'Real-size electronics and sensors (cad/fusion/09_electronics_and_sensors.py)'
    total = sum(r['mass_g'] for r in report.values())
    print(json.dumps({'parts': report, 'total_g': round(total, 1),
                      'lidar_scan_plane_z_mm': scan_plane,
                      'webcam_top_z_mm': CAM_Z + 24.9}, indent=1))
