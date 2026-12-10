# Wiring and measurements: the 2026-12-04 rover

The rover in `sim/assets/rover_v4/rover_assembly.stl` (the operator's `ROVER(Assembly).stl`).
No LiDAR and no Nano: everything is wired to the Raspberry Pi 5, and all grounds are common.

## Raspberry Pi 5 header

| Device | Wire | Pi pin |
|---|---|---|
| Right drive ESC (front + rear right motors) | signal | **32 (GPIO 12)** |
| Left drive ESC (front + rear left motors) | signal | **33 (GPIO 13)** |
| Both ESCs | ground | **34 (GND)** |
| Both ESCs | red BEC +5 V | **not connected** |
| Lift servo (arms up/down) | signal | **12 (GPIO 18)** |
| Tilt servo (bucket tip) | signal | **35 (GPIO 19)** |
| Both servos | ground | servo BEC ground and **14 (GND)** |
| Both servos | + | own **6-7.4 V, 10 A+ BEC**, through the E-stop (never the Pi) |
| MPU6050 (GY-521) | VCC / GND | **1 (3.3 V)** / **6 (GND)**; never 5 V |
| | SDA / SCL | **3 (GPIO 2)** / **5 (GPIO 3)** |
| | AD0 / INT | GND (address 0x68) / not connected |
| Webcam (Lenovo FHD) | USB | a blue USB 3 port |

The two motors on one side run together: one ESC per side, or one ESC per motor with the two
signal leads of a side on the same pin.

Power: the main battery feeds the ESCs and the servo BEC **through the E-stop** (the rules
require it to cut every controller). The Pi has its own **5 V / 5 A** supply (it browned out
at 4.63 V before). The energy logger sits between the battery and the E-stop, mounted high.

Servo pulses are lgpio's software pulses at 50 Hz (the Pi 5's hardware PWM does not start on
this board): a few degrees of jitter at rest. A PCA9685 board on pins 3/5 would remove it.

## Measurements (from the STL; body frame: origin on the sand under the deck centre, x forward
toward the bucket, y left)

| | |
|---|---|
| Overall | 68.5 cm long with the bucket (63.8 cm tyre to tyre) x 52.5 cm wide x 27 cm high |
| Wheels | 265 mm diameter x 102 mm wide; axles at x = +-0.187 m; centres at y = +-0.211 m |
| Deck | 430 x 330 x 5 mm, underside 183 mm above the sand |
| Bucket | 200 mm wide, on two 258 mm arms; reaches x = +0.366 m (4.7 cm past the front tyres) |
| Lift servo | on the deck at the arm root, x = +0.19 m |
| Tilt servo | at the bucket, x = +0.22 m, low |
| Drive motors | four, 36 mm cans, inboard of each wheel |
| Camera | **not decided**: placeholder 0.215 m ahead, 0.30 m up, 20 deg down (`rover_params.yaml`) |

`rover_params.yaml`: `footprint`, navigator `length 0.638 / width 0.525 / front_extra 0.047`,
`camera_*`, and the `excavator:` block hold these numbers.

## Not measured yet

Mass (the sim uses 3 kg), the camera's mount, the drive speed per ESC duty with the new
265 mm wheels (the old calibration was for 125 mm wheels: expect about twice the speed per
duty), the servo poses (placeholders in `excavator.py`).

## VL53L0X ToF (crater check, under the camera, 45 deg down)

| VL53L0X | Pi pin |
|---|---|
| VIN | **17 (3.3 V)** |
| GND | **9 (GND)** |
| SDA / SCL | **15 (GPIO 22)** / **16 (GPIO 23)**: its own bus, /dev/i2c-5 (config.txt `dtoverlay=i2c-gpio,bus=5,i2c_gpio_sda=22,i2c_gpio_scl=23`). On the gyro's pins 3/5 it locked both up under the full stack (2026-12-10). |
| XSHUT | **11 (GPIO 17)** (reset; optional) |
| GPIO1 | not connected |

Check: `i2cdetect -y 1` shows 68, `i2cdetect -y 5` shows 29. Pi needs `pip install adafruit-circuitpython-vl53l0x adafruit-extended-bus`.
