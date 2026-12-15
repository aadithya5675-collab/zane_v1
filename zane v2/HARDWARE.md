# Hardware

Raspberry Pi 5 (4 GB) is the main controller; everything below connects to it.
Pin numbers are physical header pins.

| Part | Connection | Pins |
|---|---|---|
| [RPLIDAR A2M8](https://robu.in/product/rp-lidar-a2m8-360-degrees-laser-range-finder-12-meter-range/) | USB | — |
| [MPU6050 gyro/accel](https://robu.in/product/mpu-6050-gyro-sensor-2-accelerometer/) | I2C bus 1 | 3 SDA, 5 SCL, 1 3.3 V, 6 GND |
| [VL53L0X ToF](https://robu.in/product/unsoldered-gyvl53l0xv2-laser-ranging-tof-sensor-module-serial-pwm/) | I2C bus 5 | 15 SDA, 16 SCL, 17 3.3 V, 9 GND, 11 XSHUT |
| [Lenovo FHD 1080p webcam](https://www.lenovo.com/in/en/p/accessories-and-software/webcams-and-video/webcams-and-video_webcams/4xc1b34802) | USB | — |
| [Pi Camera 3 Wide NoIR](https://robu.in/product/raspberry-pi-camera-3-noir-wide/) | CSI ribbon | — |
| Right ESC (2 right motors) | PWM | 32 signal, 34 GND |
| Left ESC (2 left motors) | PWM | 33 signal, 34 GND |
| Lift servo (custom, see below) | BTS driver | 12 signal |
| [Tilt servo, 60 kg·cm metal gear](https://robu.in/product/ultra-torque-quarter-scale-60kgcm-metal-gear-servo-motor/) | PWM | 35 signal |
| Battery | LiPo 3S 3500 mAh | — |

## Drive motors

Taken from a dismantled [kids' 6 V ride-on jeep](https://nextgentoys.in/products/kids-electric-ride-on-car-with-remote-control-6v-dual-battery-led-lights-3-7-years-blue-cross-country-jeep).
Four motors, two per side, each side on one ESC (skid steer).

## Lift servo (DC motor converted to servo)

- Started as a [Stemedu digital steering servo](https://www.amazon.in/Stemedu-Digital-Steering-Upgraded-Crawler/dp/B0DK6TJ8DF).
  Its DC motor and potentiometer were removed; its two motor terminals now go to a
  BTS motor driver, which drives a 100 RPM DC motor.
- The motor turns a 14-tooth gear, which drives a 72-tooth gear (5.14 : 1). The output shaft
  winds a cable spool that pulls the lift.
- A 10 kΩ potentiometer on the gear train reads position. It turns only about 2–2.5 rotations
  over the travel, and isn't accurate.
- Precision is not the goal. The lift only needs to pull and return home. The software records
  the pot reading at each end of the travel and drives until it crosses a threshold. It never
  tries to hold an exact angle.

## Open questions

- Which ADC reads the lift potentiometer (the Pi has no analog input)?
- Which pins drive the BTS direction/enable inputs, besides pin 12?
- ESC type: bidirectional (1500 µs neutral)? On the old rover the ESC direction was inverted.
