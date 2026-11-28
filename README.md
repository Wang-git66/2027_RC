# README.md

If you have any questions or need assistance with usage, feel free to contact support@unitree.com.

### Notice

support motor: GO-M8010-6 motor、A1 motor、 B1 motor

gcc >= 5.4.0 (for x86 platform)

gcc >= 7.5.0 (for Arm platform) 

run gcc --version  command to check your gcc version

### Build
```bash
mkdir build
cd build
cmake ..
make
```

### Run
If the compilation is successful, many C++ example executable files will be generated in the build folder. Then run the examples with 'sudo', for example:
```bash
sudo ./example_a1_motor
```

If you need to run the Python example, please enter the "python" folder. Then run the examples with 'sudo', for example:
```python
sudo python3 example_a1_motor.py
```

### Tip

The code snippet below demonstrates an example of assigning values to the command structure `cmd` in `example_a1_motor.cpp`. It should be noted that the commands are all for the **rotor** side. However, the commands we usually compute are for the **output** side. Therefore, when assigning values, we need to consider the conversion between them.

```c++
cmd.motorType = MotorType::A1;
data.motorType = MotorType::A1;
cmd.mode  = queryMotorMode(MotorType::A1,MotorMode::FOC);
cmd.id    = 0;
cmd.kp    = 0.0;
cmd.kd    = 2;
cmd.q     = 0.0;
cmd.dq    = -6.28*queryGearRatio(MotorType::A1);
cmd.tau   = 0.0;
serial.sendRecv(&cmd,&data);
```

![Simple Diagram of A1 Motor](Simple_Diagram_of_A1_Motor.png)

Typically, for kp and kd, assuming the motor's gear ratio is r, when calculating kp and kd on the rotor side, we need to convert kp and kd on the output side by dividing them by the square of r. 

$$kp_{\text{rotor}} = \frac{kp_{\text{output}}}{r^2}$$

$$kd_{\text{rotor}} = \frac{kd_{\text{output}}}{r^2}$$

This conversion relationship is demonstrated in the example `example_a1_motor_output.cpp`.By the way, in the example `example_a1_motor_output.cpp`, the kp on the rotor side is additionally divided by 26.07, and the kd on the rotor side is additionally multiplied by 100.0. These are magic numbers for the A1 and B1 motor. When controlling other motors, there is no need to consider these additional steps.

### Simulation gait (custom)

This repository also contains a MuJoCo-based simulation of the 8-legged robot with a
low-speed / low-frequency straight-line gait. See [docs/gait.md](docs/gait.md).

Quick start:

```bash
./run_sim.sh                                  # self-drawn MuJoCo window
cd sim/official && ./build.sh && ./run.sh     # official MuJoCo simulate UI
```

### Two motors on one serial bus (custom example)

`example/example_a1_motor_two.cpp` controls **two A1 motors (id 0 and id 1)** on the same
serial port. It also has a `--sim` mode that emulates both motors in software, so the
control loop can be verified without hardware.

```bash
# build
cmake -S . -B build && cmake --build build --target example_a1_motor_two -j

# run with two real motors on /dev/ttyUSB0 (needs sudo or dialout group)
sudo ./build/example_a1_motor_two

# no hardware: virtual motors, runs 400 cycles then exits
./build/example_a1_motor_two --sim 400

# custom serial port
./build/example_a1_motor_two --port /dev/ttyUSB1
```
