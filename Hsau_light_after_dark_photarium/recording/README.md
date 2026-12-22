# Recording code (July-August 2024)

The scripts that ran on the recording days. Local paths (`<LOCAL_ROOT>`), the Pi user (`<PI_USER>`) and the Pi password
(`os.environ["PI_PASSWORD"]`) were replaced; comments, unused imports and unused variables were removed.

## Parts
- `2_paramiko_scripts/paramiko_light_stimulus_record_Pi-*.py`: connects to the Pi over SSH. It sets the Pi's clock from
  the PC (`timedatectl set-ntp off; date -s`), so the times in the file names are PC time. Then it starts the effector
  script and copies the video back.
- `1_effector_scripts/light_stimulus_record.py`: runs on the Pi. It records both OAK cameras (depthai, MJPEG,
  3840 x 2160) and switches the light through GPIO.
- `Raspberry_Pi.csv`: camera ID (MXID), side and lens position per Pi.

## Light schedule and camera settings
- **Schedule:** a recording lasts `Duration` (default 9 min). It is split into 9 equal intervals (60 s) with the
  regime dark-dark-light, three times. Calibration recordings (`calibration-*`) use 2 intervals: dark, then light.
- **Camera:** 10 frames per second, set manually: white balance 3800 K, ISO 100, exposure 5001 µs, and the lens
  position from `Raspberry_Pi.csv` (default 72).
  - The lines `AutoWhiteBalanceMode.OFF` etc. are attribute reads and do nothing.
  - camOne's luma denoise is set from the `ChromaDenoise` variable; both are 0.
- **Frame rate in the files:** the effector opens the video stream with `rate=30`, but each packet is written with
  its own wall-clock timestamp (microseconds), and the files carry those timestamps. The raw files and the lossless
  cuts therefore read as 10 fps (checked with ffprobe and OpenCV: `r_frame_rate` 10/1, e.g. 5,450 frames in 545 s;
  the exemplary cut 750 frames in 75 s). The `rate=30` argument has no effect on the files.
- **Folders:** every session wrote to a folder named `recording_1`. The data were moved off the PC after each session.

## Known issues, kept as run
- The two queue error messages in the effector name the wrong queue.
- A camera whose MXID is missing from `Raspberry_Pi.csv` makes the effector crash.
- The GPIO line is requested twice; the second request fails and is printed.
- The paramiko scripts accept any host key (lab network).
