# Settings to fill in before running (removed for publication): <LOCAL_ROOT> = local folder of the Raspberry_Pi
# project on the recording PC, <PI_USER> = user account on the Pis, PI_PASSWORD = environment variable.

import sys
import pandas as pd
import threading
import depthai as dai
import os
import time
import av
import gpiod
import socket

def main():
	if len(sys.argv) == 6:
		fish_ID = sys.argv[1]
		Mode = sys.argv[2]
		Resolution = sys.argv[3]
		Framerate = int(sys.argv[4])
		Duration = int(sys.argv[5])
	if len(sys.argv) != 6:
		print("ERROR: more or less than 5 arguments received, script will exit")
		print("Correct usage: SCRIPT.py Fish_ID Mode Resolution Framerate Duration")
		sys.exit(1)
	return fish_ID, Mode, Resolution, Framerate, Duration

Fish_ID, Mode, Resolution, Framerate, Duration = main()

interval_nr_total_old = 9
interval_nr_total = interval_nr_total_old
interval_duration = Duration/interval_nr_total

if "calibration-1" in Fish_ID or "calibration-2" in Fish_ID:
	interval_nr_total = 2
	interval_duration = Duration / interval_nr_total	
	print(f"interval_duration for calibraion {interval_duration}")

if not "calibration-1" in Fish_ID and not "calibration-2" in Fish_ID:
	if interval_duration % 10 != 0:
		print("Interval duration is not 10 or a multiple of 10.")
		input("Press Enter to continue...")
		sys.exit()

light_regime_new = ["dark", "dark", "light", "dark", "dark", "light", "dark", "dark", "light"]
if "calibration-1" in Fish_ID or "calibration-2" in Fish_ID:
	light_regime_new = ["dark", "light"]
light_regime = light_regime_new
print("light_regime", light_regime)

def clamp(num, v0, v1):
	return max(v0, min(num, v1))

settings = "final_settings"
if settings == "final_settings":
	lensPos = 72
	expTime_input = 5001
	sensIso_input = 100
	wbManual_input = 3800
	ChromaDenoise = 0
	LumaDenoise = 0
	Sharpness = 0
lensPos = clamp(lensPos, 0, 255)
expTime = clamp(expTime_input, 1, 33000)
sensIso = clamp(sensIso_input, 100, 1600)
wbManual = clamp(wbManual_input, 1000, 12000)

resolutions = [
	('THE_720_P', (1280, 720)),
	('THE_800_P', (1280, 800)),
	('THE_1352X1012', (1352, 1012)),
	('THE_1440X1080', (1440, 1080)),
	('THE_1080_P', (1920, 1080)),
	('THE_1200_P', (1920, 1200)),
	('THE_2024X1520', (2024, 1520)),
	('THE_5_MP', (2592, 1944)),
	('THE_4_K', (3840, 2160)),
	('THE_12_MP', (4000, 3000)),
	('THE_4000X3000', (4000, 3000)),
	('THE_13_MP', (4160, 3120)),
]
chosen_resolution = Resolution

def set_SensorResolution(camera, chosen_resolution):
	resolution_mapping = {
		"THE_1080_P": dai.ColorCameraProperties.SensorResolution.THE_1080_P,
		"THE_1200_P": dai.ColorCameraProperties.SensorResolution.THE_1200_P,
		"THE_4_K": dai.ColorCameraProperties.SensorResolution.THE_4_K,
		"THE_5_MP": dai.ColorCameraProperties.SensorResolution.THE_5_MP,
		"THE_720_P": dai.ColorCameraProperties.SensorResolution.THE_720_P,
		"THE_800_P": dai.ColorCameraProperties.SensorResolution.THE_800_P,
		"THE_1440X1080": dai.ColorCameraProperties.SensorResolution.THE_1440X1080,
		"THE_1352X1012": dai.ColorCameraProperties.SensorResolution.THE_1352X1012,
		"THE_2024X1520": dai.ColorCameraProperties.SensorResolution.THE_2024X1520,
		"THE_12_MP": dai.ColorCameraProperties.SensorResolution.THE_12_MP,
		"THE_4000X3000": dai.ColorCameraProperties.SensorResolution.THE_4000X3000,
		"THE_13_MP": dai.ColorCameraProperties.SensorResolution.THE_13_MP,
	}
	if chosen_resolution in resolution_mapping:
		camera.setResolution(resolution_mapping[chosen_resolution])
	else:
		print("Chosen resolution not found in the mapping.")

def get_resolution(resolution_list, chosen_resolution):
	for resolution in resolution_list:
		if resolution[0] == chosen_resolution:
			return resolution[1]
	return None

LED_PIN = 17
chip = gpiod.Chip('gpiochip4')
led_line = chip.get_line(LED_PIN)
led_line.request(consumer="LED", type=gpiod.LINE_REQ_DIR_OUT)

def setup_gpio():
	try:
		LED_PIN = 17
		chip = gpiod.Chip('gpiochip4')
		led_line = chip.get_line(LED_PIN)
		led_line.request(consumer="LED", type=gpiod.LINE_REQ_DIR_OUT)
		led_line.set_value(0)
		print("GPIO setup successful")
		return led_line
	except Exception as e:
		print(f"Exception occurred during GPIO setup: {e}")
		return None

def cleanup_gpio():
	led_line.release()

def gpio_control():
	setup_gpio()
	try:
		while True:
			elapsed_time = time.time() - start_time_outer_loop
			if elapsed_time >= record_duration:
				print(f"Duration of {record_duration} seconds reached. Exiting the loop.")
				break
			for index, interval in enumerate(light_regime):
				print(f"light_regime {light_regime}")
				print(f"interval_duration {interval_duration}")
				if interval == "light":
					print(index)
					print("light interval starts")
					current_time = time.time()
					print("Time taken", current_time - start_time, "s")
					print("LED on")
					led_line.set_value(1)
					time.sleep(interval_duration)
				if interval == "dark":
					print(index)
					print("dark interval starts")
					current_time = time.time()
					print("Time taken", current_time - start_time, "s")
					print("LED off")
					led_line.set_value(0)
					time.sleep(interval_duration)
	except Exception as e:
		print(f"Exception in gpio_control: {e}")
	finally:
		cleanup_gpio()

def make_q(num, den):
    return f"{num}/{den}"

try:
    import depthai as dai
    print("Successfully imported depthai module.")
except ImportError:
    print("Failed to import depthai module.")
deviceInfos = dai.Device.getAllAvailableDevices()
print(deviceInfos)
print(len(deviceInfos))
if Mode == "two_sided" and len(deviceInfos) != 2:
	print(f"Mode is two_sided but only {len(deviceInfos)} cameras have been found ")
	sys.exit()
print(deviceInfos)
remote_Raspberry_Pi_csv_path = "/home/<PI_USER>/record_videos/Raspberry_Pi.csv"
Raspberry_Pi_csv = pd.read_csv(remote_Raspberry_Pi_csv_path)

codec = "mjpeg"
time_now = time.strftime("%Y-%m-%d-%H-%M-%S")
pi_name = socket.gethostname()
print(f"The name of this Raspberry Pi is: {pi_name}")

if Mode == "two_sided":
	video_name_one = f"{Fish_ID}_one"
	video_name_two = f"{Fish_ID}_two"
	record_duration = Duration
	pi_data_path = f"/home/<PI_USER>/record_videos/data"

	pipeline_one = dai.Pipeline()
	pipeline_two = dai.Pipeline()

	camOne = pipeline_one.create(dai.node.ColorCamera)
	camOne.setBoardSocket(dai.CameraBoardSocket.CAM_A)
	set_SensorResolution(camOne, chosen_resolution)

	camOne.initialControl.setManualExposure(expTime, sensIso)
	camOne.initialControl.setManualFocus(lensPos)
	camOne.initialControl.setManualExposure(expTime, sensIso)
	camOne.initialControl.setManualWhiteBalance(wbManual)
	camOne.setFps(Framerate)

	camOne.initialControl.AutoWhiteBalanceMode.OFF
	camOne.initialControl.AutoFocusMode.OFF
	camOne.initialControl.AntiBandingMode.OFF

	camOne.initialControl.setChromaDenoise(ChromaDenoise)
	camOne.initialControl.setLumaDenoise(ChromaDenoise)
	camOne.initialControl.setSharpness(Sharpness)

	camTwo = pipeline_two.create(dai.node.ColorCamera)
	camTwo.setBoardSocket(dai.CameraBoardSocket.CAM_A)
	set_SensorResolution(camTwo, chosen_resolution)

	camTwo.initialControl.setManualExposure(expTime, sensIso)
	camTwo.initialControl.setManualFocus(lensPos)
	camTwo.initialControl.setManualExposure(expTime, sensIso)
	camTwo.initialControl.setManualWhiteBalance(wbManual)
	camTwo.setFps(Framerate)

	camTwo.initialControl.AutoWhiteBalanceMode.OFF
	camTwo.initialControl.AutoFocusMode.OFF
	camTwo.initialControl.AntiBandingMode.OFF

	camTwo.initialControl.setChromaDenoise(ChromaDenoise)
	camTwo.initialControl.setLumaDenoise(LumaDenoise)
	camTwo.initialControl.setSharpness(Sharpness)

	print(f"getExposureTime: {camTwo.initialControl.getExposureTime()}")
	print(f"getLensPosition: {camTwo.initialControl.getLensPosition()}")
	print(f"getSensitivity: {camTwo.initialControl.getSensitivity()}")

	print(f"getExposureTime: {camOne.initialControl.getExposureTime()}")
	print(f"getLensPosition: {camOne.initialControl.getLensPosition()}")
	print(f"getSensitivity: {camOne.initialControl.getSensitivity()}")

	controlIn_one = pipeline_one.create(dai.node.XLinkIn)
	configIn_one = pipeline_one.create(dai.node.XLinkIn)
	controlIn_two = pipeline_two.create(dai.node.XLinkIn)
	configIn_two = pipeline_two.create(dai.node.XLinkIn)

	videoEncOne = pipeline_one.create(dai.node.VideoEncoder)
	videoEncTwo = pipeline_two.create(dai.node.VideoEncoder)
	xoutOne = pipeline_one.create(dai.node.XLinkOut)
	xoutTwo = pipeline_two.create(dai.node.XLinkOut)

	xoutOne.setStreamName(video_name_one)
	xoutTwo.setStreamName(video_name_two)
	controlIn_one.setStreamName('control_one')
	configIn_one.setStreamName('config_one')
	configIn_two.setStreamName('config_two')
	controlIn_two.setStreamName('control_two')

	resolution = get_resolution(resolutions, chosen_resolution)
	camOne.setVideoSize(resolution)
	camTwo.setVideoSize(resolution)

	videoEncOne.setDefaultProfilePreset(Framerate, dai.VideoEncoderProperties.Profile.MJPEG)
	videoEncTwo.setDefaultProfilePreset(Framerate, dai.VideoEncoderProperties.Profile.MJPEG)

	controlIn_one.out.link(camOne.inputControl)
	controlIn_two.out.link(camTwo.inputControl)

	configIn_one.out.link(camOne.inputConfig)
	configIn_two.out.link(camTwo.inputConfig)

	camOne.video.link(videoEncOne.input)
	camTwo.video.link(videoEncTwo.input)

	videoEncOne.bitstream.link(xoutOne.input)
	videoEncTwo.bitstream.link(xoutTwo.input)

	if not os.path.exists(pi_data_path):
		os.makedirs(pi_data_path)
		print(f"Directory '{pi_data_path}' created successfully.")
	else:
		print(f"Directory '{pi_data_path}' already exists.")

	os.chdir(pi_data_path)

	with dai.Device(pipeline_one, maxUsbSpeed=dai.UsbSpeed.SUPER_PLUS) as device_one:
		device_info = device_one.getDeviceInfo()
		Raspberry_Pi_csv['MXID'] = Raspberry_Pi_csv['MXID'].str.strip('"')
		filtered_df = Raspberry_Pi_csv[Raspberry_Pi_csv['MXID'] == device_info.mxid]
		if not filtered_df.empty:
			side_device_one = filtered_df['Side'].iloc[0]
			if side_device_one == "left":
				side_device_two = "right"
			else:
				side_device_one = "right"
				side_device_two = "left"
			lensPos_device_one = filtered_df['LensPos'].iloc[0]
			Pi_device_one = filtered_df['Pi'].iloc[0]

			filtered_df_other_camera = Raspberry_Pi_csv[(Raspberry_Pi_csv['Pi'] == Pi_device_one) & (Raspberry_Pi_csv['Side'] == side_device_two)]
			camOne.initialControl.setManualFocus(int(lensPos_device_one))

			controlQueue_one = device_one.getInputQueue('control_one')
			configQueue_one = device_one.getInputQueue('config_one')
			ctrl_Sharpness_one = dai.CameraControl()
			ctrl_Sharpness_one.setSharpness(Sharpness)
			controlQueue_one.send(ctrl_Sharpness_one)

			controlQueue_one = device_one.getInputQueue('control_one')
			configQueue_one = device_one.getInputQueue('config_one')
			ctrl_Luma_Denoise_one = dai.CameraControl()
			ctrl_Luma_Denoise_one.setLumaDenoise(LumaDenoise)
			controlQueue_one.send(ctrl_Luma_Denoise_one)

			controlQueue_one = device_one.getInputQueue('control_one')
			configQueue_one = device_one.getInputQueue('config_one')
			ctrl_Chroma_Denoise_one = dai.CameraControl()
			ctrl_Chroma_Denoise_one.setChromaDenoise(ChromaDenoise)
			controlQueue_one.send(ctrl_Chroma_Denoise_one)

			controlQueue_one = device_one.getInputQueue('control_one')
			configQueue_one = device_one.getInputQueue('config_one')
			ctrl_LensPos_one = dai.CameraControl()
			ctrl_LensPos_one.setManualFocus(int(lensPos_device_one))
			controlQueue_one.send(ctrl_LensPos_one)
			videoQueueOne = device_one.getOutputQueue(name=video_name_one, maxSize=30, blocking=True)
			video_file_name_one = Fish_ID + "_" + pi_name + "_" + time_now  + "_" + side_device_one + ".mp4"
			output_container_one = av.open(video_file_name_one, 'w')
			stream_one = output_container_one.add_stream(codec, rate=30)
			stream_one.time_base = make_q(1, 1000 * 1000)
			stream_one.pix_fmt = "yuvj420p"

		with dai.Device(pipeline_two, maxUsbSpeed=dai.UsbSpeed.SUPER_PLUS) as device_two:

			lensPos_device_two = filtered_df_other_camera['LensPos'].iloc[0]
			camTwo.initialControl.setManualFocus(int(lensPos_device_two))

			controlQueue_two = device_two.getInputQueue('control_two')
			configQueue_two = device_two.getInputQueue('config_two')
			ctrl_Sharpness_two = dai.CameraControl()
			ctrl_Sharpness_two.setSharpness(Sharpness)
			controlQueue_two.send(ctrl_Sharpness_two)
			controlQueue_two = device_two.getInputQueue('control_two')
			configQueue_two = device_two.getInputQueue('config_two')
			ctrl_Luma_Denoise_two = dai.CameraControl()
			ctrl_Luma_Denoise_two.setLumaDenoise(LumaDenoise)
			controlQueue_two.send(ctrl_Luma_Denoise_two)
			controlQueue_two = device_two.getInputQueue('control_two')
			configQueue_two = device_two.getInputQueue('config_two')
			ctrl_Chroma_Denoise_two = dai.CameraControl()
			ctrl_Chroma_Denoise_two.setChromaDenoise(ChromaDenoise)
			controlQueue_two.send(ctrl_Chroma_Denoise_two)

			controlQueue_two = device_two.getInputQueue('control_two')
			configQueue_two = device_two.getInputQueue('config_two')
			ctrl_LensPos_two = dai.CameraControl()
			ctrl_LensPos_two.setManualFocus(int(lensPos_device_two))
			controlQueue_two.send(ctrl_LensPos_two)

			videoQueueTwo = device_two.getOutputQueue(name=video_name_two, maxSize=30, blocking=True)
			video_file_name_two = Fish_ID + "_" + pi_name + "_" + time_now  + "_" + side_device_two + ".mp4"
			output_container_two = av.open(video_file_name_two, 'w')
			stream_two = output_container_two.add_stream(codec, rate=30)
			stream_two.time_base = make_q(1, 1000 * 1000)
			stream_two.pix_fmt = "yuvj420p"

			start_time_outer_loop = time.time()
			start_time = time.time()
			gpio_thread = threading.Thread(target=gpio_control)
			gpio_thread.start()

			try:
				while True:
					elapsed_time = time.time() - start_time_outer_loop

					if "calibration" in Fish_ID:
						record_duration_with_safety_margin = record_duration + 2
					else:
						record_duration_with_safety_margin = record_duration + 5

					if elapsed_time >= (record_duration_with_safety_margin):
						print(f"Duration of {record_duration} seconds reached. Exiting the loop.")
						break

					try:
						data_one = videoQueueOne.get().getData()
						packet_one = av.Packet(data_one)
						packet_one.pts = int((time.time() - start_time) * 1000 * 1000)
						output_container_one.mux_one(packet_one)

					except RuntimeError as e:
						print(f"Error while processing videoQueueTwo: {e}")
						pass

					try:
						data_two = videoQueueTwo.get().getData()
						packet_two = av.Packet(data_two)
						packet_two.pts = int((time.time() - start_time) * 1000 * 1000)
						output_container_two.mux_one(packet_two)

					except RuntimeError as e:
						print(f"Error while processing videoQueueOneh265PacketOne: {e}")
						pass

			finally:
				print("Done")
				cleanup_gpio()
				output_container_one.close()
				output_container_two.close()

print("GPIO cleanup")
try:
	LED_PIN = 17
	chip = gpiod.Chip('gpiochip4')
	led_line = chip.get_line(LED_PIN)
	led_line.request(consumer="LED", type=gpiod.LINE_REQ_DIR_OUT)
	led_line.set_value(0)
	print("GPIO cleanup successful")
except Exception as e:
	print(f"Exception occurred during final GPIO cleanup: {e}")
