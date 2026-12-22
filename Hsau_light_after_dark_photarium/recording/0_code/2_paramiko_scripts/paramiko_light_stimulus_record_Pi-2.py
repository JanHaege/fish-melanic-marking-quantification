# Settings to fill in before running (removed for publication): <LOCAL_ROOT> = local folder of the Raspberry_Pi
# project on the recording PC, <PI_USER> = user account on the Pis, PI_PASSWORD = environment variable.

hostname = "IEB-pi2"

import paramiko
from scp import SCPClient
import os
import shutil
import sys
from datetime import datetime

username = "<PI_USER>"
password = os.environ["PI_PASSWORD"]
data_directory_remote = "/home/<PI_USER>/record_videos/data/"
effector_scripts_directory = "<LOCAL_ROOT>/Raspberry_Pi/0_code/1_effector_scripts/"
execute_script = "light_stimulus_record.py"
execute_script_path_local = f"{effector_scripts_directory}/{execute_script}"
execute_script_path_remote = f'/home/<PI_USER>/record_videos/{execute_script}'
pi_data_path = "/home/<PI_USER>/record_videos/data/"
recording_ID = "recording_1"
local_temp_data_path = f"<LOCAL_ROOT>/Raspberry_Pi/1_data_raw/data/{hostname}/{recording_ID}/data_temp"
local_data_path = f"<LOCAL_ROOT>/Raspberry_Pi/1_data_raw/data/{hostname}/{recording_ID}/data/"
local_Raspberry_Pi_csv_path = "<LOCAL_ROOT>/Raspberry_Pi/0_code/Raspberry_Pi.csv"
remote_Raspberry_Pi_csv_path = "/home/<PI_USER>/record_videos/Raspberry_Pi.csv"

default_duration_min = 9
default_Fish_ID = "test"
default_Mode = "two_sided"
default_Resolution = "THE_4_K"
default_Framerate = 10
default_Duration = default_duration_min * 60

def main():
	print("SETTINGS: Fish_ID Mode Resolution Framerate")
	print(f"DEFAULT SETTINGS:\nFish_ID: {default_Fish_ID}\nMode: {default_Mode}\nResolution: {default_Resolution}\nFramerate: {default_Framerate}")
	if len(sys.argv) == 1:
		Fish_ID = default_Fish_ID
		Mode = default_Mode
		Resolution = default_Resolution
		Framerate = default_Framerate
		Duration = default_Duration 
	if len(sys.argv) == 2:
		Fish_ID = sys.argv[1]
		Mode = default_Mode
		Resolution = default_Resolution
		Framerate = default_Framerate
		Duration = default_Duration 
	if len(sys.argv) == 3:
		Fish_ID = sys.argv[1]
		Mode = sys.argv[2]
		Resolution = default_Resolution
		Framerate = default_Framerate	
		Duration = default_Duration 
	if len(sys.argv) == 4:
		Fish_ID = sys.argv[1]
		Mode = sys.argv[2]
		Resolution = sys.argv[3]
		Framerate = default_Framerate
		Duration = default_Duration 
	if len(sys.argv) == 5:
		Fish_ID = sys.argv[1]
		Mode = sys.argv[2]
		Resolution = sys.argv[3]
		Framerate = int(sys.argv[4])
		Duration = default_Duration 
	if len(sys.argv) == 6:
		Fish_ID = sys.argv[1]
		Mode = sys.argv[2]
		Resolution = sys.argv[3]
		Framerate = int(sys.argv[4])
		Duration = int(sys.argv[5])
	if len(sys.argv) > 6:
		print("ERROR: 5 or more arguments received, script will exit")
		print("Correct usage: SCRIPT.py Fish_ID Mode Resolution Framerate Duration")
		sys.exit(1)
	print(f"CHOSEN SETTINGS:\nFish_ID: {Fish_ID}\nMode: {Mode}\nResolution: {Resolution}\nFramerate: {Framerate} \nDuration: {Duration}")
	if "calibration-1" in Fish_ID or "calibration-2" in Fish_ID:
		Duration = 20
		print(f"Calibration mode: Duration set to {Duration} seconds.")
	return Fish_ID, Mode, Resolution, Framerate, Duration

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(hostname, username=username, password=password)
scp = SCPClient(ssh.get_transport())

Fish_ID, Mode, Resolution, Framerate, Duration = main()
current_time = datetime.now().strftime("%d %b %Y %H:%M:%S")
try:
	scp.put(execute_script_path_local, execute_script_path_remote)
	scp.put(local_Raspberry_Pi_csv_path, remote_path = remote_Raspberry_Pi_csv_path)
	command = (
		"cd record_videos && "
		f"sudo timedatectl set-timezone Europe/Helsinki && sudo timedatectl set-ntp off && sudo date -s \"{current_time}\" && "
		f"sudo python {execute_script} {Fish_ID} {Mode} {Resolution} {Framerate} {Duration}")
	stdin, stdout, stderr = ssh.exec_command(command)
	print("Standard Output:")
	print(stdout.read().decode('utf-8', errors='ignore'))
	print("Standard Error:")
	print(stderr.read().decode())
	if os.path.exists(local_temp_data_path): 
		shutil.rmtree(local_temp_data_path)
	if not os.path.exists(pi_data_path):
		os.makedirs(pi_data_path)
		print(f"Directory '{pi_data_path}' created successfully.")
	else:
		print(f"Directory '{pi_data_path}' already exists.")
	try:
		print(f"Copying from remote: {data_directory_remote} to local: {local_data_path}")
		scp.get(data_directory_remote, recursive=True, local_path = f"{local_data_path}")
		print("SCP transfer successful.")
	except Exception as e:
		print(f"SCP transfer failed with error: {str(e)}")
		raise
	command = (
		"cd record_videos"
	)
	stdin, stdout, stderr = ssh.exec_command(command)
	print("Standard Output:")
	print(stdout.read().decode())
	print("Standard Error:")
	print(stderr.read().decode())
finally:
		try:
			ssh_exec_command = f"if [ -d {pi_data_path} ]; then sudo rm -rf {pi_data_path}; fi"
			stdin, stdout, stderr = ssh.exec_command(ssh_exec_command)
			ssh_exec_command = f"sudo mkdir -p {pi_data_path}"
			stdin, stdout, stderr = ssh.exec_command(ssh_exec_command)
		finally:
			ssh.close()
			scp.close()

print("############################################")
print("############################################")
print("############################################")
print("############################################")
print("############################################")
print("############################################")
print("############################################")
print("############################################")
print("############################################")
print("############################################")
print("############################################")
print("############################################")
print("############################################")

data_directory_local = local_data_path
subdirectory_path = os.path.join(data_directory_local, "data")

if os.path.exists(subdirectory_path):
	for filename in os.listdir(subdirectory_path):
		file_path = os.path.join(subdirectory_path, filename)
		if os.path.isfile(file_path):
			shutil.move(file_path, data_directory_local)

	os.rmdir(subdirectory_path)
