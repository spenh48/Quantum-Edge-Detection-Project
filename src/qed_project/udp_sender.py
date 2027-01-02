import json
import socket
import time

PI_IP = "192.168.1.66"  # from hostname -I
UDP_PORT = 5005

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

for i in range(20):
    payload = {"dx": i * 2, "dy": -i}
    sock.sendto(json.dumps(payload).encode("utf-8"), (PI_IP, UDP_PORT))
    print(f"Sent: {payload}")
    time.sleep(0.2)