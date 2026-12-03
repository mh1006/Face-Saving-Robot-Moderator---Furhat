"""
Run on an extra laptop with one participant's microphone / headset.
Sends that participant's voice activity to the moderator laptop over UDP.

    python mic_client.py --speaker Sam --host 192.168.1.20
    python mic_client.py --list-devices
"""

import argparse
import json
import socket
import time

import config as C
from voice import LocalMicSource


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", help="participant name, as in config.PARTICIPANTS")
    ap.add_argument("--host", help="IP of the moderator laptop")
    ap.add_argument("--port", type=int, default=C.UDP_PORT)
    ap.add_argument("--device", default=None, help="input device index or name substring")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    if not (args.speaker and args.host):
        ap.error("--speaker and --host are required")

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = (args.host, args.port)
    level = {"snr": 0.0}

    def send(speaker, snr, dur):
        level["snr"] = snr
        sock.sendto(json.dumps({"speaker": speaker, "snr": round(snr, 2),
                                "dur": dur}).encode(), target)

    mic = LocalMicSource(args.speaker, device, send,
                         record_dir=None if args.no_record else "logs")
    mic.start()
    print(f"Sending to {target[0]}:{target[1]} (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(0.5)
            if mic.calibrated:
                bar = "#" * min(40, int(level["snr"]))
                talk = "SPEECH" if level["snr"] > C.NOISE_FACTOR else ""
                print(f"\r snr {level['snr']:5.1f} {bar:<40} {talk:<6}", end="")
    except KeyboardInterrupt:
        pass
    finally:
        mic.stop()


if __name__ == "__main__":
    main()
