# Face-Saving Robot Moderator – Furhat

DD2413 Social Robotics, KTH (2026). 

Team: Ming-Hua Hsieh, Ruifeng Zhang, Boyan Zhang.

## Lab 1: multi-party moderator

| File | Role |
|---|---|
| `config.py` | all settings: participants, microphones, thresholds, scenarios, robot lines |
| `voice.py` | per-person voice activity: tracker + sources (local mic, UDP, simulation) |
| `mic_client.py` | runs on an extra laptop, sends one participant's voice activity over UDP |
| `robot.py` | Furhat Realtime API client, robot wrapper (speech, barge-in stop, seat mapping, gaze, nod) and Furhat ASR |
| `moderator.py` | main loop: phases, policies A/B/C, experimenter keys, CSV log |
| `furhat_testing.py` | earlier single-user prototype |

### Setup

    # Windows
    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt

    # Linux / macOS
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

### Furhat Realtime API

The moderator talks to the robot over the Realtime API (WebSocket, port 9000).
It is disabled by default: enable it in the Furhat web interface settings. If
the chosen security level requires a key on the local network, put it in
`config.FURHAT_KEY`. Test requests in the playground at `http://<furhat-ip>:9000/`.

### Run

    # no robot, no people: check the logic
    python moderator.py --dry-run --sim-voice --window 40 --min-elapsed 20 --cooldown 20

    # real robot; mics as in config.LOCAL_MICS
    python moderator.py --ip <furhat-ip> --names Alex,Sam

    # on each extra laptop (same network), one per participant without a local mic
    python mic_client.py --speaker Sam --host <moderator-laptop-ip>

    # find microphone device indices
    python moderator.py --list-devices

At start-up the moderator waits up to `SEAT_WAIT_S` for all members to be in
view and maps faces to names (left to right as seen from the robot, order of
`--names`). Press `m` to redo this later. Press `h` for all keys.
Keyboard controls use the cross-platform `readchar` package and work on Windows,
Linux, and macOS.
Logs and per-mic recordings go to `logs/`.
