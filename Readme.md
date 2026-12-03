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
| `dialogue.py` | transcript, answers when addressed, policy C candidates from the chat model |
| `llm_test.py` | checks the chat-model connection; `--c-script` replays a discussion through policy C |
| `scenarios/*.json` | one file per discussion task |
| `speaker_runs.py` | smooths the voiceprint labels of a segment into speaker runs and transcript lines |
| `c_sim.py`, `sim_scripts/` | runs policy C (real chat model, simulated clock) on a scripted discussion |
| `furhat_testing.py` | earlier single-user prototype |

### Setup

Local speech recognition + voiceprints on Windows with an NVIDIA GPU:
step-by-step guide in `SETUP_WINDOWS_NVIDIA.md`.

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

### Session flow (pre-study)

1. Start: `python moderator.py --ip <furhat-ip> --voice voiceprint --asr local --names A,B,C`
   (names in seat order, left to right as seen from the robot). Stay quiet
   for the noise calibration; Furhat maps the names to the seats and greets.
2. `w`: robot-led introductions; each person's speech becomes their voiceprint
   (once per session; `v` redoes them).
3. Participants read their cards and rank the options on paper (robot idle).
4. Policy (`a`, `b` or `c`), scenario key (`1` club activity, `2` restaurant, `3` seaside trip), then
   `s`: Furhat reads the scenario's intro and the round starts. The policy is A
   after start-up, so choose it before `s`.
5. `e` when the group has agreed (Furhat: "Thank you for the discussion."); the
   round also stops by itself after `ROUND_S` (8 min; Furhat: "Time is up.
   ..."); at `ROUND_WARN_S` (6 min) Furhat says once, at the next short
   silence, "You have two more minutes to reach an agreement. Take your time." During a round the policy and scenario
   keys are ignored.
6. Questionnaire; then step 4 with the other policy and scenario. `q` quits.

### Who speaks (voiceprint mode)

While a segment is spoken (it ends after 0.6 s of silence or at 15 s), the last
`SPK_WIN` s (1.5) are matched every `SPK_HOP` s (0.5). Each label is a
participant, "?" (unsure) or an outsider (similarity below `SPK_OUTSIDER_SCORE`,
e.g. a bystander or the experimenter, or Furhat's own voice). The labels steer the gaze at once; when the
segment ends, `speaker_runs.py` smooths them into speaker runs, Whisper's words
are split by run, and each participant run becomes one transcript line.
Outsider and unsure text stays out of the transcript and away from the chat
model; the session log's `segment` event keeps the raw labels and the dropped
text. Furhat nods when a segment of at least `NOD_MIN_TALK` s ends.

### Scenarios

One JSON file per scenario in `scenarios/` (example: `scenarios/course_project.json`):
`key` (the experimenter key, one digit), `name`, `intro` (what
Furhat says at the start of the round), `options` (id, name, description; sent
to the chat model), `facts` (fallback answers when Furhat is addressed) and,
optionally, `topics` (keys u/i/o in `--c-mode rules`). Role cards and scores are
never in these files: Furhat must not know anyone's hidden preferences.

### Policies B and C with a chat model (lab 1)

B and C share everything below; they differ only in the wordings Furhat may
use, kept in separate blocks in `config.py` (`C_WORDINGS_SHARED`, `C_WORDINGS_B`,
`C_WORDINGS_C`): B names the person and looks at them ("Yukie, what do you
think about ..."), C names no one ("About ..., does anyone have more to say?").
Crediting a point and the summary are the same in both.

With `C_MODE = "llm"` (default; `--c-mode rules` gives the original C):

* every `C_LLM_INTERVAL` s (5) during a round in policy C, the whole round's
  transcript goes to the chat model in the background (skipped if nothing new
  was recognized); the model fills the slots of the six templates (credit a
  point, invite views on an option, summary of options, how big is a concern,
  ask to elaborate, offer a reading) and gives each candidate an eagerness 0-1
  (how much Furhat should say it right now); the program checks each slot (a
  participant who actually spoke, the quote found in that person's lines after
  expanding contractions, option ids among the scenario's options, word limits,
  no names in a concern) and drops anything already said in the round;
* each new non-empty batch replaces the candidates;
* `C_GAP` s (10) after Furhat last finished speaking, the rolls start once the
  group has been silent for 1.5 - E s, E being the candidates' eagerness
  averaged as sum e^2 / sum e (leans to the high ones; `C_START_SLOW`,
  `C_START_FAST`); then Furhat rolls every `C_SPEAK_TICK` s (0.15) and speaks with
  probability p per roll, until someone speaks. It picks a candidate at random
  weighted by its eagerness and says it in one of the template's wordings (not
  the one it used last time). p starts at `C_SPEAK_P` (0.2) and every
  `C_ADAPT_EVERY` s (30) goes up by 0.1 if C said nothing, down by 0.07 if it
  said 2 sentences (stopping at 0.1 and 0.5; `C_adapt` events in the log). Candidates
  below `C_MIN_EAGERNESS` (0.3) are never said; if the newest batch has only
  such candidates, C stays quiet. With no candidate at all (no reply yet, or
  all expired) it says the group invite (eagerness 0.2);
* when someone says "Furhat", the chat model answers in one or two neutral
  sentences (`RESPONDER = "llm"`, all policies); this does not wait for `C_GAP`.

The default model is Claude Haiku 5.5 over the Claude API. Create a key in the
Claude Console (API keys) and put it in `api_keys.py`, which git ignores:

    ANTHROPIC_API_KEY = "sk-ant-..."

or in an environment variable of the same name. Check the connection and
replay a scripted discussion with

    python llm_test.py --c-script

Haiku 5.5 thinks before it answers, and the thinking counts toward the output
limit: candidates use `C_LLM_EFFORT = "low"` with `C_LLM_MAX_TOKENS = 1500`, answers
use no thinking (`LLM_ANSWER_THINKING`). If the log says "CUT OFF", raise the limit.

Groq (or any OpenAI-compatible endpoint) still works: set `LLM_URL`,
`LLM_MODEL` and `LLM_API_KEY_ENV` as in the comment in `config.py`.

Every request (prompt, raw reply, accepted and rejected candidates, latency,
errors) is written to `logs/llm_<session>.jsonl`; the session CSV has the
`llm_*` and `C_say` events. The transcript is sent to an external service:
tell participants.

At start-up the moderator waits up to `SEAT_WAIT_S` for all members to be in
view and maps faces to names (left to right as seen from the robot, order of
`--names`). Press `m` to redo this later. Press `h` for all keys.
Keyboard controls use the cross-platform `readchar` package and work on Windows,
Linux, and macOS.
Logs and per-mic recordings go to `logs/`.
