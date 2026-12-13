"""
All settings for the multi-party moderator. Values marked (proposed) are
starting points to be tuned on site / in the pilot.
"""

# ---- robot ------------------------------------------------------------------
FURHAT_IP = "localhost"          # lab robot: its IP shown on the robot screen / web interface
# Realtime API: enable it in the web interface settings. Set the key if the
# chosen security level requires authentication on the local network.
FURHAT_PORT = 9000
FURHAT_KEY = None
GAZE_SPEED = "medium"            # xslow, slow, medium, fast, xfast
ASR_LANGUAGE = "en-US"

# ---- participants -----------------------------------------------------------
# Names in seat order, left to right as seen from the robot. Seat calibration
# (key m) assigns the detected faces to these names in this order.
PARTICIPANTS = ["Alex", "Sam"]
SEAT_SORT_DESCENDING = False     # flip if calibration assigns names mirrored
SEAT_MAX_DIST = 0.45             # a face within this distance (m) of a seat belongs to it
SEAT_WAIT_S = 10.0               # at start, wait this long for all members to be in view

# ---- who is speaking --------------------------------------------------------
#   "per_mic"   : one microphone per person (LOCAL_MICS here, mic_client.py on other laptops)
#   "voiceprint": one shared microphone; speakers told apart by voiceprints
#                 enrolled in the robot-led introductions (key w)
VOICE_MODE = "per_mic"

# ---- voiceprint mode --------------------------------------------------------
SHARED_MIC = None                # device index / name substring; None = default input
# A member's turn ends at a natural pause, never mid-sentence:
#   >= ENROLL_SECONDS of speech and a pause of ENROLL_END_PAUSE, or
#   >= ENROLL_MIN of speech and a pause of ENROLL_END_PAUSE + 1 s;
#   less than ENROLL_MIN and a pause of ENROLL_ASK_PAUSE: the robot asks for more.
#   After ENROLL_MAX s a pause of ENROLL_MAX_PAUSE ends the turn (hard stop 15 s later).
ENROLL_SECONDS = 10.0   # 每人大约 12–15 秒就结束
ENROLL_MIN = 2        # 说得少于 6 秒才追问  (open question: value 2 vs comment 6; enroll() fails below 3 s)
ENROLL_MAX = 30.0
ENROLL_MAX_PAUSE = 1.5           # after ENROLL_MAX s, a pause this long ends the turn
ENROLL_END_PAUSE = 2.0           # s of silence that means "I am done"
ENROLL_ASK_PAUSE = 4.0           # s of silence before asking for more
ROBOT_LABEL = "Furhat"           # the robot's own voice is enrolled under this label
SPK_MIN_SCORE = 0.30             # cosine similarity needed to accept a speaker
SPK_MIN_MARGIN = 0.08            # best must beat the second best by this
SAVE_VOICEPRINTS = False         # biometric data: off unless needed
SEGMENT_END_SILENCE = 0.6        # s of silence that ends an utterance
# Who speaks (voiceprint mode): while a segment is spoken, the last SPK_WIN s are
# matched every SPK_HOP s. The labels steer the gaze at once and, when the
# segment ends, are smoothed into speaker runs (speaker_runs.py) that split the
# text into transcript lines and credit speaking time.
SPK_WIN = 1.5                    # s of audio per measurement
SPK_HOP = 0.5                    # s between measurements
SPK_MIN_RUN = 2                  # shorter runs of one label are treated as unsure
SPK_MIN_OUTSIDER_RUN = 2         # shorter runs of outsider labels are treated as unsure
SPK_OUTSIDER_SCORE = 0.20        # below this a window is an outsider (bystander, experimenter): dropped

# ---- per_mic mode: voice activity sources -----------------------------------
# Local microphones on this laptop: participant -> sounddevice device
# (index, name substring, or None for the default input). Run
# `python moderator.py --list-devices` to see the devices.
LOCAL_MICS = {
    "Boyan": 7,
}
# Other laptops run mic_client.py and send voice activity here over UDP.
UDP_ENABLED = True
UDP_PORT = 50555

SAMPLE_RATE = None               # None = device default (safest for USB / Bluetooth)
FRAME = 0.03                     # 30 ms analysis frames
CALIBRATION_S = 3.0              # quiet period for noise level at start
NOISE_FACTOR = 3.0               # speech = RMS above noise level x this (proposed)
NOISE_FLOOR = 0.002
CROSSTALK_RATIO = 2.0            # drop a frame if another mic is this much louder (0 = off)
CROSSTALK_WINDOW = 0.10          # s, how recent the other mic's frame must be
RECORD_AUDIO = True              # save each local mic to logs/*.wav for offline analysis

# While Furhat speaks its voice leaks into the microphones.
#   Room / laptop mics : MUTE_WHILE_ROBOT_SPEAKS = True,  BARGE_IN = False
#   Close-talk headsets: MUTE_WHILE_ROBOT_SPEAKS = False, BARGE_IN = True
MUTE_WHILE_ROBOT_SPEAKS = True
ROBOT_SPEECH_EXTRA = 2.0         # if not muted: threshold x this while robot speaks
BARGE_IN = False                 # stop robot speech when someone starts speaking
BARGE_IN_GRACE = 0.3             # s after robot starts speaking before barge-in counts
BARGE_IN_MIN_SPEECH = 0.15       # s of speech needed to count as barge-in

# ---- speech recognition -----------------------------------------------------
#   "furhat": Furhat's built-in (cloud) recognizer, robot microphone
#   "local" : faster-whisper on this laptop, on the voiceprint-mode utterances
#   "remote": the same, but on another computer running asr_server.py (the
#             desktop with the GPU); each utterance goes there over HTTP
#   "none"
ASR_BACKEND = "furhat"
LOCAL_ASR_MODEL = "large-v3-turbo"
LOCAL_ASR_CPU = False            # True on laptops without an NVIDIA GPU (use a small model)
REMOTE_ASR_URL = "http://riczhang3108.duckdns.org:8765"   # where asr_server.py runs
REMOTE_ASR_TOKEN_ENV = "ASR_TOKEN"   # password, the same on both computers: in api_keys.py
                                     # (ASR_TOKEN = "...") or the environment
REMOTE_ASR_TIMEOUT = 5.0         # s; on timeout the utterance gets no text, the session goes on
ASR_SERVER_PORT = 8765           # asr_server.py listens here; forward it on the router
ANSWER_WHEN_ADDRESSED = True     # policy A rule; applied in all policies
WAKE_WORDS = ["furhat", "fur hat", "for hat"]   # not "robot": scenarios may mention robots
ANSWER_SILENCE = 0.5             # s of group silence before answering
ANSWER_MAX_WAIT = 6.0            # s; answer even if speech is still being transcribed

# ---- what Furhat says when addressed (dialogue.py) ---------------------------
#   "llm"  : the chat model answers in one or two neutral sentences (no
#            recommendation, nothing the group has not mentioned); falls back
#            to the scenario's facts on error or timeout
#   "facts": cycle through the scenario's neutral facts, whatever was asked
RESPONDER = "llm"
# Chat model. The URL decides the API:
#   Claude (Messages API): "https://api.anthropic.com/v1/messages"
#   OpenAI-compatible:     "https://api.groq.com/openai/v1/chat/completions" (Groq),
#                          "https://api.openai.com/v1/chat/completions",
#                          "http://localhost:11434/v1/chat/completions" (local Ollama)
# The key goes in api_keys.py, which git ignores, in a variable named like
# LLM_API_KEY_ENV (ANTHROPIC_API_KEY = "sk-ant-..."); never put it in this file.
# If that is empty, the environment variable of the same name is used.
LLM_URL = "https://api.anthropic.com/v1/messages"
LLM_MODEL = "claude-haiku-5-5"
LLM_API_KEY_ENV = "ANTHROPIC_API_KEY"
# Groq instead:
#   LLM_URL = "https://api.groq.com/openai/v1/chat/completions"
#   LLM_MODEL = "openai/gpt-oss-120b"
#   LLM_API_KEY_ENV = "GROQ_API_KEY"
LLM_TIMEOUT = 5.0                # s; answers only: the group waits in silence meanwhile
LLM_ANSWER_MAX_TOKENS = 300      # answers; Claude models count thinking toward this limit
LLM_ANSWER_THINKING = "disabled" # Claude: no thinking before an answer (the group waits)
LLM_CONTEXT_S = 120.0            # transcript seconds sent with an answer request
TRANSCRIPT_DIR = "logs"          # who-said-what CSV per session

# ---- policy C with the chat model (lab 1) -------------------------------------
#   "llm"   : policies B and C (they differ only in the wordings, see C_WORDINGS).
#             Every C_LLM_INTERVAL s (if something new was said) the model fills
#             the templates from the round's transcript and gives each
#             candidate an eagerness, 0-1: how much Furhat should say it right now.
#             Once C_GAP s have passed since Furhat last spoke, the rolls start
#             when the group has been silent for
#                 C_START_SLOW - (C_START_SLOW - C_START_FAST) * E    (1.5 - E s)
#             where E is the pool's eagerness, the mean of the candidates'
#             eagerness weighted by itself (sum e^2 / sum e: leans to the high
#             ones; it is the expected eagerness of the candidate that is picked).
#             Then Furhat rolls a die every C_SPEAK_TICK s and speaks with
#             probability p per roll, until someone speaks (p = 0.2: 0.3 s after
#             the start 49%, 0.75 s 74%, 1.5 s 91%). The candidate is picked at
#             random weighted by its eagerness. Candidates below C_MIN_EAGERNESS
#             are never said. With no candidate at all (no reply yet, or all
#             expired) it says the group invite (eagerness C_FALLBACK_EAGERNESS);
#             not when the newest batch had only low candidates. Every C_ADAPT_EVERY
#             s, p goes up by C_SPEAK_P_STEP_UP if C said nothing in that time,
#             and down by C_SPEAK_P_STEP_DOWN if it said C_ADAPT_DOWN_AT sentences
#             or more; a step past C_SPEAK_P_MIN / C_SPEAK_P_MAX stops at the
#             bound. p goes back to C_SPEAK_P at each round.
#   "rules" : the original C (low-share trigger, experimenter-marked credit)
C_MODE = "llm"
C_LLM_INTERVAL = 5.0             # s between requests to the model (skipped if nothing new)
C_CONTEXT_S = None               # transcript seconds sent; None = the whole round
C_GAP = 10.0                     # s after Furhat's last speech before C may speak again
C_START_SLOW = 1.5               # s of group silence before the first roll at eagerness 0
C_START_FAST = 0.5               # ... and at eagerness 1 (linear in between)
C_FALLBACK_EAGERNESS = 0.2       # the group invite, said when there is no candidate
C_MIN_EAGERNESS = 0.3            # candidates below this are logged but never said; if a
                                 # batch has only such candidates, C stays quiet (no
                                 # group invite) until the next batch
C_SPEAK_TICK = 0.15              # s between rolls
C_SPEAK_P = 0.20                 # probability of speaking at each roll, at the start of a round
C_SPEAK_P_MIN = 0.10
C_SPEAK_P_MAX = 0.50
C_SPEAK_P_STEP_UP = 0.10         # nothing said in C_ADAPT_EVERY s
C_SPEAK_P_STEP_DOWN = 0.07       # C_ADAPT_DOWN_AT or more said in C_ADAPT_EVERY s
C_ADAPT_EVERY = 30.0             # s; the first window starts when C may first speak
C_ADAPT_DOWN_AT = 2              # this many C sentences in a window -> p goes down
C_CANDIDATE_MAX_AGE = 30.0       # s; older candidates are dropped
C_LLM_TIMEOUT = 8.0              # s; runs in the background, nobody waits for it
C_LLM_MAX_TOKENS = 1500          # Claude counts its (hidden) thinking toward this limit;
                                 # too low and the reply is cut off (stop_reason max_tokens)
C_LLM_EFFORT = "low"             # Claude: low | medium | high; less effort = less thinking, faster
C_LLM_TEMPERATURE = 0.4          # OpenAI-compatible endpoints only; Claude models get none
C_MAX_POINT_WORDS = 10           # longer slot fillers are rejected
C_MAX_OPTION_WORDS = 6
C_MAX_CONCERN_WORDS = 14
C_MAX_VAGUE_POINT_WORDS = 14
C_MAX_EXPLANATION_WORDS = 16
C_QUOTE_MATCH = 0.8              # templates 1, 4, 5, 6: share of the quote's words that must
                                 # appear in one utterance of the named person
C_MAX_OPTIONS = 4                # template 3 lists at most this many options (at least 2)
LLM_LOG_DIR = "logs"             # llm_<session>.jsonl: every prompt, raw reply, parsed result
# Template ids (1-6) are what the model returns; {slots} are filled by the
# program from the model's JSON. Policies B and C share everything (the model,
# its prompt, the timing, the candidates); they differ only in the wordings
# Furhat may use, kept in three blocks below:
#   C_WORDINGS_SHARED  credit a point (1) and the summary (3): the same in B and C
#   C_WORDINGS_B       direct call-out: each wording starts with "{name}," and
#                      Furhat looks at that person while it speaks
#   C_WORDINGS_C       face-saving: no wording names anyone
# When Furhat speaks it picks one wording at random from its policy's list for
# that template, among those whose slots are filled and not the one it used
# last time. The model sees the first C (or shared) wording of each template.
#   {name}         a participant (who said it; in 2: someone who has not given a view yet)
#   {point}        noun phrase: a concrete point someone raised ("the food hall being loud on Fridays")
#   {option}       one of the scenario's options, as the model named it ("the food hall");
#   {options}      2-4 of them, joined       the program checks the option ids (A-E)
#   {concern}      clause about an option ("the grill may take too long")
#   {vague_point}  clause about an option, no "you"/"I": a vague feeling or preference
#                  ("the menu sounds quite ordinary"); fits after "you said that" and "someone said that"
#   {explanation}  clause about an option, no "you"/"I": a plain-words reading, may include a guess
C_TEMPLATE_NAMES = {1: "credit a point", 2: "invite views on an option", 3: "summary",
                    4: "how big is a concern", 5: "ask to elaborate", 6: "offer a reading"}

C_WORDINGS_SHARED = {
    1: [
        "I heard {name} raise a point about {point}. How do the others see that?",
        "{name} brought up {point}. What do the rest of you think?",
        "{name} mentioned {point}. How does that sound to everyone?",
    ],
    3: [
        "So far, we have discussed {options}. Are there any other options?",
        "So far we've covered {options}. Do we have any other choices?",
        "We've talked about {options}. What else should we consider?",
        "Quick recap: {options}. Anything to add?",
    ],
}

C_WORDINGS_B = {   # policy B: name the person
    2: [
        "{name}, we haven't heard your view on {option} yet. Do you agree with the others, or do you have something to add?",
        "{name}, what do you think about {option}?",
    ],
    4: [
        "{name}, about the concern you mentioned that {concern}, is this a big or small problem?",
        "{name}, you mentioned that {concern}. How much does that matter to you?",
    ],
    5: [
        "{name}, you said that {vague_point}. Could you elaborate on that?",
        "{name}, you mentioned that {vague_point}. Could you say a bit more about it?",
        "{name}, when you said that {vague_point}, what did you have in mind?",
    ],
    6: [
        "{name}, you said that {vague_point}. Does that mean that {explanation}?",
        "{name}, when you said that {vague_point}, did you mean that {explanation}?",
    ],
}

C_WORDINGS_C = {   # policy C: name no one
    2: [
        "About {option}, does anyone have more to say?",
        "About {option}, are there any other opinions?",
    ],
    4: [
        "One concern was that {concern}. How big a problem is that for us?",
        "Someone mentioned that {concern}. How much do you care about it?",
        "There was a worry that {concern}. How much does that matter to everyone?",
    ],
    5: [
        "It was mentioned that {vague_point}. Could we hear a bit more about that?",
        "Someone said that {vague_point}. What might be behind that?",
    ],
    6: [
        "It was mentioned that {vague_point}. Could that mean that {explanation}?",
        "Someone said that {vague_point}. Might that mean that {explanation}?",
    ],
}

C_WORDINGS = {"B": dict(sorted({**C_WORDINGS_SHARED, **C_WORDINGS_B}.items())),
              "C": dict(sorted({**C_WORDINGS_SHARED, **C_WORDINGS_C}.items()))}
assert set(C_WORDINGS["B"]) == set(C_WORDINGS["C"]) == set(C_TEMPLATE_NAMES)

# ---- timing -----------------------------------------------------------------
ROUND_S = 480.0                  # hard stop (8 min): Furhat says "time_up"
ROUND_WARN_S = 360.0             # 6 min: Furhat says "time_warn" once (None = never)
ROUND_WARN_SILENCE = 1.0         # ... at the first group silence this long,
ROUND_WARN_MAX_WAIT = 10.0       # ... or this many s after ROUND_WARN_S at the latest
WINDOW = 60.0                   # rolling window for speaking share, s
MIN_ELAPSED = 5               # no intervention earlier in a round, s (proposed)
MIN_DENOM = 20.0                 # no share if (window - robot speech) < this, s (proposed)
THRESHOLD = 0.20                 # trigger when a member's share is below this
REQUIRE_LOWEST = True            # ... and strictly the lowest in the group
COOLDOWN = 60.0                  # min time between interventions, s (proposed)
SILENCE_BEFORE = 1.0             # rules mode / policy B: group silence before intervening, s
B_WAIT = 8.0
C_PAUSE = 4.0
CREDIT_EXPIRES = 20.0            # a marked C credit is dropped after this, s (proposed)
CREDIT_ASAP = False              # True: say a marked credit at the next silence,
                                 # False: only when a low-share trigger fires
USER_GONE_AFTER = 3.0
GAZE_FOLLOWS_SPEAKER = True      # same in all policies
# Nods (same in all policies): after a turn of at least NOD_MIN_TALK s, Furhat
# nods, at most every NOD_EVERY s. Voiceprint mode: when a segment ends (0.6 s
# of silence); other modes: NOD_AFTER s after the voice activity stops.
NOD_MIN_TALK = 2.0
NOD_AFTER = 0.4
NOD_EVERY = 6.0

# ---- scenarios -----------------------------------------------------------------
# One JSON file per scenario in SCENARIO_DIR (see scenarios/course_project.json):
#   key      experimenter key that selects it (one digit)
#   name     short id used in the logs
#   intro    what Furhat says when the round starts
#   options  [{"id": "A", "name": "...", "description": "..."}]; sent to the chat model
#   facts    neutral facts: the fallback answer when Furhat is addressed
#   topics   (optional) keys u/i/o in C_MODE = "rules"; default: the option names
# No role cards or scores: Furhat must not know anyone's hidden preferences.
SCENARIO_DIR = "scenarios"


def load_scenarios(folder=SCENARIO_DIR):
    import glob
    import json
    import os
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder)
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(path, encoding="utf-8") as f:
            sc = json.load(f)
        key = str(sc["key"])
        if len(key) != 1 or not key.isdigit() or key in out:
            raise ValueError(f"{path}: key {key!r} must be one digit and unique")
        sc.setdefault("options", [])
        sc.setdefault("facts", ["The group needs to agree on one option."])
        sc.setdefault("topics", [o["name"] for o in sc["options"]][:3])
        out[key] = sc
    if not out:
        raise FileNotFoundError(f"no scenario files (*.json) in {folder}")
    return out


SCENARIOS = load_scenarios()
DEFAULT_SCENARIO = "1"           # club_activity

# ---- robot lines (pre-written, identical voice in all conditions) ------------
LINES = {
    "greet": "Hi everyone, I am Furhat. I am a participant who may join in.",
    "greet_new": "Hi, nice to see you.",
    "round_start": "{intro}",
    "time_warn": "You have two more minutes to reach an agreement. Take your time.",  # ROUND_WARN_S
    "time_up": "Time is up. Thank you for the discussion. Please mark your final agreement on the paper.",   # ROUND_S ran out
    "thanks": "Thank you for the discussion.",                # experimenter ended the round (e)
    "B_topic": "{name}, what do you think about {topic}?",
    "B_plain": "{name}, what do you think?",
    "C_invite": "I would like to hear any other angles, take your time.",
    "C_credit": "I heard {name} raise a point about {topic}. How do the others see that?",
    "C_llm": "{text}",           # a filled C_WORDINGS sentence (C_MODE = "llm")
    "answer": "{fact}",
    "bye": "Thank you, goodbye.",
    # voiceprint enrollment; the robot looks at each member and calls them by name
    "enroll_intro": "Before we start, let's do a short round of introductions. "
                    "I will look at each of you in turn.",
    "enroll_ask": "{name}, could you tell us a little about yourself?",
    "enroll_more": "Thank you, {name}. Could you tell us a bit more, for example what you like to do?",
    "enroll_done": "Thank you, it is nice to meet you all. I am looking forward to "
                   "our discussions today, and I may join in from time to time.",
}

# ---- simulated voices (--sim-voice), for testing without people -------------
SIM_WEIGHTS = None               # e.g. {"Alex": 1.0, "Sam": 0.1}; None = last person quiet
