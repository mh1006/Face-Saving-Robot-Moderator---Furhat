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
#                 enrolled at the start of the warm-up (robot-led introductions)
VOICE_MODE = "per_mic"

# ---- voiceprint mode --------------------------------------------------------
SHARED_MIC = None                # device index / name substring; None = default input
# A member's turn ends at a natural pause, never mid-sentence:
#   >= ENROLL_SECONDS of speech and a pause of ENROLL_END_PAUSE, or
#   >= ENROLL_MIN of speech and a pause of ENROLL_END_PAUSE + 1 s;
#   less than ENROLL_MIN and a pause of ENROLL_ASK_PAUSE: the robot asks for more.
#   After ENROLL_MAX s the next short pause ends the turn (hard stop 15 s later).
ENROLL_SECONDS = 10.0   # 每人大约 12–15 秒就结束
ENROLL_MIN = 2        # 说得少于 6 秒才追问
ENROLL_MAX = 25.0
ENROLL_END_PAUSE = 2.0           # s of silence that means "I am done"
ENROLL_ASK_PAUSE = 4.0           # s of silence before asking for more
ROBOT_LABEL = "Furhat"           # the robot's own voice is enrolled under this label
SPK_MIN_SCORE = 0.30             # cosine similarity needed to accept a speaker
SPK_MIN_MARGIN = 0.08            # best must beat the second best by this
SAVE_VOICEPRINTS = False         # biometric data: off unless needed
SEGMENT_END_SILENCE = 0.6        # s of silence that ends an utterance
GAZE_LIVE_WINDOW = 1.5           # s of ongoing speech used to guess who talks (for gaze)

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
#   "none"
ASR_BACKEND = "furhat"
LOCAL_ASR_MODEL = "large-v3-turbo"
LOCAL_ASR_CPU = False            # True on laptops without an NVIDIA GPU (use a small model)
ANSWER_WHEN_ADDRESSED = True     # policy A rule; applied in all policies
WAKE_WORDS = ["furhat", "fur hat", "for hat", "robot"]
ANSWER_SILENCE = 0.5             # s of group silence before answering
ANSWER_MAX_WAIT = 6.0            # s; answer even if speech is still being transcribed

# ---- what Furhat says when addressed (dialogue.py) ---------------------------
#   "facts": cycle through the scenario's neutral facts (proposal: no opinions)
#   "llm"  : ask a chat model (any OpenAI-compatible endpoint, e.g. OpenAI or a
#            local Ollama); falls back to the facts on error or timeout
RESPONDER = "facts"
# Chat model, any OpenAI-compatible endpoint. Default: Groq free tier.
#   Groq:         "https://api.groq.com/openai/v1/chat/completions"
#   OpenAI:       "https://api.openai.com/v1/chat/completions"
#   local Ollama: "http://localhost:11434/v1/chat/completions"
# The key goes in api_keys.py (LLM_API_KEY = "gsk_..."), which git ignores; never
# put it in this file. If that is empty, the environment variable below is used.
LLM_URL = "https://api.groq.com/openai/v1/chat/completions"
LLM_MODEL = "openai/gpt-oss-120b"   # Groq retired llama-3.3-70b; python llm_test.py lists models
LLM_API_KEY_ENV = "GROQ_API_KEY"     # name of the environment variable with the key
LLM_TIMEOUT = 5.0                # s; the group waits in silence meanwhile
LLM_CONTEXT_S = 120.0            # transcript seconds sent to the model (fewer input tokens)
TRANSCRIPT_DIR = "logs"          # who-said-what CSV per session

# ---- policy C with the chat model (lab 1) -------------------------------------
#   "llm"   : every C_LLM_INTERVAL s the model fills the C_TEMPLATES from the
#             transcript; after C_GAP s since Furhat last spoke, at the first
#             SILENCE_BEFORE s of group silence Furhat says one candidate,
#             picked uniformly at random. No speaking-share trigger.
#   "rules" : the original C (low-share trigger, experimenter-marked credit)
C_MODE = "llm"
C_LLM_INTERVAL = 15.0            # s between requests to the model
C_GAP = 15.0                     # s after Furhat's last speech before C may speak again
C_CANDIDATE_MAX_AGE = 30.0       # s; older candidates are dropped
C_LLM_TIMEOUT = 8.0              # s; runs in the background, nobody waits for it
C_LLM_MAX_TOKENS = 400
C_LLM_TEMPERATURE = 0.4
C_MAX_TOPIC_WORDS = 6            # longer slot fillers are rejected
C_MAX_CONCERN_WORDS = 14
C_MAX_POINT_WORDS = 14          # template 4
C_QUOTE_MATCH = 0.8              # templates 1, 3, 4: share of the quote's words that must
                                 # appear in one utterance of the named person
C_MAX_TOPICS = 4                 # template 2 lists at most this many topics
LLM_LOG_DIR = "logs"             # llm_<session>.jsonl: every prompt, raw reply, parsed result
# Template ids are what the model returns; {slots} are filled by the program
# from the model's JSON, so the wording below is exactly what Furhat says.
C_TEMPLATES = {
    1: "I heard {name} raise a point about {topic}. How do the others see that?",
    2: "So far, we have discussed {topics}. Does anyone else have any other points?",
    3: "{name}, about the concern you mentioned that {concern}, is this a big or small problem?",
    4: "{name}, about the thing you mentioned that {point}, could you elaborate on that?",
}

# ---- timing -----------------------------------------------------------------
WARMUP_S = 180.0
ROUND_S = 360.0
WINDOW = 60.0                   # rolling window for speaking share, s
MIN_ELAPSED = 5               # no intervention earlier in a round, s (proposed)
MIN_DENOM = 20.0                 # no share if (window - robot speech) < this, s (proposed)
THRESHOLD = 0.20                 # trigger when a member's share is below this
REQUIRE_LOWEST = True            # ... and strictly the lowest in the group
COOLDOWN = 60.0                  # min time between interventions, s (proposed)
SILENCE_BEFORE = 1.0             # group silence (nobody speaking) required before intervening, s
B_WAIT = 8.0
C_PAUSE = 4.0
CREDIT_EXPIRES = 20.0            # a marked C credit is dropped after this, s (proposed)
CREDIT_ASAP = False              # True: say a marked credit at the next silence,
                                 # False: only when a low-share trigger fires
USER_GONE_AFTER = 3.0
GAZE_FOLLOWS_SPEAKER = True      # same in all policies
# Nods (same in all policies): after a member finishes a turn of at least
# NOD_MIN_TALK s, Furhat nods NOD_AFTER s later, at most every NOD_EVERY s.
NOD_MIN_TALK = 2.0
NOD_AFTER = 0.4
NOD_EVERY = 6.0

# ---- scenarios (hidden-profile tasks) ----------------------------------------
# Topics feed the experimenter panel (keys 1/2/3); neutral facts are what
# Furhat says when addressed. Neither uses card content.
SCENARIOS = {
    "7": {
        "name": "team_event",
        "intro": "Your team is planning a day out. There are three plans: "
                 "a boat trip, a cooking class, or an escape room. "
                 "Please discuss and agree on one plan.",
        "topics": ["the price", "the date", "the location"],
        "facts": ["The group needs to agree on one of the three plans.",
                  "Each plan has its own price, date and location."],
    },
    "8": {
        "name": "course_project",
        "intro": "Your group must split a course project. There are three ways "
                 "to divide the work. Please discuss and agree on one.",
        "topics": ["the workload", "the deadline", "the grading"],
        "facts": ["The group needs to agree on one way to divide the work.",
                  "Each option divides the tasks differently."],
    },
    "9": {
        "name": "study_trip",
        "intro": "Your class is choosing a study trip. There are three destinations. "
                 "Please discuss and agree on one.",
        "topics": ["the cost", "the travel time", "the program"],
        "facts": ["The group needs to agree on one destination.",
                  "Each destination has its own cost, travel time and program."],
    },
}
DEFAULT_SCENARIO = "7"

# ---- robot lines (pre-written, identical voice in all conditions) ------------
LINES = {
    "greet": "Hi everyone, I am Furhat. I am a participant who may join in.",
    "greet_new": "Hi, nice to see you.",
    "warmup": "Let's warm up. What did you do last weekend?",
    "round_start": "{intro}",
    "time_up": "Time is up. Thank you for the discussion.",
    "B_topic": "{name}, what do you think about {topic}?",
    "B_plain": "{name}, what do you think?",
    "C_invite": "I would like to hear any other angles, take your time.",
    "C_credit": "I heard {name} raise a point about {topic}. How do the others see that?",
    "C_llm": "{text}",           # a filled C_TEMPLATES sentence (C_MODE = "llm")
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
