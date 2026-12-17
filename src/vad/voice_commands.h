#pragma once

// Module includes
#include "audio_features.h" // FEATURE_DIM, ANALYSIS_HOP_MS

// Core includes
#include <stdbool.h>

// A fixed-vocabulary voice command recognizer, from scratch: the
// filterbank features from audio_features.c, compared with dynamic time
// warping (../tts/dtw.c) against short recordings of the user saying each
// command. This is template matching, not a trained model -- it only
// knows the handful of commands below, and only in the voice that
// recorded the templates (the Live panel's "Voice commands" card).
//
// voice.c runs every VAD-detected utterance through here first; anything
// that isn't a confident match goes on to whisper.cpp (when available).
//
// None of the functions below lock anything. voice.c calls them from its
// utterance worker thread and from the main thread, always under its own
// commands mutex.

#define VOICE_COMMANDS_PATH "voice_commands.bin"

#define VOICE_CMD_MAX_TEMPLATES 3   // recordings kept per command; recording a 4th replaces the oldest
#define VOICE_CMD_MAX_FRAMES    256 // 2.56 s at ANALYSIS_HOP_MS = 10
#define VOICE_CMD_MIN_FRAMES    12  // 120 ms of actual sound after trimming

// Utterances longer than this skip command matching entirely -- they're
// sentences meant for whisper, and skipping them keeps DTW cost bounded.
// Includes VAD's ~400 ms hangover tail, so the command itself can be
// about 2 s.
#define VOICE_CMD_MAX_UTTERANCE_MS 2500

// Leading/trailing frames quieter than (loudest frame - this) are
// trimmed before matching, so the silence VAD keeps around an utterance
// doesn't have to be warped into alignment. Features are natural-log RMS,
// so 3.0 is about 26 dB.
#define VOICE_CMD_TRIM_LOG_DROP 3.0f
#define VOICE_CMD_TRIM_PAD_FRAMES 2

// ...and when the room is loud relative to the speaker, frames are also
// trimmed unless they're this far above the noise level measured over
// the utterance's last few (silent, VAD-hangover) frames. 0.7 is ~6 dB.
#define VOICE_CMD_NOISE_TAIL_FRAMES 15
#define VOICE_CMD_NOISE_GATE_MARGIN 0.7f

// A template is skipped when one utterance is this many times longer than
// the other. DTW will happily warp "stop" onto a whole sentence; this
// rejects that cheaply before it gets the chance.
#define VOICE_CMD_MAX_DURATION_RATIO 1.8f

// Acceptance. A match must be under its command's threshold AND clearly
// better than the runner-up command (best < second * MARGIN_RATIO).
// With 2+ recordings, a command's threshold is calibrated from how far
// apart its own recordings are (mean pairwise distance * SCALE, clamped);
// with a single recording, DEFAULT is used. Distances are DTW's
// per-step mean Euclidean distance over mean-normalized log features.
//
// Starting values from a synthetic test (this project's own formant
// synthesizer as the "speaker", with pitch, speed, loudness and noise
// varied per take): repeats of an enrolled command landed at 0.3-0.9,
// unrelated words and phrases at 1.0 and up, and near-rhymes ("top" for
// "stop", "new cat" for "new chat") in between -- DTW over 8 bands can't
// reliably tell those apart. A real voice and microphone will differ;
// voice.c prints every match's distance and threshold so these can be
// tuned against real use.
#define VOICE_CMD_DEFAULT_THRESHOLD 0.90f
#define VOICE_CMD_THRESHOLD_SCALE   1.40f
#define VOICE_CMD_MIN_THRESHOLD     0.70f
#define VOICE_CMD_MAX_THRESHOLD     1.00f
#define VOICE_CMD_MARGIN_RATIO      0.85f

typedef enum
{
    VOICE_CMD_NONE = -1,
    VOICE_CMD_STOP = 0,  // "stop"     -- stop talking
    VOICE_CMD_REPEAT,    // "repeat"   -- say the last reply again
    VOICE_CMD_NEW_CHAT,  // "new chat" -- clear the conversation (and its memory)
    VOICE_CMD_MIC_OFF,   // "mic off"  -- stop listening
    NUM_VOICE_COMMANDS
} VoiceCommand;

typedef enum
{
    CMD_FEATURES_OK,
    CMD_FEATURES_TOO_SHORT,
    CMD_FEATURES_TOO_LONG
} CommandFeatureResult;

typedef struct
{
    float features[VOICE_CMD_MAX_FRAMES * FEATURE_DIM]; // row-major, frames x FEATURE_DIM
    int frames;
} CommandFeatures;

typedef struct
{
    VoiceCommand accepted;  // VOICE_CMD_NONE unless every check passed
    VoiceCommand closest;   // nearest command regardless of acceptance (VOICE_CMD_NONE if nothing was comparable)
    float distance;         // closest's distance
    float secondDistance;   // runner-up command's distance (FLT_MAX if none)
    float threshold;        // closest's acceptance threshold
} CommandMatch;

const char* voiceCommandPhrase(VoiceCommand command);      // what to say, e.g. "stop"
const char* voiceCommandDescription(VoiceCommand command); // what it does, e.g. "Stop talking"

// Extracts, trims and mean-normalizes features for one utterance. Pure --
// touches no module state, so it's safe to call without the lock.
CommandFeatureResult computeCommandFeatures(const float* samples, int sampleCount, int sampleRate, CommandFeatures* out);

// Adds a recording for command (replacing the oldest if it already has
// VOICE_CMD_MAX_TEMPLATES) and recalibrates that command's threshold.
bool addCommandTemplate(VoiceCommand command, const CommandFeatures* features);
int getCommandTemplateCount(VoiceCommand command);
float getCommandThreshold(VoiceCommand command);
void clearCommandTemplates(VoiceCommand command);
void clearAllCommandTemplates(void);

VoiceCommand matchVoiceCommand(const CommandFeatures* features, CommandMatch* outMatch);

bool saveCommandTemplates(const char* path);
bool loadCommandTemplates(const char* path);
