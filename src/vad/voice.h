#pragma once

// Module includes
#include "voice_commands.h" // VoiceCommand

// Core includes
#include <stdbool.h>

#define TTS_SAMPLE_RATE 22050
#define TTS_BUFFER_CAPACITY 2000000 // generous cap on one spoken reply
#define MAX_PHONEMES 4096

// Returns true if a microphone is available -- enough for voice commands.
// Dictation (open-vocabulary speech-to-text) additionally needs whisper.cpp;
// see isDictationAvailable().
bool initVoice(const char* whisperModelPath);
void freeVoice(void);
void updateVoice(void);
void startLiveListening(void);
void stopLiveListening(void);
bool isLiveListeningEnabled(void);
bool isUserSpeaking(void);
bool isTranscribing(void); // an utterance is being processed (command check and/or whisper)
bool pollTranscription(char* outText, int maxLen);
float getMicLevel(void);
bool isMicrophoneAvailable(void);
bool isDictationAvailable(void); // built with VOICE_ENABLED and the whisper model loaded

void speak(const char* text);
void stopSpeaking(void);
bool isSpeaking(void);
float getSpeakingLevel(void);

// ---- Voice commands (see voice_commands.h) ----
// Every utterance is checked against the recorded commands first; a
// confident match is delivered here instead of going to whisper.
bool pollVoiceCommand(VoiceCommand* outCommand);

// Recording: the next VOICE_CMD_MAX_TEMPLATES utterances become samples
// for command (turning listening on if needed). Each saved sample replaces
// the oldest once a command already has the maximum, and is written to
// VOICE_COMMANDS_PATH immediately.
void startCommandEnrollment(VoiceCommand command);
void cancelCommandEnrollment(void);
VoiceCommand getEnrollingCommand(void);  // VOICE_CMD_NONE when not recording
int getEnrollmentSamplesRemaining(void); // in the current recording session
int getCommandSampleCount(VoiceCommand command);
void clearCommandSamples(VoiceCommand command);

// Short, human-readable feedback about recording ("Got it -- say \"stop\"
// again"). Returns true once per new message.
bool pollVoiceStatus(char* outText, int maxLen);
