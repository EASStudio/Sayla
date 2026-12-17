// Module includes
#include "voice.h"
#include "raylib.h" 
#include "vad.h"
#include "voice_commands.h"
#include "../tts/text_to_phonemes.h"
#include "../tts/format_synth.h"

// Core includes
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <float.h>

// ===========================================================================
// Speaking: from-scratch formant synthesis (see ../tts/). No external
// library, so this is NOT gated behind VOICE_ENABLED -- it's always
// available. speak() and updateVoice()'s playback pump both run on the
// main thread only (nothing here has its own worker thread the way
// espeak's callback used to), so none of this needs the mutex the
// listening side below uses.
// ===========================================================================

static AudioStream ttsStream;
static bool ttsStreamReady = false;

static short ttsBuffer[TTS_BUFFER_CAPACITY];
static int ttsWritePos = 0; // end of rendered audio for the current reply
static int ttsReadPos = 0;  // next index handed to raylib's AudioStream
static bool speaking = false;
static float speakingLevel = 0.0f;

static void initSpeaking(void)
{
    // Must be called BEFORE LoadAudioStream() -- it sets the default
    // sub-buffer size used when a new stream is created (this is
    // raylib's own documented pattern, e.g. its audio_raw_stream.c
    // example). Without this, raylib's own internal default (smaller
    // than the 4096-sample chunks updateSpeaking() below feeds it)
    // caused a flood of "Attempting to write too many frames to
    // buffer" warnings on every single feed -- hundreds of console
    // writes per second, which is slow enough to badly stutter the
    // main thread. That thread is exactly where transcription handling
    // and speak() run, so this alone was a plausible root cause of
    // playback looking desynchronized from what was actually said,
    // separate from (and on top of) the polling race fixed earlier.
    SetAudioStreamBufferSizeDefault(8192); // comfortably above the 4096-sample chunk cap below
    ttsStream = LoadAudioStream(TTS_SAMPLE_RATE, 16, 1);
    ttsStreamReady = true;
}

static void freeSpeaking(void)
{
    if (ttsStreamReady)
    {
        UnloadAudioStream(ttsStream);
        ttsStreamReady = false;
    }
}

static void updateSpeaking(void)
{
    if (!ttsStreamReady) return;

    // A while loop, not a single if: raylib's own source confirms
    // AudioStream uses two internal sub-buffers, and
    // IsAudioStreamProcessed() reports true if EITHER ONE needs
    // refilling ("isSubBufferProcessed[0] || isSubBufferProcessed[1]").
    // A single "if" only ever refills one sub-buffer per call to this
    // function -- if both empty out in the same frame (plausible after
    // even a brief stall elsewhere), the second one sits empty until
    // the NEXT frame's check, which is an audible gap in playback, not
    // just a missed optimization. This matters here specifically:
    // reported symptom was audio "breaking up" repeatedly through a
    // reply, which is what recurring sub-buffer starvation sounds like.
    // Looping keeps feeding for as long as a sub-buffer still needs it
    // and there's data left to give it; it terminates on its own once
    // either condition goes false, and since raylib only ever has two
    // sub-buffers to refill, this can run at most a couple of times
    // per call even after a long stall, not runaway.
    while (ttsWritePos - ttsReadPos > 0 && IsAudioStreamProcessed(ttsStream))
    {
        int available = ttsWritePos - ttsReadPos;
        int chunk = available;
        if (chunk > 8192) chunk = 8192; // matches SetAudioStreamBufferSizeDefault(8192) in initSpeaking() -- more buffered playback time per feed, more margin before starvation

        // Real amplitude of the chunk actually being handed to playback
        // right now, not an average over the whole reply -- keeps the
        // ring honestly synced to what's actually about to be heard.
        double sumSquares = 0.0;
        for (int i = 0; i < chunk; i++)
        {
            double s = (double)ttsBuffer[ttsReadPos + i] / 32768.0;
            sumSquares += s * s;
        }
        float rms = (float)sqrt(sumSquares / chunk);
        speakingLevel = rms * 3.0f;
        if (speakingLevel > 1.0f) speakingLevel = 1.0f;

        UpdateAudioStream(ttsStream, &ttsBuffer[ttsReadPos], chunk);
        ttsReadPos += chunk;

        if (!IsAudioStreamPlaying(ttsStream))
        {
            // DIAGNOSTIC (temporary): if speak() logged a nonzero
            // sample count above but this never prints, the rendered
            // audio never actually started playing through raylib --
            // that would point at the AudioStream/audio-device side
            // specifically, not the synthesizer.
            printf("[voice] starting audio playback\n");
            PlayAudioStream(ttsStream);
        }
    }

    bool stillQueued = (ttsReadPos < ttsWritePos);
    speaking = stillQueued || IsAudioStreamPlaying(ttsStream);

    if (!speaking) speakingLevel = 0.0f;
}

void speak(const char* text)
{
    if (!ttsStreamReady || text == NULL || text[0] == '\0')
    {
        // DIAGNOSTIC (temporary): if this prints ttsStreamReady=0, the
        // AudioStream was never successfully created -- check for an
        // "AUDIO: Failed to initialize" line in the console right after
        // startup, since that would mean InitAudioDevice() itself
        // failed (a real, if unusual, hardware/driver issue), not
        // anything in this file.
        printf("[voice] speak() early-return: ttsStreamReady=%d, text=%s\n",
               ttsStreamReady, text ? "(non-null)" : "(NULL)");
        return;
    }

    static SpeechUnit units[MAX_PHONEMES];
    int phonemeCount = textToPhonemes(text, units, MAX_PHONEMES);

    // Synchronous, not threaded -- measured over 500x faster than
    // real-time even for a long reply (see formant_synth's own test),
    // so this can't cause a perceptible hitch the way a neural TTS call
    // could.
    int rendered = synthesizeSpeech(units, phonemeCount, ttsBuffer, TTS_BUFFER_CAPACITY, TTS_SAMPLE_RATE);

    // DIAGNOSTIC (temporary): confirms speak() was actually called and
    // shows exactly what got synthesized. If phonemeCount is 0, the text
    // itself didn't map to anything speakable (check what's actually
    // being passed in). If rendered is 0 despite a nonzero phonemeCount,
    // that's a real bug in formant_synth.c worth reporting back.
    printf("[voice] speak(\"%s\") -> %d sounds, %d samples rendered (%.2fs of audio)\n",
           text, phonemeCount, rendered, (double)rendered / TTS_SAMPLE_RATE);

    ttsWritePos = rendered;
    ttsReadPos = 0;
    speaking = (rendered > 0);
}

// Cuts off whatever is playing right now (the "stop" voice command).
// StopAudioStream() also marks both of raylib's sub-buffers as processed,
// so the next speak() starts cleanly instead of finishing the old reply.
void stopSpeaking(void)
{
    ttsWritePos = 0;
    ttsReadPos = 0;
    if (ttsStreamReady) StopAudioStream(ttsStream);
    speaking = false;
    speakingLevel = 0.0f;
}

bool isSpeaking(void) { return speaking; }
float getSpeakingLevel(void) { return speakingLevel; }

// ===========================================================================
// Listening: miniaudio (mic capture, compiled into raylib) + this
// project's own VAD (vad.c). Every utterance VAD detects then goes
// through the from-scratch voice command recognizer first
// (voice_commands.c -- audio_features.c's filterbank + dtw.c), and only
// what isn't a confident command match goes on to whisper.cpp.
//
// Capture, VAD and commands always build. Only whisper.cpp is gated
// behind VOICE_ENABLED, so a build without it still has a working mic
// ring and working voice commands -- just no open-vocabulary dictation.
// ===========================================================================

#include "miniaudio.h"

#ifdef VOICE_ENABLED
  #include "whisper.h"
  #define VOICE_CAPTURE_SAMPLE_RATE WHISPER_SAMPLE_RATE
#else
  #define VOICE_CAPTURE_SAMPLE_RATE 16000 // same rate whisper.cpp expects, so both builds capture identically
#endif

// ---- Portable mutex/thread shim ----------------------------------------
// Identical to the fix already proven in engine.c: SRWLOCK (not
// CRITICAL_SECTION) on Windows, since SRWLOCK_INIT is officially safe to
// zero-initialize statically and CRITICAL_SECTION is not.
//
// This file (unlike engine.c) also includes raylib.h above, for
// AudioStream -- and raylib.h and <windows.h> define three of the same
// names (Rectangle, CloseWindow, ShowCursor). NOGDI/NOUSER strip
// exactly the GDI/User32 declarations responsible for those three names
// out of <windows.h>; nothing this shim actually uses (SRWLOCK,
// _beginthreadex, WaitForSingleObject, CloseHandle) lives in GDI or
// User32, so this removes nothing needed.
#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #define NOGDI
  #define NOUSER
  #include <windows.h>
  #include <process.h>

  #define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
  #define pthread_mutex_t SRWLOCK
  #define pthread_mutex_lock(mtx) AcquireSRWLockExclusive(mtx) // no ", 0" result: nothing here checks it, and the unused comma value warns under -Wall
  #define pthread_mutex_unlock(mtx) ReleaseSRWLockExclusive(mtx)
  #define pthread_t HANDLE

  #define pthread_create(thread, attr, start_routine, arg) \
    (((*(thread) = (HANDLE)_beginthreadex( \
        NULL, 0, \
        (unsigned (__stdcall *)(void *))(start_routine), \
        (arg), 0, NULL)) == (HANDLE)-1) ? 1 : 0)

  #define pthread_join(thread, retval) \
    ((WaitForSingleObject((thread), INFINITE) == WAIT_OBJECT_0) ? \
    (CloseHandle(thread), 0) : -1)
#endif

#ifndef _WIN32
  #include <pthread.h>
#endif

#define CAPTURE_MAX_SAMPLES (30 * VOICE_CAPTURE_SAMPLE_RATE) // 30s cap on one VAD-detected utterance

#ifdef VOICE_ENABLED
static struct whisper_context* whisperCtx = NULL;
#endif

static ma_device captureDevice;
static bool captureDeviceReady = false;

// Guards every piece of state below it (touched from the miniaudio
// capture callback's own thread, the background utterance thread, and
// the main thread). A plain mutex inside an audio callback isn't what a
// professional low-latency audio engine would do, but for a personal
// project this is simple and correct, which matters more here.
static pthread_mutex_t voiceMutex = PTHREAD_MUTEX_INITIALIZER;

static float captureBuffer[CAPTURE_MAX_SAMPLES];
static int captureSampleCount = 0;
static bool liveListeningEnabled = false;
static bool userSpeaking = false;
static bool utterancePending = false;
static float micLevel = 0.0f;

static bool processingUtterance = false;
static bool transcriptionReady = false;
static char transcriptionText[4096];

static bool commandReady = false;
static VoiceCommand readyCommand = VOICE_CMD_NONE;

static VoiceCommand enrollingCommand = VOICE_CMD_NONE;
static int enrollRemaining = 0;
// Latched when an utterance STARTS, so clicking Record halfway through a
// sentence doesn't turn that sentence into a command sample.
static VoiceCommand utteranceEnrollTarget = VOICE_CMD_NONE;

static char statusText[128];
static bool statusReady = false;

// The UI reads sample counts every frame; it reads these copies (under
// voiceMutex, which is only ever held briefly) instead of taking
// commandsMutex, which the utterance thread holds for a whole DTW pass.
static int sampleCountSnapshot[NUM_VOICE_COMMANDS];

// Guards voice_commands.c's template store. Never held at the same time
// as voiceMutex -- every function below takes one, releases it, then
// takes the other -- so there's no lock-ordering deadlock to worry about.
static pthread_mutex_t commandsMutex = PTHREAD_MUTEX_INITIALIZER;

// Main thread only.
static pthread_t utteranceThread;
static bool utteranceThreadNeedsJoin = false;

// Call with voiceMutex held.
static void setStatusLocked(const char* text)
{
    strncpy(statusText, text, sizeof(statusText) - 1);
    statusText[sizeof(statusText) - 1] = '\0';
    statusReady = true;
}

// Fires on miniaudio's own internal audio thread, not the main thread.
// Does only cheap, bounded work -- deliberately does NOT create the
// utterance thread here; that happens from updateVoice() on the main
// thread instead (see utterancePending), since spawning a thread from
// inside a real-time audio callback risks a glitch.
static void captureCallback(ma_device* pDevice, void* pOutput, const void* pInput, ma_uint32 frameCount)
{
    (void)pDevice; (void)pOutput;
    const float* in = (const float*)pInput;

    // DIAGNOSTIC (temporary): prints exactly once, the first time
    // miniaudio actually delivers a buffer of mic audio to this
    // callback at all. If "capture device init: OK" printed but this
    // NEVER prints while listening is on, miniaudio opened a device
    // handle but isn't actually receiving audio from it -- often a
    // wrong/silent default input device, or a Windows privacy setting
    // blocking this specific app from the mic even though the device
    // itself opened without error.
    static bool loggedFirstCallback = false;
    if (!loggedFirstCallback)
    {
        printf("[voice] capture callback firing (frameCount=%u) -- miniaudio is delivering audio\n", frameCount);
        loggedFirstCallback = true;
    }

    pthread_mutex_lock(&voiceMutex);

    VadEvent event = vadProcess(in, (int)frameCount);

    // Use VAD's own level instead of a separately-computed raw RMS --
    // vadGetLevel() is already smoothed and normalized against the
    // adaptive noise floor, so "1.0" means "clearly above this room/mic's
    // own ambient level". Calling vadGetLevel() here (not from
    // getMicLevel(), which the main thread calls) matters: vad.c's
    // internals aren't separately mutex-protected, so reading them is
    // only safe from the same thread that calls vadProcess().
    micLevel = vadGetLevel();

    // DIAGNOSTIC (temporary): VAD events are naturally rare (once per
    // utterance boundary), so printing every one isn't spammy.
    if (event == VAD_EVENT_SPEECH_STARTED) printf("[voice] VAD: speech started\n");
    if (event == VAD_EVENT_SPEECH_ENDED) printf("[voice] VAD: speech ended, queuing for processing\n");

    // captureBuffer is single-buffered: ignore a new utterance while the
    // previous one is still being processed OR is captured but not yet
    // picked up by updateVoice() -- resetting captureSampleCount in that
    // gap would hand the utterance thread the start of the new utterance
    // instead of the finished one.
    if (event == VAD_EVENT_SPEECH_STARTED && !processingUtterance && !utterancePending)
    {
        captureSampleCount = 0;
        userSpeaking = true;
        utteranceEnrollTarget = enrollingCommand;
    }

    if (userSpeaking)
    {
        for (ma_uint32 i = 0; i < frameCount; i++)
            if (captureSampleCount < CAPTURE_MAX_SAMPLES)
                captureBuffer[captureSampleCount++] = in[i];
    }

    if (event == VAD_EVENT_SPEECH_ENDED && userSpeaking)
    {
        userSpeaking = false;
        utterancePending = true;
    }

    pthread_mutex_unlock(&voiceMutex);
}

// ---- Utterance processing (background thread) ----------------------------

static void handleEnrollmentSample(VoiceCommand target, CommandFeatureResult featureResult, const CommandFeatures* features)
{
    const char* phrase = voiceCommandPhrase(target);
    bool saved = false;
    bool written = false;
    int count = 0;
    float threshold = 0.0f;

    if (featureResult == CMD_FEATURES_OK)
    {
        pthread_mutex_lock(&commandsMutex);
        saved = addCommandTemplate(target, features);
        written = saved && saveCommandTemplates(VOICE_COMMANDS_PATH);
        count = getCommandTemplateCount(target);
        threshold = getCommandThreshold(target);
        pthread_mutex_unlock(&commandsMutex);

        printf("[voice] recorded sample for \"%s\": %d frames, now %d sample(s), threshold %.3f%s\n",
               phrase, features->frames, count, threshold, written ? "" : " (NOT written to disk)");
    }
    else
    {
        printf("[voice] recording for \"%s\" rejected: %s\n", phrase,
               featureResult == CMD_FEATURES_TOO_LONG ? "too long" : "too short");
    }

    char message[128];

    pthread_mutex_lock(&voiceMutex);

    if (saved)
    {
        sampleCountSnapshot[target] = count;

        if (enrollingCommand == target)
        {
            enrollRemaining--;
            if (enrollRemaining <= 0) enrollingCommand = VOICE_CMD_NONE;
        }

        if (enrollingCommand == target)
            snprintf(message, sizeof(message), "Got it -- say \"%s\" again (%d more)", phrase, enrollRemaining);
        else if (!written)
            snprintf(message, sizeof(message), "Saved \"%s\", but couldn't write %s", phrase, VOICE_COMMANDS_PATH);
        else
            snprintf(message, sizeof(message), "\"%s\" is ready (%d samples)", phrase, count);
    }
    else if (featureResult == CMD_FEATURES_TOO_LONG)
        snprintf(message, sizeof(message), "Too long -- say just \"%s\"", phrase);
    else if (featureResult == CMD_FEATURES_TOO_SHORT)
        snprintf(message, sizeof(message), "Didn't catch that -- say \"%s\" again", phrase);
    else
        snprintf(message, sizeof(message), "Couldn't store that sample of \"%s\"", phrase);

    setStatusLocked(message);
    pthread_mutex_unlock(&voiceMutex);
}

#ifdef VOICE_ENABLED
static void transcribeWithWhisper(const float* samples, int n, char* result, size_t resultSize)
{
    result[0] = '\0';

    struct whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    params.n_threads = 4;
    params.translate = false;
    params.no_context = true;
    params.no_timestamps = true;
    params.single_segment = true;
    params.print_special = false;
    params.print_progress = false;
    params.print_realtime = false;
    params.language = "en";
    params.detect_language = false;

    // DIAGNOSTIC (temporary): if "VAD: speech ended" printed but this
    // shows n=0 samples, the capture buffer was empty despite VAD
    // triggering (a real bug worth reporting back, not an environment
    // issue). If n is reasonable but whisper_full fails or the
    // transcribed text comes back empty, the model loaded but couldn't
    // make sense of the audio -- check the mic is actually the input
    // device you expect (some systems default to a virtual/silent
    // device), or try a larger whisper model.
    printf("[voice] transcribing %d captured samples (%.1fs of audio)\n", n, (double)n / VOICE_CAPTURE_SAMPLE_RATE);

    if (whisperCtx != NULL && n > 0 && whisper_full(whisperCtx, params, samples, n) == 0)
    {
        int segments = whisper_full_n_segments(whisperCtx);
        for (int i = 0; i < segments; i++)
        {
            const char* text = whisper_full_get_segment_text(whisperCtx, i);
            if (text != NULL)
                strncat(result, text, resultSize - strlen(result) - 1);
        }
    }

    printf("[voice] transcription result: \"%s\"\n", result);
}
#endif

// Runs off the main thread so neither DTW nor whisper_full() can freeze
// the UI. One utterance, three possible outcomes: a recording sample for
// the command being recorded, a recognized command, or (if neither, and
// whisper is available) a transcription.
static void* utteranceThreadFunc(void* arg)
{
    (void)arg;

    static float localBuffer[CAPTURE_MAX_SAMPLES]; // static: avoid a ~2MB stack frame
    static CommandFeatures features;               // static: ~8KB
    int n;
    VoiceCommand enrollTarget;

    pthread_mutex_lock(&voiceMutex);
    n = captureSampleCount;
    memcpy(localBuffer, captureBuffer, sizeof(float) * (size_t)n);
    enrollTarget = utteranceEnrollTarget;
    pthread_mutex_unlock(&voiceMutex);

    // Cheap: returns TOO_LONG immediately for anything over
    // VOICE_CMD_MAX_UTTERANCE_MS, before extracting a single frame.
    CommandFeatureResult featureResult = computeCommandFeatures(localBuffer, n, VOICE_CAPTURE_SAMPLE_RATE, &features);

    if (enrollTarget != VOICE_CMD_NONE)
    {
        handleEnrollmentSample(enrollTarget, featureResult, &features);

        pthread_mutex_lock(&voiceMutex);
        processingUtterance = false;
        pthread_mutex_unlock(&voiceMutex);
        return NULL;
    }

    VoiceCommand command = VOICE_CMD_NONE;
    if (featureResult == CMD_FEATURES_OK)
    {
        CommandMatch match;
        pthread_mutex_lock(&commandsMutex);
        command = matchVoiceCommand(&features, &match);
        pthread_mutex_unlock(&commandsMutex);

        // DIAGNOSTIC (temporary, but the main tuning aid): every command
        // check with its numbers. If a command you said shows up here as
        // "no match" with a distance only a little over the threshold,
        // re-record it (Voice commands card) or raise the thresholds in
        // voice_commands.h; if other speech gets accepted as a command,
        // lower them.
        if (match.closest == VOICE_CMD_NONE)
        {
            printf("[voice] command check: nothing comparable recorded (%d frames)\n", features.frames);
        }
        else
        {
            char runnerUp[32];
            if (match.secondDistance == FLT_MAX) snprintf(runnerUp, sizeof(runnerUp), "none");
            else snprintf(runnerUp, sizeof(runnerUp), "%.3f", match.secondDistance);

            printf("[voice] command check: closest \"%s\" distance %.3f, threshold %.3f, runner-up %s -> %s\n",
                   voiceCommandPhrase(match.closest), match.distance, match.threshold, runnerUp,
                   command != VOICE_CMD_NONE ? "ACCEPTED" : "no match");
        }
    }

    if (command != VOICE_CMD_NONE)
    {
        pthread_mutex_lock(&voiceMutex);
        readyCommand = command;
        commandReady = true;
        processingUtterance = false;
        pthread_mutex_unlock(&voiceMutex);
        return NULL;
    }

    char result[4096];
    result[0] = '\0';
    bool produced = false;

#ifdef VOICE_ENABLED
    if (whisperCtx != NULL)
    {
        transcribeWithWhisper(localBuffer, n, result, sizeof(result));
        produced = true;
    }
    else
    {
        printf("[voice] not a command, and the whisper model isn't loaded -- utterance dropped\n");
    }
#else
    printf("[voice] not a command, and this build has no whisper.cpp (SAYLA_ENABLE_VOICE=OFF) -- utterance dropped\n");
#endif

    pthread_mutex_lock(&voiceMutex);
    if (produced)
    {
        strncpy(transcriptionText, result, sizeof(transcriptionText) - 1);
        transcriptionText[sizeof(transcriptionText) - 1] = '\0';
        transcriptionReady = true;
    }
    processingUtterance = false;
    pthread_mutex_unlock(&voiceMutex);

    return NULL;
}

// ---- Public API --------------------------------------------------------------

bool initVoice(const char* whisperModelPath)
{
    initSpeaking();

    pthread_mutex_lock(&commandsMutex);
    bool commandsLoaded = loadCommandTemplates(VOICE_COMMANDS_PATH);
    int counts[NUM_VOICE_COMMANDS];
    int totalSamples = 0;
    for (int c = 0; c < NUM_VOICE_COMMANDS; c++)
    {
        counts[c] = getCommandTemplateCount((VoiceCommand)c);
        totalSamples += counts[c];
    }
    pthread_mutex_unlock(&commandsMutex);

    pthread_mutex_lock(&voiceMutex);
    for (int c = 0; c < NUM_VOICE_COMMANDS; c++) sampleCountSnapshot[c] = counts[c];
    pthread_mutex_unlock(&voiceMutex);

    if (commandsLoaded)
        printf("[voice] voice commands: %d recorded sample(s) loaded from %s\n", totalSamples, VOICE_COMMANDS_PATH);
    else
        printf("[voice] voice commands: nothing loaded from %s (record some in the Live panel)\n", VOICE_COMMANDS_PATH);

#ifdef VOICE_ENABLED
    struct whisper_context_params cparams = whisper_context_default_params();
    whisperCtx = whisper_init_from_file_with_params(whisperModelPath, cparams);
    if (whisperCtx == NULL)
    {
        // DIAGNOSTIC (temporary): if this prints, the ggml model file
        // at whisperModelPath either doesn't exist or failed to parse.
        // Voice commands still work; dictation doesn't. Check the path
        // is correct relative to wherever you're actually running the
        // .exe from (not necessarily your project root), and that the
        // file downloaded completely.
        printf("[voice] whisper_init_from_file_with_params FAILED for path: %s -- voice commands only\n", whisperModelPath);
    }
    else
    {
        printf("[voice] whisper model loaded OK: %s\n", whisperModelPath);
    }
#else
    (void)whisperModelPath;
    printf("[voice] built without whisper.cpp -- voice commands only, no dictation\n");
#endif

    ma_device_config config = ma_device_config_init(ma_device_type_capture);
    config.capture.format = ma_format_f32;
    config.capture.channels = 1;
    config.sampleRate = VOICE_CAPTURE_SAMPLE_RATE;
    config.dataCallback = captureCallback;
    config.pUserData = NULL;

    captureDeviceReady = (ma_device_init(NULL, &config, &captureDevice) == MA_SUCCESS);
    // DIAGNOSTIC (temporary): if this prints FAILED, miniaudio couldn't
    // open a capture device at all -- likely no microphone available,
    // a permissions issue (Windows mic privacy settings can block
    // this per-app), or another application holding it exclusively.
    printf("[voice] capture device init: %s\n", captureDeviceReady ? "OK" : "FAILED");

    initVAD(VOICE_CAPTURE_SAMPLE_RATE);

    return captureDeviceReady;
}

void freeVoice(void)
{
    if (liveListeningEnabled)
        stopLiveListening();

    if (utteranceThreadNeedsJoin)
    {
        pthread_join(utteranceThread, NULL);
        utteranceThreadNeedsJoin = false;
    }

    if (captureDeviceReady)
    {
        ma_device_uninit(&captureDevice);
        captureDeviceReady = false;
    }

#ifdef VOICE_ENABLED
    if (whisperCtx != NULL)
    {
        whisper_free(whisperCtx);
        whisperCtx = NULL;
    }
#endif

    freeSpeaking();
}

void updateVoice(void)
{
    updateSpeaking();

    // VAD -> utterance thread handoff. Thread creation deliberately
    // happens here (main thread), not inside captureCallback().
    pthread_mutex_lock(&voiceMutex);
    bool busy = processingUtterance;
    bool pending = utterancePending;
    if (pending && !busy)
    {
        // Left set while busy instead of dropped: captureCallback won't
        // overwrite a pending utterance, so it's safe to pick it up once
        // the current one finishes.
        utterancePending = false;
        processingUtterance = true;
        transcriptionReady = false;
    }
    pthread_mutex_unlock(&voiceMutex);

    // A finished thread still has to be joined, or every utterance leaks
    // a thread handle (Windows) / thread resources (pthreads). The
    // previous thread has already cleared processingUtterance by the time
    // busy reads false, so this join returns right away.
    if (!busy && utteranceThreadNeedsJoin)
    {
        pthread_join(utteranceThread, NULL);
        utteranceThreadNeedsJoin = false;
    }

    if (pending && !busy)
    {
        if (pthread_create(&utteranceThread, NULL, utteranceThreadFunc, NULL) == 0)
        {
            utteranceThreadNeedsJoin = true;
        }
        else
        {
            printf("[voice] couldn't start the utterance thread -- utterance dropped\n");
            pthread_mutex_lock(&voiceMutex);
            processingUtterance = false;
            pthread_mutex_unlock(&voiceMutex);
        }
    }
}

void startLiveListening(void)
{
    if (!captureDeviceReady || liveListeningEnabled) return;

    pthread_mutex_lock(&voiceMutex);
    captureSampleCount = 0;
    userSpeaking = false;
    utterancePending = false;
    micLevel = 0.0f;
    pthread_mutex_unlock(&voiceMutex);

    resetVAD();

    if (ma_device_start(&captureDevice) != MA_SUCCESS)
    {
        printf("[voice] ma_device_start FAILED -- listening stays off\n");
        return;
    }
    liveListeningEnabled = true;
}

void stopLiveListening(void)
{
    if (!liveListeningEnabled) return;

    ma_device_stop(&captureDevice);
    liveListeningEnabled = false;

    pthread_mutex_lock(&voiceMutex);
    // Discard any partial utterance -- the user turned listening off
    // mid-sentence, so processing a truncated fragment isn't useful.
    userSpeaking = false;
    utterancePending = false;
    micLevel = 0.0f;

    if (enrollingCommand != VOICE_CMD_NONE)
    {
        enrollingCommand = VOICE_CMD_NONE;
        enrollRemaining = 0;
        setStatusLocked("Recording stopped");
    }
    pthread_mutex_unlock(&voiceMutex);
}

bool isLiveListeningEnabled(void) { return liveListeningEnabled; }
bool isMicrophoneAvailable(void) { return captureDeviceReady; }

bool isDictationAvailable(void)
{
#ifdef VOICE_ENABLED
    return whisperCtx != NULL;
#else
    return false;
#endif
}

bool isUserSpeaking(void)
{
    pthread_mutex_lock(&voiceMutex);
    bool result = userSpeaking;
    pthread_mutex_unlock(&voiceMutex);
    return result;
}

bool isTranscribing(void)
{
    pthread_mutex_lock(&voiceMutex);
    bool result = processingUtterance;
    pthread_mutex_unlock(&voiceMutex);
    return result;
}

bool pollTranscription(char* outText, int maxLen)
{
    bool result = false;

    pthread_mutex_lock(&voiceMutex);
    if (transcriptionReady)
    {
        strncpy(outText, transcriptionText, (size_t)maxLen - 1);
        outText[maxLen - 1] = '\0';
        transcriptionReady = false;
        result = true;
    }
    pthread_mutex_unlock(&voiceMutex);

    return result;
}

float getMicLevel(void)
{
    pthread_mutex_lock(&voiceMutex);
    float level = micLevel;
    pthread_mutex_unlock(&voiceMutex);
    return level;
}

bool pollVoiceCommand(VoiceCommand* outCommand)
{
    bool result = false;

    pthread_mutex_lock(&voiceMutex);
    if (commandReady)
    {
        if (outCommand) *outCommand = readyCommand;
        commandReady = false;
        result = true;
    }
    pthread_mutex_unlock(&voiceMutex);

    return result;
}

void startCommandEnrollment(VoiceCommand command)
{
    if (command < 0 || command >= NUM_VOICE_COMMANDS) return;

    if (!captureDeviceReady)
    {
        pthread_mutex_lock(&voiceMutex);
        setStatusLocked("No microphone available");
        pthread_mutex_unlock(&voiceMutex);
        return;
    }

    startLiveListening(); // no-op if already on

    char message[128];
    snprintf(message, sizeof(message), "Say \"%s\" (%d times)", voiceCommandPhrase(command), VOICE_CMD_MAX_TEMPLATES);

    pthread_mutex_lock(&voiceMutex);
    enrollingCommand = command;
    enrollRemaining = VOICE_CMD_MAX_TEMPLATES;
    setStatusLocked(message);
    pthread_mutex_unlock(&voiceMutex);
}

void cancelCommandEnrollment(void)
{
    pthread_mutex_lock(&voiceMutex);
    if (enrollingCommand != VOICE_CMD_NONE)
    {
        enrollingCommand = VOICE_CMD_NONE;
        enrollRemaining = 0;
        setStatusLocked("Recording stopped");
    }
    pthread_mutex_unlock(&voiceMutex);
}

VoiceCommand getEnrollingCommand(void)
{
    pthread_mutex_lock(&voiceMutex);
    VoiceCommand command = enrollingCommand;
    pthread_mutex_unlock(&voiceMutex);
    return command;
}

int getEnrollmentSamplesRemaining(void)
{
    pthread_mutex_lock(&voiceMutex);
    int remaining = (enrollingCommand != VOICE_CMD_NONE) ? enrollRemaining : 0;
    pthread_mutex_unlock(&voiceMutex);
    return remaining;
}

int getCommandSampleCount(VoiceCommand command)
{
    if (command < 0 || command >= NUM_VOICE_COMMANDS) return 0;

    pthread_mutex_lock(&voiceMutex);
    int count = sampleCountSnapshot[command];
    pthread_mutex_unlock(&voiceMutex);
    return count;
}

void clearCommandSamples(VoiceCommand command)
{
    if (command < 0 || command >= NUM_VOICE_COMMANDS) return;

    // May wait for an in-progress DTW pass -- a few milliseconds at most,
    // and only when the user clicks.
    pthread_mutex_lock(&commandsMutex);
    clearCommandTemplates(command);
    bool written = saveCommandTemplates(VOICE_COMMANDS_PATH);
    pthread_mutex_unlock(&commandsMutex);

    char message[128];
    if (written) snprintf(message, sizeof(message), "Cleared \"%s\"", voiceCommandPhrase(command));
    else snprintf(message, sizeof(message), "Cleared \"%s\" for this session (couldn't write %s)", voiceCommandPhrase(command), VOICE_COMMANDS_PATH);

    pthread_mutex_lock(&voiceMutex);
    sampleCountSnapshot[command] = 0;
    setStatusLocked(message);
    pthread_mutex_unlock(&voiceMutex);
}

bool pollVoiceStatus(char* outText, int maxLen)
{
    bool result = false;

    pthread_mutex_lock(&voiceMutex);
    if (statusReady)
    {
        strncpy(outText, statusText, (size_t)maxLen - 1);
        outText[maxLen - 1] = '\0';
        statusReady = false;
        result = true;
    }
    pthread_mutex_unlock(&voiceMutex);

    return result;
}
