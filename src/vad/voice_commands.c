// Module includes
#include "voice_commands.h"
#include "audio_features.h"
#include "../tts/dtw.h"

// Core includes
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <float.h>

#define VOICE_CMD_FILE_MAGIC   0x53564331 // "SVC1"
#define VOICE_CMD_FILE_VERSION 1

static const char* commandPhrases[NUM_VOICE_COMMANDS] = {
    "stop", "repeat", "new chat", "mic off"
};

static const char* commandDescriptions[NUM_VOICE_COMMANDS] = {
    "Stop talking", "Say the last reply again", "Clear the conversation", "Stop listening"
};

static CommandFeatures templates[NUM_VOICE_COMMANDS][VOICE_CMD_MAX_TEMPLATES];
static int templateCounts[NUM_VOICE_COMMANDS];
static float calibratedThresholds[NUM_VOICE_COMMANDS]; // only meaningful with 2+ templates, see thresholdFor()

static bool isValidCommand(VoiceCommand command)
{
    return command >= 0 && command < NUM_VOICE_COMMANDS;
}

const char* voiceCommandPhrase(VoiceCommand command)
{
    return isValidCommand(command) ? commandPhrases[command] : "";
}

const char* voiceCommandDescription(VoiceCommand command)
{
    return isValidCommand(command) ? commandDescriptions[command] : "";
}

// ---- Feature preparation ------------------------------------------------

static float frameLoudness(const float* frame)
{
    float sum = 0.0f;
    for (int d = 0; d < FEATURE_DIM; d++) sum += frame[d];
    return sum / (float)FEATURE_DIM;
}

CommandFeatureResult computeCommandFeatures(const float* samples, int sampleCount, int sampleRate, CommandFeatures* out)
{
    out->frames = 0;

    long maxSamples = (long)sampleRate * VOICE_CMD_MAX_UTTERANCE_MS / 1000;
    if (sampleCount > maxSamples) return CMD_FEATURES_TOO_LONG;

    int frames = extractFeatures(samples, sampleCount, sampleRate, out->features, VOICE_CMD_MAX_FRAMES);
    if (frames < VOICE_CMD_MIN_FRAMES) return CMD_FEATURES_TOO_SHORT;

    // Trim quiet frames off both ends, relative to this utterance's own
    // loudest frame (so it works the same for a quiet or loud speaker).
    float peak = -FLT_MAX;
    for (int f = 0; f < frames; f++)
    {
        float loudness = frameLoudness(&out->features[f * FEATURE_DIM]);
        if (loudness > peak) peak = loudness;
    }

    float floorLevel = peak - VOICE_CMD_TRIM_LOG_DROP;

    // VAD only ends an utterance after ~400 ms below its own threshold, so
    // the last frames are the room's background noise. When the speaker
    // is quiet relative to that noise, "peak - DROP" sits below the noise
    // and nothing gets trimmed; gating just above the measured noise
    // fixes that. Never gates closer than 0.5 to the peak, so a
    // non-VAD caller with no silent tail still keeps its loud frames.
    int tailFrames = frames / 4;
    if (tailFrames > VOICE_CMD_NOISE_TAIL_FRAMES) tailFrames = VOICE_CMD_NOISE_TAIL_FRAMES;
    if (tailFrames > 0)
    {
        float tailLevel = 0.0f;
        for (int f = frames - tailFrames; f < frames; f++)
            tailLevel += frameLoudness(&out->features[f * FEATURE_DIM]);
        tailLevel /= (float)tailFrames;

        float noiseGate = tailLevel + VOICE_CMD_NOISE_GATE_MARGIN;
        if (noiseGate > peak - 0.5f) noiseGate = peak - 0.5f;
        if (noiseGate > floorLevel) floorLevel = noiseGate;
    }

    int first = 0;
    int last = frames - 1;
    while (first < last && frameLoudness(&out->features[first * FEATURE_DIM]) < floorLevel) first++;
    while (last > first && frameLoudness(&out->features[last * FEATURE_DIM]) < floorLevel) last--;

    first -= VOICE_CMD_TRIM_PAD_FRAMES;
    last += VOICE_CMD_TRIM_PAD_FRAMES;
    if (first < 0) first = 0;
    if (last > frames - 1) last = frames - 1;

    int kept = last - first + 1;
    if (kept < VOICE_CMD_MIN_FRAMES) return CMD_FEATURES_TOO_SHORT;

    if (first > 0)
        memmove(out->features, &out->features[first * FEATURE_DIM], sizeof(float) * (size_t)kept * FEATURE_DIM);

    // Per-band mean normalization over the kept frames: subtracting each
    // band's average removes overall loudness and the microphone's own
    // frequency coloring, which otherwise dominate the distance (the
    // same word said 6 dB louder would look like a different word).
    for (int d = 0; d < FEATURE_DIM; d++)
    {
        double mean = 0.0;
        for (int f = 0; f < kept; f++) mean += out->features[f * FEATURE_DIM + d];
        mean /= (double)kept;

        for (int f = 0; f < kept; f++) out->features[f * FEATURE_DIM + d] -= (float)mean;
    }

    out->frames = kept;
    return CMD_FEATURES_OK;
}

// ---- Template store ---------------------------------------------------------

static bool durationsComparable(int aFrames, int bFrames)
{
    float longer = (float)(aFrames > bFrames ? aFrames : bFrames);
    float shorter = (float)(aFrames < bFrames ? aFrames : bFrames);
    return shorter > 0.0f && longer / shorter <= VOICE_CMD_MAX_DURATION_RATIO;
}

static float templateDistance(const CommandFeatures* a, const CommandFeatures* b)
{
    return dtwDistance(a->features, a->frames, b->features, b->frames);
}

// With 2+ recordings, "how different can this command sound and still be
// this command" is measured from the recordings themselves rather than
// guessed. SCALE leaves headroom above that spread; the clamps keep one
// unusually consistent (or inconsistent) pair from making the command
// impossible to trigger (or trigger on anything).
static void recalibrateThreshold(VoiceCommand command)
{
    int count = templateCounts[command];
    calibratedThresholds[command] = VOICE_CMD_DEFAULT_THRESHOLD;
    if (count < 2) return;

    double sum = 0.0;
    int pairs = 0;
    for (int i = 0; i < count; i++)
    {
        for (int j = i + 1; j < count; j++)
        {
            float d = templateDistance(&templates[command][i], &templates[command][j]);
            if (d == FLT_MAX) continue;
            sum += d;
            pairs++;
        }
    }

    if (pairs == 0) return;

    float threshold = (float)(sum / pairs) * VOICE_CMD_THRESHOLD_SCALE;
    if (threshold < VOICE_CMD_MIN_THRESHOLD) threshold = VOICE_CMD_MIN_THRESHOLD;
    if (threshold > VOICE_CMD_MAX_THRESHOLD) threshold = VOICE_CMD_MAX_THRESHOLD;
    calibratedThresholds[command] = threshold;
}

static float thresholdFor(VoiceCommand command)
{
    return (templateCounts[command] >= 2) ? calibratedThresholds[command] : VOICE_CMD_DEFAULT_THRESHOLD;
}

bool addCommandTemplate(VoiceCommand command, const CommandFeatures* features)
{
    if (!isValidCommand(command) || features == NULL) return false;
    if (features->frames < VOICE_CMD_MIN_FRAMES || features->frames > VOICE_CMD_MAX_FRAMES) return false;

    int count = templateCounts[command];
    if (count == VOICE_CMD_MAX_TEMPLATES)
    {
        // Drop the oldest: re-recording a command refines it over time
        // instead of refusing once it's "full".
        memmove(&templates[command][0], &templates[command][1],
                sizeof(CommandFeatures) * (size_t)(VOICE_CMD_MAX_TEMPLATES - 1));
        count--;
    }

    CommandFeatures* slot = &templates[command][count];
    slot->frames = features->frames;
    memcpy(slot->features, features->features, sizeof(float) * (size_t)features->frames * FEATURE_DIM);
    templateCounts[command] = count + 1;

    recalibrateThreshold(command);
    return true;
}

int getCommandTemplateCount(VoiceCommand command)
{
    return isValidCommand(command) ? templateCounts[command] : 0;
}

float getCommandThreshold(VoiceCommand command)
{
    return isValidCommand(command) ? thresholdFor(command) : 0.0f;
}

void clearCommandTemplates(VoiceCommand command)
{
    if (!isValidCommand(command)) return;
    templateCounts[command] = 0;
}

void clearAllCommandTemplates(void)
{
    for (int c = 0; c < NUM_VOICE_COMMANDS; c++)
        clearCommandTemplates((VoiceCommand)c);
}

VoiceCommand matchVoiceCommand(const CommandFeatures* features, CommandMatch* outMatch)
{
    VoiceCommand best = VOICE_CMD_NONE;
    float bestDistance = FLT_MAX;
    float secondDistance = FLT_MAX;

    for (int c = 0; c < NUM_VOICE_COMMANDS; c++)
    {
        float commandBest = FLT_MAX;
        for (int t = 0; t < templateCounts[c]; t++)
        {
            const CommandFeatures* tmpl = &templates[c][t];
            if (!durationsComparable(features->frames, tmpl->frames)) continue;

            float d = templateDistance(features, tmpl);
            if (d < commandBest) commandBest = d;
        }

        if (commandBest < bestDistance)
        {
            secondDistance = bestDistance;
            bestDistance = commandBest;
            best = (VoiceCommand)c;
        }
        else if (commandBest < secondDistance)
        {
            secondDistance = commandBest;
        }
    }

    VoiceCommand accepted = best;
    if (best == VOICE_CMD_NONE) accepted = VOICE_CMD_NONE;
    else if (bestDistance > thresholdFor(best)) accepted = VOICE_CMD_NONE;
    else if (secondDistance != FLT_MAX && bestDistance > secondDistance * VOICE_CMD_MARGIN_RATIO) accepted = VOICE_CMD_NONE;

    if (outMatch)
    {
        outMatch->accepted = accepted;
        outMatch->closest = best;
        outMatch->distance = bestDistance;
        outMatch->secondDistance = secondDistance;
        outMatch->threshold = (best != VOICE_CMD_NONE) ? thresholdFor(best) : 0.0f;
    }

    return accepted;
}

// ---- Persistence -------------------------------------------------------------

static bool writeInt32(FILE* f, int32_t value)
{
    uint32_t u = (uint32_t)value;
    uint8_t bytes[4] = {
        (uint8_t)(u & 0xFF), (uint8_t)((u >> 8) & 0xFF),
        (uint8_t)((u >> 16) & 0xFF), (uint8_t)((u >> 24) & 0xFF)
    };
    return fwrite(bytes, 1, 4, f) == 4;
}

static bool readInt32(FILE* f, int32_t* value)
{
    uint8_t bytes[4];
    if (fread(bytes, 1, 4, f) != 4) return false;
    uint32_t u = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
                 ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    *value = (int32_t)u;
    return true;
}

// memcpy into a same-sized integer, not a pointer cast -- see cache.c's
// writePortableDouble for why.
static bool writeFloat32(FILE* f, float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return writeInt32(f, (int32_t)bits);
}

static bool readFloat32(FILE* f, float* value)
{
    int32_t raw;
    if (!readInt32(f, &raw)) return false;
    uint32_t bits = (uint32_t)raw;
    memcpy(value, &bits, sizeof(bits));
    return true;
}

bool saveCommandTemplates(const char* path)
{
    FILE* f = fopen(path, "wb");
    if (!f) return false;

    bool ok = true;
    ok = ok && writeInt32(f, VOICE_CMD_FILE_MAGIC);
    ok = ok && writeInt32(f, VOICE_CMD_FILE_VERSION);
    ok = ok && writeInt32(f, FEATURE_DIM);
    ok = ok && writeInt32(f, NUM_VOICE_COMMANDS);

    for (int c = 0; c < NUM_VOICE_COMMANDS && ok; c++)
    {
        ok = ok && writeInt32(f, templateCounts[c]);
        for (int t = 0; t < templateCounts[c] && ok; t++)
        {
            const CommandFeatures* tmpl = &templates[c][t];
            ok = ok && writeInt32(f, tmpl->frames);

            int values = tmpl->frames * FEATURE_DIM;
            for (int i = 0; i < values && ok; i++)
                ok = ok && writeFloat32(f, tmpl->features[i]);
        }
    }

    if (fclose(f) != 0) ok = false;
    if (!ok) remove(path); // don't leave a half-written file behind

    return ok;
}

bool loadCommandTemplates(const char* path)
{
    clearAllCommandTemplates();

    FILE* f = fopen(path, "rb");
    if (!f) return false;

    int32_t magic = 0, version = 0, featureDim = 0, fileCommands = 0;
    bool ok = readInt32(f, &magic) && readInt32(f, &version) &&
              readInt32(f, &featureDim) && readInt32(f, &fileCommands);

    ok = ok && magic == VOICE_CMD_FILE_MAGIC && version == VOICE_CMD_FILE_VERSION &&
         featureDim == FEATURE_DIM && fileCommands >= 0 && fileCommands <= 64;

    static CommandFeatures scratch; // static: ~8 KB, keep it off the stack

    // Commands are only ever appended to the enum, so a file from a build
    // with fewer commands still loads; entries past NUM_VOICE_COMMANDS
    // (from a newer build) are read and discarded.
    for (int c = 0; c < fileCommands && ok; c++)
    {
        int32_t count = 0;
        ok = readInt32(f, &count) && count >= 0 && count <= 64;

        for (int t = 0; t < count && ok; t++)
        {
            int32_t frames = 0;
            ok = readInt32(f, &frames) && frames >= VOICE_CMD_MIN_FRAMES && frames <= VOICE_CMD_MAX_FRAMES;
            if (!ok) break;

            scratch.frames = frames;
            int values = frames * FEATURE_DIM;
            for (int i = 0; i < values && ok; i++)
                ok = readFloat32(f, &scratch.features[i]);

            if (ok && c < NUM_VOICE_COMMANDS)
                addCommandTemplate((VoiceCommand)c, &scratch);
        }
    }

    fclose(f);

    if (!ok) clearAllCommandTemplates(); // all or nothing
    return ok;
}
