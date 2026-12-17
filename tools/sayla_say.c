// SaylaSay: speaks a line of text to a WAV file.
//
// The voice lives inside the app, where the only way to hear it is to
// run the window and talk to it. That is a poor way to work on speech,
// so this tool exposes the same two steps the app uses -- text to
// sounds, sounds to samples -- and writes the result where it can be
// listened to, measured, or fed to a speech recognizer.
//
//   SaylaSay "the area of a circle is pi times the radius squared"
//   SaylaSay -o hello.wav -p "hello there"
//
//   -o FILE     where to write (default: sayla.wav)
//   -p          also print the sounds it decided on
//   -r RATE     sample rate in Hz (default: 22050)
//   -v NAME     voice: "girl" (default) or "low"
//   --speed X   speaking rate, 1.0 is normal, 1.2 is faster
//   --pitch HZ  starting pitch

// Module includes
#include "tts/format_synth.h"
#include "tts/phonemes.h"
#include "tts/text_to_phonemes.h"
#include "tts/voice_profile.h"

// Core includes
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_UNITS   8192
#define MAX_SAMPLES (60 * 48000) // a minute at the highest rate offered

static const char* const PHONEME_TEXT[] = {
    "_", "|", ".", "?",
    "IY", "IH", "EH", "AE", "AA", "AO", "UH", "UW", "AH", "AX", "ER",
    "EY", "AY", "OY", "AW", "OW",
    "M", "N", "NG",
    "P", "B", "T", "D", "K", "G",
    "CH", "JH",
    "F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH",
    "L", "R", "W", "Y"
};

static void writeLittle(FILE* f, unsigned long value, int bytes)
{
    for (int i = 0; i < bytes; i++)
    {
        unsigned char byte = (unsigned char)((value >> (8 * i)) & 0xFFu);
        fwrite(&byte, 1, 1, f);
    }
}

// A 16-bit mono WAV, written a field at a time so the file is the same
// on every compiler and every endianness.
static bool writeWav(const char* path, const short* samples, int count, int sampleRate)
{
    FILE* f = fopen(path, "wb");
    if (f == NULL) return false;

    unsigned long dataBytes = (unsigned long)count * 2u;
    fwrite("RIFF", 1, 4, f);
    writeLittle(f, 36u + dataBytes, 4);
    fwrite("WAVEfmt ", 1, 8, f);
    writeLittle(f, 16, 4);                            // chunk size
    writeLittle(f, 1, 2);                             // PCM
    writeLittle(f, 1, 2);                             // mono
    writeLittle(f, (unsigned long)sampleRate, 4);
    writeLittle(f, (unsigned long)sampleRate * 2u, 4); // bytes per second
    writeLittle(f, 2, 2);                             // bytes per frame
    writeLittle(f, 16, 2);                            // bits per sample
    fwrite("data", 1, 4, f);
    writeLittle(f, dataBytes, 4);
    for (int i = 0; i < count; i++) writeLittle(f, (unsigned long)(unsigned short)samples[i], 2);

    fclose(f);
    return true;
}

static void usage(void)
{
    printf("SaylaSay -- writes Sayla's speech to a WAV file.\n\n"
           "  SaylaSay [options] \"text to say\"\n\n"
           "  -o FILE      output file (default sayla.wav)\n"
           "  -p           print the sounds chosen for the text\n"
           "  -r RATE      sample rate in Hz (default 22050)\n"
           "  -v NAME      voice: girl (default) or low\n"
           "  --speed X    speaking rate, 1.0 is normal\n"
           "  --pitch HZ   starting pitch in Hz\n");
}

int main(int argc, char** argv)
{
    const char* outPath = "sayla.wav";
    const char* text = NULL;
    int sampleRate = 22050;
    bool printSounds = false;
    VoiceProfile voice = SAYLA_VOICE_GIRL;

    for (int i = 1; i < argc; i++)
    {
        const char* arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) { usage(); return 0; }
        else if (strcmp(arg, "-p") == 0) printSounds = true;
        else if (strcmp(arg, "-o") == 0 && i + 1 < argc) outPath = argv[++i];
        else if (strcmp(arg, "-r") == 0 && i + 1 < argc) sampleRate = atoi(argv[++i]);
        else if (strcmp(arg, "-v") == 0 && i + 1 < argc)
        {
            const char* name = argv[++i];
            if (strcmp(name, "low") == 0)
            {
                VoiceProfile low = SAYLA_VOICE_LOW;
                voice = low;
            }
            else if (strcmp(name, "girl") != 0)
            {
                fprintf(stderr, "SaylaSay: unknown voice \"%s\" (girl, low)\n", name);
                return 1;
            }
        }
        else if (strcmp(arg, "--speed") == 0 && i + 1 < argc) voice.rate = (float)atof(argv[++i]);
        else if (strcmp(arg, "--pitch") == 0 && i + 1 < argc)
        {
            float start = (float)atof(argv[++i]);
            voice.f0End *= start / voice.f0Start;
            voice.f0Start = start;
        }
        else if (arg[0] == '-' && arg[1] != '\0')
        {
            fprintf(stderr, "SaylaSay: unknown option \"%s\"\n", arg);
            return 1;
        }
        else
        {
            text = arg;
        }
    }

    if (text == NULL) { usage(); return 1; }
    if (sampleRate < 8000 || sampleRate > 48000)
    {
        fprintf(stderr, "SaylaSay: sample rate must be between 8000 and 48000 Hz\n");
        return 1;
    }
    if (voice.rate < 0.5f || voice.rate > 2.0f)
    {
        fprintf(stderr, "SaylaSay: speed must be between 0.5 and 2.0\n");
        return 1;
    }

    static SpeechUnit units[MAX_UNITS];
    int unitCount = textToPhonemes(text, units, MAX_UNITS);
    if (unitCount <= 0)
    {
        fprintf(stderr, "SaylaSay: nothing to say in that text\n");
        return 1;
    }

    if (printSounds)
    {
        for (int i = 0; i < unitCount; i++)
        {
            int id = units[i].phoneme;
            const char* name = (id >= 0 && id < (int)(sizeof(PHONEME_TEXT) / sizeof(PHONEME_TEXT[0])))
                             ? PHONEME_TEXT[id] : "?";
            printf("%s%s ", name, units[i].stress == STRESS_PRIMARY ? "'" : "");
        }
        printf("\n");
    }

    short* samples = (short*)malloc(sizeof(short) * MAX_SAMPLES);
    if (samples == NULL)
    {
        fprintf(stderr, "SaylaSay: out of memory\n");
        return 1;
    }

    int rendered = synthesizeSpeechWithVoice(units, unitCount, samples, MAX_SAMPLES, sampleRate, &voice);
    if (rendered <= 0)
    {
        fprintf(stderr, "SaylaSay: the synthesizer produced nothing\n");
        free(samples);
        return 1;
    }

    bool ok = writeWav(outPath, samples, rendered, sampleRate);
    free(samples);
    if (!ok)
    {
        fprintf(stderr, "SaylaSay: could not write \"%s\"\n", outPath);
        return 1;
    }

    printf("%d sounds, %.2f seconds -> %s\n", unitCount, (double)rendered / sampleRate, outPath);
    return 0;
}
