// Module includes
#include "cache.h"

// Core includes
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

// Every int and double value in the cache file goes through
// writePortableInt32/writePortableDouble (and their read counterparts)
// below rather than a raw fwrite of the in-memory value. A raw fwrite
// writes whatever byte order and bit layout the host CPU happens to use
// internally -- on every mainstream platform this project targets
// (Windows, macOS Intel/Apple Silicon, Linux x86/ARM) that happens to
// be little-endian IEEE-754, so it worked, but only by coincidence: the
// file format itself didn't actually define a byte order, it just
// inherited whatever the machine that wrote it used. These helpers make
// the on-disk format explicitly little-endian by construction --
// assembling/disassembling each value byte-by-byte via shifts and masks
// rather than trusting the compiler's in-memory representation -- so a
// cache file is byte-for-byte reproducible and loads correctly
// regardless of which platform wrote or reads it.
//
// Raw byte buffers (corpus text, vocabulary strings) do NOT go through
// these -- a sequence of bytes has no endianness to begin with, only
// multi-byte numeric values do.

static bool writeAll(FILE* f, const void* data, size_t size)
{
    return fwrite(data, 1, size, f) == size;
}

static bool readAll(FILE* f, void* data, size_t size)
{
    return fread(data, 1, size, f) == size;
}

static bool writePortableInt32(FILE* f, int32_t value)
{
    uint32_t u = (uint32_t)value;
    uint8_t bytes[4] = {
        (uint8_t)(u & 0xFF),
        (uint8_t)((u >> 8) & 0xFF),
        (uint8_t)((u >> 16) & 0xFF),
        (uint8_t)((u >> 24) & 0xFF)
    };
    return writeAll(f, bytes, 4);
}

static bool readPortableInt32(FILE* f, int32_t* value)
{
    uint8_t bytes[4];
    if (!readAll(f, bytes, 4)) return false;
    uint32_t u = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
                 ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    *value = (int32_t)u;
    return true;
}

static bool writePortableDouble(FILE* f, double value)
{
    // memcpy, not a direct cast/reinterpret -- this reads the double's
    // raw IEEE-754 bit pattern into a same-sized integer without
    // violating C's strict aliasing rules (which a `*(uint64_t*)&value`
    // punning cast technically would).
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));

    uint8_t bytes[8];
    for (int i = 0; i < 8; i++)
        bytes[i] = (uint8_t)((bits >> (8 * i)) & 0xFF);

    return writeAll(f, bytes, 8);
}

static bool readPortableDouble(FILE* f, double* value)
{
    uint8_t bytes[8];
    if (!readAll(f, bytes, 8)) return false;

    uint64_t bits = 0;
    for (int i = 0; i < 8; i++)
        bits |= ((uint64_t)bytes[i]) << (8 * i);

    memcpy(value, &bits, sizeof(bits));
    return true;
}

// Writes n consecutive doubles from arr, each through writePortableDouble.
static bool writePortableDoubleArray(FILE* f, const double* arr, size_t n)
{
    bool ok = true;
    for (size_t i = 0; i < n && ok; i++)
        ok = ok && writePortableDouble(f, arr[i]);
    return ok;
}

static bool readPortableDoubleArray(FILE* f, double* arr, size_t n)
{
    bool ok = true;
    for (size_t i = 0; i < n && ok; i++)
        ok = ok && readPortableDouble(f, &arr[i]);
    return ok;
}

static bool writeUInt32(FILE* f, uint32_t value)
{
    return writePortableInt32(f, (int32_t)value);
}

static bool readUInt32(FILE* f, uint32_t* value)
{
    int32_t raw = 0;
    if (!readPortableInt32(f, &raw)) return false;
    *value = (uint32_t)raw;
    return true;
}

// Shared by both the token embedding table and the positional embedding
// table -- structurally identical, so one pair of helpers covers both.
static bool writeEmbeddingTable(FILE* f, EmbeddingTable* e)
{
    bool ok = true;
    ok = ok && writePortableInt32(f, e->vocabSize);
    ok = ok && writePortableInt32(f, e->embeddingDim);

    for (int i = 0; i < e->vocabSize && ok; i++)
        ok = ok && writePortableDoubleArray(f, e->vectors[i], (size_t)e->embeddingDim);

    return ok;
}

// Allocates e->vectors itself (and each row). Validates the size against
// expectedRows/expectedDim (pass -1 to accept any row count) before
// allocating anything. On failure, frees whatever it allocated.
static bool readEmbeddingTable(FILE* f, EmbeddingTable* e, int expectedRows, int expectedDim)
{
    int32_t rows = 0, dim = 0;
    memset(e, 0, sizeof(*e));

    if (!readPortableInt32(f, &rows) || !readPortableInt32(f, &dim)) return false;
    if (rows <= 0 || rows > MAX_VOCAB_SIZE || dim != expectedDim) return false;
    if (expectedRows >= 0 && rows != expectedRows) return false;

    e->vocabSize = rows;
    e->embeddingDim = dim;
    e->vectors = (double**)calloc((size_t)rows, sizeof(double*));
    if (!e->vectors) return false;

    bool ok = true;
    for (int i = 0; i < rows && ok; i++)
    {
        e->vectors[i] = (double*)malloc(sizeof(double) * (size_t)dim);
        ok = e->vectors[i] != NULL && readPortableDoubleArray(f, e->vectors[i], (size_t)dim);
    }

    if (!ok) freeEmbeddingTable(e);
    return ok;
}

// Only Wq/Wk/Wv are trained weights worth persisting -- Q/K/V/alpha/out
// are per-call scratch space, recomputed fresh on every forward() call.
static bool writeAttentionLayer(FILE* f, AttentionLayer* attn)
{
    bool ok = true;
    ok = ok && writePortableInt32(f, attn->embedDim);
    ok = ok && writePortableInt32(f, attn->headDim);

    size_t n = (size_t)attn->embedDim * (size_t)attn->headDim;
    ok = ok && writePortableDoubleArray(f, attn->Wq, n);
    ok = ok && writePortableDoubleArray(f, attn->Wk, n);
    ok = ok && writePortableDoubleArray(f, attn->Wv, n);

    return ok;
}

// attn must already be initialized so Wq/Wk/Wv are allocated at the right
// size -- this overwrites their contents in place, and validates the
// stored dimensions match rather than trusting them blindly.
static bool readAttentionLayer(FILE* f, AttentionLayer* attn)
{
    int32_t embedDim = 0, headDim = 0;
    bool ok = true;
    ok = ok && readPortableInt32(f, &embedDim);
    ok = ok && readPortableInt32(f, &headDim);
    if (!ok || embedDim != attn->embedDim || headDim != attn->headDim) return false;

    size_t n = (size_t)attn->embedDim * (size_t)attn->headDim;
    ok = ok && readPortableDoubleArray(f, attn->Wq, n);
    ok = ok && readPortableDoubleArray(f, attn->Wk, n);
    ok = ok && readPortableDoubleArray(f, attn->Wv, n);

    return ok;
}

static bool writeNetwork(FILE* f, Network* net)
{
    bool ok = writePortableInt32(f, net->numLayers);

    for (int l = 0; l < net->numLayers && ok; l++)
    {
        Layer* layer = &net->layers[l];
        ok = ok && writePortableInt32(f, layer->numNeurons);
        ok = ok && writePortableInt32(f, layer->numInputs);
        ok = ok && writePortableInt32(f, (int32_t)layer->activation);

        for (int n = 0; n < layer->numNeurons && ok; n++)
        {
            Neuron* neuron = &layer->neurons[n];
            ok = ok && writePortableDouble(f, neuron->bias);
            ok = ok && writePortableDoubleArray(f, neuron->weights, (size_t)layer->numInputs);
        }
    }
    return ok;
}

// Expected layer sizes: headDim -> hiddenSize -> vocabSize.
static bool readNetwork(FILE* f, Network* net, int expectedInputs, int expectedHidden, int expectedVocab)
{
    int32_t numLayers = 0;
    memset(net, 0, sizeof(*net));
    if (!readPortableInt32(f, &numLayers) || numLayers != 2) return false;

    net->numLayers = numLayers;
    net->layers = (Layer*)calloc((size_t)numLayers, sizeof(Layer));
    if (!net->layers) return false;

    int expectedSizes[3] = { expectedInputs, expectedHidden, expectedVocab };
    bool ok = true;

    for (int l = 0; l < numLayers && ok; l++)
    {
        Layer* layer = &net->layers[l];
        int32_t numNeurons = 0, numInputs = 0, activation = 0;
        ok = readPortableInt32(f, &numNeurons) && readPortableInt32(f, &numInputs) && readPortableInt32(f, &activation);
        if (!ok) break;

        if (numInputs != expectedSizes[l] || numNeurons != expectedSizes[l + 1] ||
            activation < ACTIVATION_SIGMOID || activation > ACTIVATION_SOFTMAX)
        {
            ok = false;
            break;
        }

        layer->numNeurons = numNeurons;
        layer->numInputs = numInputs;
        layer->activation = (Activation)activation;
        layer->neurons = (Neuron*)calloc((size_t)numNeurons, sizeof(Neuron));
        layer->outputs = (double*)calloc((size_t)numNeurons, sizeof(double));
        layer->deltas = (double*)calloc((size_t)numNeurons, sizeof(double));
        ok = layer->neurons && layer->outputs && layer->deltas;

        for (int n = 0; n < numNeurons && ok; n++)
        {
            Neuron* neuron = &layer->neurons[n];
            neuron->numInputs = numInputs;
            neuron->learningRate = 0.0;
            neuron->weights = (double*)malloc(sizeof(double) * (size_t)numInputs);
            ok = neuron->weights != NULL &&
                 readPortableDouble(f, &neuron->bias) &&
                 readPortableDoubleArray(f, neuron->weights, (size_t)numInputs);
        }
    }

    if (!ok) freeNetwork(net);
    return ok;
}

static bool writeTokenizer(FILE* f, Tokenizer* t)
{
    bool ok = true;
    ok = ok && writePortableInt32(f, t->vocabSize);
    ok = ok && writePortableInt32(f, t->numMerges);

    for (int i = 0; i < t->numMerges && ok; i++)
    {
        ok = ok && writePortableInt32(f, t->merges[i].tokenA);
        ok = ok && writePortableInt32(f, t->merges[i].tokenB);
    }

    for (int i = 0; i < t->vocabSize && ok; i++)
    {
        int len = (int)strlen(t->vocabTable[i]);
        ok = ok && writePortableInt32(f, len);
        ok = ok && writeAll(f, t->vocabTable[i], (size_t)len); // raw text bytes
    }
    return ok;
}

static bool readTokenizer(FILE* f, Tokenizer* t)
{
    int32_t vocabSize = 0, numMerges = 0;
    t->vocabSize = 0;
    t->numMerges = 0;
    t->rankTable = NULL;

    if (!readPortableInt32(f, &vocabSize) || !readPortableInt32(f, &numMerges)) return false;
    if (vocabSize < 256 || vocabSize > MAX_VOCAB_SIZE || numMerges < 0 || numMerges != vocabSize - 256) return false;

    bool ok = true;
    for (int i = 0; i < numMerges && ok; i++)
    {
        ok = readPortableInt32(f, &t->merges[i].tokenA) && readPortableInt32(f, &t->merges[i].tokenB);
        if (ok && (t->merges[i].tokenA < 0 || t->merges[i].tokenA >= 256 + i ||
                   t->merges[i].tokenB < 0 || t->merges[i].tokenB >= 256 + i))
            ok = false;
    }
    if (!ok) return false;

    t->numMerges = numMerges;
    for (int i = 0; i < vocabSize && ok; i++)
    {
        int32_t len = 0;
        ok = readPortableInt32(f, &len) && len >= 0 && len < (1 << 20);
        if (!ok) break;

        t->vocabTable[i] = (char*)malloc((size_t)len + 1);
        if (!t->vocabTable[i]) { ok = false; break; }
        t->vocabSize = i + 1; // so freeTokenizer() frees exactly what was allocated
        ok = readAll(f, t->vocabTable[i], (size_t)len);
        t->vocabTable[i][ok ? len : 0] = '\0';
    }

    if (!ok) { freeTokenizer(t); return false; }

    finalizeTokenizer(t);
    return true;
}

bool saveModelCache(const char* path, const char* corpus, const CacheShape* shape, const CacheTrainingInfo* info,
                    Tokenizer* t, EmbeddingTable* e, EmbeddingTable* posEmbeddings, AttentionLayer* attn, Network* net)
{
    char tmpPath[512];
    snprintf(tmpPath, sizeof(tmpPath), "%s.tmp", path);

    FILE* f = fopen(tmpPath, "wb");
    if (!f) return false;

    int corpusLen = (int)strlen(corpus);

    bool ok = true;
    ok = ok && writePortableInt32(f, CACHE_MAGIC);
    ok = ok && writePortableInt32(f, CACHE_FORMAT_VERSION);
    ok = ok && writePortableInt32(f, shape->archVersion);
    ok = ok && writePortableInt32(f, shape->contextLen);
    ok = ok && writePortableInt32(f, shape->embeddingDim);
    ok = ok && writePortableInt32(f, shape->headDim);
    ok = ok && writePortableInt32(f, shape->hiddenSize);

    ok = ok && writePortableInt32(f, info->epochsCompleted);
    ok = ok && writePortableDouble(f, info->trainLoss);
    ok = ok && writePortableDouble(f, info->heldOutLoss);
    ok = ok && writePortableInt32(f, info->learnedFolded);
    ok = ok && writeUInt32(f, info->learnedHash);
    ok = ok && writePortableDouble(f, (double)info->totalSteps);

    ok = ok && writePortableInt32(f, corpusLen);
    ok = ok && writeAll(f, corpus, (size_t)corpusLen); // raw text bytes, no endianness concern

    ok = ok && writeTokenizer(f, t);
    ok = ok && writeEmbeddingTable(f, e);
    ok = ok && writeEmbeddingTable(f, posEmbeddings);
    ok = ok && writeAttentionLayer(f, attn);
    ok = ok && writeNetwork(f, net);

    if (fclose(f) != 0) ok = false;

    if (!ok)
    {
        remove(tmpPath); // don't leave a half-written cache file behind
        return false;
    }

    // rename() won't replace an existing file on Windows, so remove first.
    remove(path);
    if (rename(tmpPath, path) != 0)
    {
        remove(tmpPath);
        return false;
    }
    return true;
}

bool loadModelCache(const char* path, const char* corpus, const CacheShape* expected, CacheTrainingInfo* outInfo,
                    Tokenizer* t, EmbeddingTable* e, EmbeddingTable* posEmbeddings, AttentionLayer* attn, Network* net)
{
    FILE* f = fopen(path, "rb");
    if (!f) return false;

    int32_t header[7] = { 0 };
    bool ok = true;
    for (int i = 0; i < 7 && ok; i++)
        ok = readPortableInt32(f, &header[i]);

    if (!ok || header[0] != CACHE_MAGIC || header[1] != CACHE_FORMAT_VERSION ||
        header[2] != expected->archVersion || header[3] != expected->contextLen ||
        header[4] != expected->embeddingDim || header[5] != expected->headDim ||
        header[6] != expected->hiddenSize)
    {
        fclose(f);
        return false;
    }

    CacheTrainingInfo info;
    int32_t epochs = 0, folded = 0;
    double steps = 0.0;
    ok = readPortableInt32(f, &epochs) &&
         readPortableDouble(f, &info.trainLoss) &&
         readPortableDouble(f, &info.heldOutLoss) &&
         readPortableInt32(f, &folded) &&
         readUInt32(f, &info.learnedHash) &&
         readPortableDouble(f, &steps);
    info.epochsCompleted = epochs;
    info.learnedFolded = folded;
    info.totalSteps = (long)steps;

    int32_t corpusLen = 0;
    ok = ok && readPortableInt32(f, &corpusLen);
    if (!ok || corpusLen != (int32_t)strlen(corpus)) { fclose(f); return false; }

    char* storedCorpus = (char*)malloc((size_t)corpusLen + 1);
    ok = storedCorpus != NULL && readAll(f, storedCorpus, (size_t)corpusLen);
    bool corpusMatches = ok && (memcmp(storedCorpus, corpus, (size_t)corpusLen) == 0);
    free(storedCorpus);
    if (!corpusMatches) { fclose(f); return false; }

    if (!readTokenizer(f, t)) { fclose(f); return false; }

    if (!readEmbeddingTable(f, e, t->vocabSize, expected->embeddingDim))
    {
        freeTokenizer(t);
        fclose(f);
        return false;
    }

    // The positional table's row count is the context length in disguise,
    // so it's checked explicitly rather than trusted.
    if (!readEmbeddingTable(f, posEmbeddings, expected->contextLen, expected->embeddingDim))
    {
        freeEmbeddingTable(e);
        freeTokenizer(t);
        fclose(f);
        return false;
    }

    if (!readAttentionLayer(f, attn) ||
        !readNetwork(f, net, expected->headDim, expected->hiddenSize, t->vocabSize))
    {
        freeEmbeddingTable(posEmbeddings);
        freeEmbeddingTable(e);
        freeTokenizer(t);
        fclose(f);
        return false;
    }

    fclose(f);
    if (outInfo) *outInfo = info;
    return true;
}
