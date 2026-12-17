#pragma once

// Module includes
#include "BPE.h"
#include "embedding.h"
#include "attention.h"
#include "network.h"

// Core includes
#include <stdbool.h>
#include <stdint.h>

// Format 3 ("SAY3"): adds the model's architecture and shape up front (so a
// mismatched file is rejected before anything big is read), per-layer
// activations, and a training record: how well the model trained and which
// taught (learned) examples have already been folded into its weights.
// Caches written by earlier versions have a different magic number and are
// simply retrained.
#define CACHE_MAGIC 0x53415933
#define CACHE_FORMAT_VERSION 3

typedef struct
{
    int archVersion;   // bump MODEL_ARCH_VERSION in engine.h when the math of the model changes
    int contextLen;
    int embeddingDim;
    int headDim;
    int hiddenSize;
} CacheShape;

typedef struct
{
    int epochsCompleted;
    double trainLoss;      // average loss over the last training epoch
    double heldOutLoss;    // reserved for a held-out loss; engine.c writes -1 (not measured)
    int learnedFolded;     // number of learned examples already trained into the weights
    uint32_t learnedHash;  // hash of those examples' text, to detect edits to learned.txt
    long totalSteps;       // optimizer steps taken across all training runs
} CacheTrainingInfo;

// `corpus` is the base training text the model was trained on (not
// including learned examples); a cache only loads when it matches exactly.
// On success the tokenizer, embeddings and network are allocated by the
// loader; `attn` must already be initialized with the expected shape (its
// weights are overwritten in place). On failure nothing is left allocated
// except `attn`, which stays as the caller initialized it.
bool loadModelCache(const char* path, const char* corpus, const CacheShape* expected, CacheTrainingInfo* outInfo, Tokenizer* t, EmbeddingTable* e, EmbeddingTable* posEmbeddings, AttentionLayer* attn, Network* net);

// Writes to a temporary file first and then replaces `path`, so a crash or
// a save running during shutdown never leaves a half-written cache behind.
bool saveModelCache(const char* path, const char* corpus, const CacheShape* shape, const CacheTrainingInfo* info, Tokenizer* t, EmbeddingTable* e, EmbeddingTable* posEmbeddings, AttentionLayer* attn, Network* net);
