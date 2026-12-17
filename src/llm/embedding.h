#pragma once

// Module includes
#include "optimizer.h"
#include "rng.h"

// Core includes
#include <stdbool.h>

typedef struct
{
    int vocabSize;
    int embeddingDim;
    double** vectors; // vectors[tokenId] is a length-embeddingDim vector

    // Training state (NULL until allocEmbeddingTrainingState()). Stored as
    // flat vocabSize x embeddingDim arrays.
    double* grads;
    double* m;
    double* v;
    unsigned char* touched; // rows that received a gradient since the last update
} EmbeddingTable;

void initEmbeddingTable(EmbeddingTable* e, int vocabSize, int embeddingDim);
void initEmbeddingTableWithRng(EmbeddingTable* e, int vocabSize, int embeddingDim, double initRange, Rng* rng);
const double* getEmbedding(EmbeddingTable* e, int tokenId);

// Legacy SGD update (adds lr * gradient).
void updateEmbedding(EmbeddingTable* e, int tokenId, const double* gradient, double lr);

bool allocEmbeddingTrainingState(EmbeddingTable* e);
void freeEmbeddingTrainingState(EmbeddingTable* e);
void accumulateEmbeddingGradient(EmbeddingTable* e, int tokenId, const double* gradient); // gradient of the loss
double embeddingGradSquaredNorm(const EmbeddingTable* e);
// Adam step for rows that received gradients this step ("lazy" Adam: rows
// that weren't used keep their moments frozen instead of decaying).
void applyEmbeddingGradients(EmbeddingTable* e, const AdamState* adam);

bool copyEmbeddingTable(EmbeddingTable* dst, const EmbeddingTable* src);
void freeEmbeddingTable(EmbeddingTable* e);
