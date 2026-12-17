// Module includes
#include "embedding.h"

// Core includes
#include <stdlib.h>
#include <string.h>

void initEmbeddingTableWithRng(EmbeddingTable* e, int vocabSize, int embeddingDim, double initRange, Rng* rng)
{
    e->vocabSize = vocabSize;
    e->embeddingDim = embeddingDim;
    e->vectors = (double**)malloc(sizeof(double*) * (size_t)vocabSize);
    e->grads = NULL;
    e->m = NULL;
    e->v = NULL;
    e->touched = NULL;

    for (int i = 0; i < vocabSize; i++)
    {
        e->vectors[i] = (double*)malloc(sizeof(double) * (size_t)embeddingDim);
        for (int d = 0; d < embeddingDim; d++)
            e->vectors[i][d] = rngRange(rng, -initRange, initRange);
    }
}

// Small values in [-0.1, 0.1] -- embeddings start close to zero.
void initEmbeddingTable(EmbeddingTable* e, int vocabSize, int embeddingDim)
{
    initEmbeddingTableWithRng(e, vocabSize, embeddingDim, 0.1, globalRng());
}

const double* getEmbedding(EmbeddingTable* e, int tokenId)
{
    if (tokenId < 0 || tokenId >= e->vocabSize) tokenId = 0;
    return e->vectors[tokenId];
}

void updateEmbedding(EmbeddingTable* e, int tokenId, const double* gradient, double lr)
{
    if (tokenId < 0 || tokenId >= e->vocabSize) return;

    for (int d = 0; d < e->embeddingDim; d++)
        e->vectors[tokenId][d] += lr * gradient[d];
}

bool allocEmbeddingTrainingState(EmbeddingTable* e)
{
    if (e->grads != NULL) return true;

    size_t n = (size_t)e->vocabSize * (size_t)e->embeddingDim;
    e->grads = (double*)calloc(n, sizeof(double));
    e->m = (double*)calloc(n, sizeof(double));
    e->v = (double*)calloc(n, sizeof(double));
    e->touched = (unsigned char*)calloc((size_t)e->vocabSize, 1);

    if (!e->grads || !e->m || !e->v || !e->touched)
    {
        freeEmbeddingTrainingState(e);
        return false;
    }
    return true;
}

void freeEmbeddingTrainingState(EmbeddingTable* e)
{
    free(e->grads);
    free(e->m);
    free(e->v);
    free(e->touched);
    e->grads = NULL;
    e->m = NULL;
    e->v = NULL;
    e->touched = NULL;
}

void accumulateEmbeddingGradient(EmbeddingTable* e, int tokenId, const double* gradient)
{
    if (tokenId < 0 || tokenId >= e->vocabSize) return;

    double* g = &e->grads[(size_t)tokenId * (size_t)e->embeddingDim];
    for (int d = 0; d < e->embeddingDim; d++)
        g[d] += gradient[d];
    e->touched[tokenId] = 1;
}

double embeddingGradSquaredNorm(const EmbeddingTable* e)
{
    double sum = 0.0;
    int dim = e->embeddingDim;
    for (int i = 0; i < e->vocabSize; i++)
    {
        if (!e->touched[i]) continue;
        const double* g = &e->grads[(size_t)i * (size_t)dim];
        for (int d = 0; d < dim; d++) sum += g[d] * g[d];
    }
    return sum;
}

void applyEmbeddingGradients(EmbeddingTable* e, const AdamState* adam)
{
    int dim = e->embeddingDim;
    for (int i = 0; i < e->vocabSize; i++)
    {
        if (!e->touched[i]) continue;
        size_t off = (size_t)i * (size_t)dim;
        adamUpdate(adam, e->vectors[i], &e->grads[off], &e->m[off], &e->v[off], dim);
        e->touched[i] = 0;
    }
}

bool copyEmbeddingTable(EmbeddingTable* dst, const EmbeddingTable* src)
{
    dst->vocabSize = src->vocabSize;
    dst->embeddingDim = src->embeddingDim;
    dst->grads = NULL;
    dst->m = NULL;
    dst->v = NULL;
    dst->touched = NULL;
    dst->vectors = (double**)calloc((size_t)src->vocabSize, sizeof(double*));
    if (!dst->vectors) return false;

    for (int i = 0; i < src->vocabSize; i++)
    {
        dst->vectors[i] = (double*)malloc(sizeof(double) * (size_t)src->embeddingDim);
        if (!dst->vectors[i]) return false;
        memcpy(dst->vectors[i], src->vectors[i], sizeof(double) * (size_t)src->embeddingDim);
    }
    return true;
}

void freeEmbeddingTable(EmbeddingTable* e)
{
    freeEmbeddingTrainingState(e);

    if (e->vectors != NULL)
    {
        for (int i = 0; i < e->vocabSize; i++)
            free(e->vectors[i]);
    }

    free(e->vectors);
    e->vectors = NULL;
    e->vocabSize = 0;
}
