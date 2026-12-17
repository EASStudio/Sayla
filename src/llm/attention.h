#pragma once

// Module includes
#include "optimizer.h"
#include "rng.h"

// Core includes
#include <stdbool.h>

// Single-head causal self-attention over a sequence of embeddings.
//
// Forward: given X (seqLen x embedDim), projects to Q/K/V (seqLen x headDim),
// computes causal-masked softmax(QK^T / sqrt(headDim)) as attention weights,
// and returns out = alpha * V (seqLen x headDim). "Causal" means position i
// only attends to positions 0..i -- it can't see future tokens, same
// constraint a real language model needs at generation time.
//
// Backward: standard backprop through softmax attention. It accumulates
// gradients for Wq/Wk/Wv (applied later with Adam) and writes dX, the
// gradient w.r.t. the input embeddings, so the caller can chain it into
// the embedding tables.

typedef struct
{
    int maxSeqLen;
    int embedDim;   // input embedding dimension (d_model)
    int headDim;    // Q/K/V projection dimension (d_k)

    double* Wq;     // embedDim x headDim
    double* Wk;     // embedDim x headDim
    double* Wv;     // embedDim x headDim

    // Forward-pass caches, sized for maxSeqLen and overwritten each call.
    // Kept around because backward() needs them.
    double* Q;      // maxSeqLen x headDim
    double* K;      // maxSeqLen x headDim
    double* V;      // maxSeqLen x headDim
    double* alpha;  // maxSeqLen x maxSeqLen, row i valid for columns 0..i
    double* out;    // maxSeqLen x headDim -- this layer's output

    int lastSeqLen; // sequence length used in the most recent forward() call

    // Backward scratch (allocated with the caches).
    double* dQ;
    double* dK;
    double* dV;
    double* dAlpha;
    double* dScore;

    // Training state (NULL until allocAttentionTrainingState()).
    double* gWq, *gWk, *gWv;
    double* mWq, *mWk, *mWv;
    double* vWq, *vWk, *vWv;
} AttentionLayer;

// Weights uniform in +-0.1 (the original initialization).
void initAttentionLayer(AttentionLayer* attn, int maxSeqLen, int embedDim, int headDim);
// Weights uniform in +-sqrt(3 / embedDim), so projections keep roughly the
// scale of their input regardless of the embedding size.
void initAttentionLayerScaled(AttentionLayer* attn, int maxSeqLen, int embedDim, int headDim, Rng* rng);

double* attentionForward(AttentionLayer* attn, const double* X, int seqLen);
// Incremental generation: computes Q/K/V for row `row` only and attends it
// over rows 0..row, reusing K/V cached for earlier rows by a previous
// attentionForward()/attentionForwardRow() on the same sequence. Returns a
// pointer to that row's output (headDim values).
const double* attentionForwardRow(AttentionLayer* attn, const double* X, int row);

// Uses the caches from the most recent attentionForward() on the same X.
// Accumulates weight gradients (requires training state) and writes dX.
void attentionBackward(AttentionLayer* attn, const double* X, const double* dOut, int seqLen, double* dX);

bool allocAttentionTrainingState(AttentionLayer* attn);
void freeAttentionTrainingState(AttentionLayer* attn);
double attentionGradSquaredNorm(const AttentionLayer* attn);
void applyAttentionGradients(AttentionLayer* attn, const AdamState* adam);

// Deep copy of weights and shape, with fresh caches. dst must be empty.
bool copyAttentionLayer(AttentionLayer* dst, const AttentionLayer* src);

void freeAttentionLayer(AttentionLayer* attn);
