// Module includes
#include "attention.h"

// Core includes
#include <stdlib.h>
#include <math.h>
#include <string.h>

static double* allocMatrix(int rows, int cols)
{
    return (double*)calloc((size_t)rows * (size_t)cols, sizeof(double));
}

static void allocCaches(AttentionLayer* attn, int maxSeqLen, int embedDim, int headDim)
{
    attn->maxSeqLen = maxSeqLen;
    attn->embedDim = embedDim;
    attn->headDim = headDim;
    attn->lastSeqLen = 0;

    attn->Q = allocMatrix(maxSeqLen, headDim);
    attn->K = allocMatrix(maxSeqLen, headDim);
    attn->V = allocMatrix(maxSeqLen, headDim);
    attn->alpha = allocMatrix(maxSeqLen, maxSeqLen);
    attn->out = allocMatrix(maxSeqLen, headDim);

    attn->dQ = allocMatrix(maxSeqLen, headDim);
    attn->dK = allocMatrix(maxSeqLen, headDim);
    attn->dV = allocMatrix(maxSeqLen, headDim);
    attn->dAlpha = allocMatrix(maxSeqLen, 1);
    attn->dScore = allocMatrix(maxSeqLen, 1);

    attn->gWq = attn->gWk = attn->gWv = NULL;
    attn->mWq = attn->mWk = attn->mWv = NULL;
    attn->vWq = attn->vWk = attn->vWv = NULL;
}

static void initWeights(AttentionLayer* attn, double range, Rng* rng)
{
    int n = attn->embedDim * attn->headDim;
    attn->Wq = allocMatrix(attn->embedDim, attn->headDim);
    attn->Wk = allocMatrix(attn->embedDim, attn->headDim);
    attn->Wv = allocMatrix(attn->embedDim, attn->headDim);

    for (int i = 0; i < n; i++)
    {
        attn->Wq[i] = rngRange(rng, -range, range);
        attn->Wk[i] = rngRange(rng, -range, range);
        attn->Wv[i] = rngRange(rng, -range, range);
    }
}

void initAttentionLayer(AttentionLayer* attn, int maxSeqLen, int embedDim, int headDim)
{
    allocCaches(attn, maxSeqLen, embedDim, headDim);
    initWeights(attn, 0.1, globalRng());
}

void initAttentionLayerScaled(AttentionLayer* attn, int maxSeqLen, int embedDim, int headDim, Rng* rng)
{
    allocCaches(attn, maxSeqLen, embedDim, headDim);
    initWeights(attn, sqrt(3.0 / (double)embedDim), rng);
}

// Q/K/V (or just K/V) projections for rows [from, to).
static void project(AttentionLayer* attn, const double* X, int from, int to, int withQ)
{
    int d = attn->embedDim;
    int hd = attn->headDim;

    for (int i = from; i < to; i++)
    {
        const double* x = &X[i * d];
        double* q = &attn->Q[i * hd];
        double* k = &attn->K[i * hd];
        double* v = &attn->V[i * hd];

        for (int c = 0; c < hd; c++) { k[c] = 0.0; v[c] = 0.0; if (withQ) q[c] = 0.0; }

        // Loop order (input dim outer) walks each weight row contiguously.
        for (int e = 0; e < d; e++)
        {
            double xe = x[e];
            const double* wq = &attn->Wq[e * hd];
            const double* wk = &attn->Wk[e * hd];
            const double* wv = &attn->Wv[e * hd];
            for (int c = 0; c < hd; c++)
            {
                k[c] += xe * wk[c];
                v[c] += xe * wv[c];
                if (withQ) q[c] += xe * wq[c];
            }
        }
    }
}

// Attention row i: softmax over scores with positions 0..i, and out[i].
static void attendRow(AttentionLayer* attn, int i)
{
    int hd = attn->headDim;
    int T = attn->maxSeqLen;
    double scale = 1.0 / sqrt((double)hd);
    double* row = &attn->alpha[i * T];
    const double* q = &attn->Q[i * hd];

    double maxScore = -1.0e300;
    for (int j = 0; j <= i; j++)
    {
        const double* k = &attn->K[j * hd];
        double s = 0.0;
        for (int c = 0; c < hd; c++) s += q[c] * k[c];
        s *= scale;
        row[j] = s;
        if (s > maxScore) maxScore = s;
    }

    double sumExp = 0.0;
    for (int j = 0; j <= i; j++)
    {
        row[j] = exp(row[j] - maxScore);
        sumExp += row[j];
    }
    for (int j = 0; j <= i; j++) row[j] /= sumExp;

    double* o = &attn->out[i * hd];
    for (int c = 0; c < hd; c++) o[c] = 0.0;
    for (int j = 0; j <= i; j++)
    {
        double a = row[j];
        const double* v = &attn->V[j * hd];
        for (int c = 0; c < hd; c++) o[c] += a * v[c];
    }
}

double* attentionForward(AttentionLayer* attn, const double* X, int seqLen)
{
    if (seqLen > attn->maxSeqLen) seqLen = attn->maxSeqLen;
    attn->lastSeqLen = seqLen;

    project(attn, X, 0, seqLen, 1);
    for (int i = 0; i < seqLen; i++)
        attendRow(attn, i);

    return attn->out;
}

const double* attentionForwardRow(AttentionLayer* attn, const double* X, int row)
{
    if (row < 0) row = 0;
    if (row >= attn->maxSeqLen) row = attn->maxSeqLen - 1;
    attn->lastSeqLen = row + 1;

    project(attn, X, row, row + 1, 1);
    attendRow(attn, row);

    return &attn->out[row * attn->headDim];
}

void attentionBackward(AttentionLayer* attn, const double* X, const double* dOut, int seqLen, double* dX)
{
    int d = attn->embedDim;
    int hd = attn->headDim;
    int T = attn->maxSeqLen;
    double scale = 1.0 / sqrt((double)hd);

    double* dQ = attn->dQ;
    double* dK = attn->dK;
    double* dV = attn->dV;
    double* dAlpha = attn->dAlpha;
    double* dScore = attn->dScore;

    memset(dK, 0, sizeof(double) * (size_t)seqLen * (size_t)hd);
    memset(dV, 0, sizeof(double) * (size_t)seqLen * (size_t)hd);

    // Pass 1: for each query position i, backprop through the softmax and
    // the out[i] = alpha[i] . V weighted sum, producing dQ[i] directly and
    // accumulating into dK/dV (since K[j]/V[j] affect every i >= j).
    for (int i = 0; i < seqLen; i++)
    {
        const double* dOutRow = &dOut[i * hd];
        const double* alphaRow = &attn->alpha[i * T];

        for (int j = 0; j <= i; j++)
        {
            const double* v = &attn->V[j * hd];
            double dot = 0.0;
            for (int c = 0; c < hd; c++) dot += dOutRow[c] * v[c];
            dAlpha[j] = dot;
        }

        double weightedSum = 0.0;
        for (int j = 0; j <= i; j++)
            weightedSum += alphaRow[j] * dAlpha[j];

        for (int j = 0; j <= i; j++)
            dScore[j] = alphaRow[j] * (dAlpha[j] - weightedSum) * scale;

        double* dq = &dQ[i * hd];
        const double* q = &attn->Q[i * hd];
        for (int c = 0; c < hd; c++) dq[c] = 0.0;

        for (int j = 0; j <= i; j++)
        {
            const double* k = &attn->K[j * hd];
            double* dk = &dK[j * hd];
            double* dv = &dV[j * hd];
            double ds = dScore[j];
            double a = alphaRow[j];
            for (int c = 0; c < hd; c++)
            {
                dq[c] += ds * k[c];
                dk[c] += ds * q[c];
                dv[c] += a * dOutRow[c];
            }
        }
    }

    // Pass 2: weight gradients (X^T dQ / dK / dV) and dX, from the
    // current, not-yet-updated weights.
    for (int i = 0; i < seqLen; i++)
    {
        const double* x = &X[i * d];
        const double* dq = &dQ[i * hd];
        const double* dk = &dK[i * hd];
        const double* dv = &dV[i * hd];
        double* dx = &dX[i * d];

        for (int e = 0; e < d; e++)
        {
            double xe = x[e];
            double* gq = &attn->gWq[e * hd];
            double* gk = &attn->gWk[e * hd];
            double* gv = &attn->gWv[e * hd];
            const double* wq = &attn->Wq[e * hd];
            const double* wk = &attn->Wk[e * hd];
            const double* wv = &attn->Wv[e * hd];

            double sum = 0.0;
            for (int c = 0; c < hd; c++)
            {
                gq[c] += xe * dq[c];
                gk[c] += xe * dk[c];
                gv[c] += xe * dv[c];
                sum += dq[c] * wq[c] + dk[c] * wk[c] + dv[c] * wv[c];
            }
            dx[e] = sum;
        }
    }
}

bool allocAttentionTrainingState(AttentionLayer* attn)
{
    if (attn->gWq != NULL) return true;

    int r = attn->embedDim, c = attn->headDim;
    attn->gWq = allocMatrix(r, c); attn->gWk = allocMatrix(r, c); attn->gWv = allocMatrix(r, c);
    attn->mWq = allocMatrix(r, c); attn->mWk = allocMatrix(r, c); attn->mWv = allocMatrix(r, c);
    attn->vWq = allocMatrix(r, c); attn->vWk = allocMatrix(r, c); attn->vWv = allocMatrix(r, c);

    if (!attn->gWq || !attn->gWk || !attn->gWv || !attn->mWq || !attn->mWk ||
        !attn->mWv || !attn->vWq || !attn->vWk || !attn->vWv)
    {
        freeAttentionTrainingState(attn);
        return false;
    }
    return true;
}

void freeAttentionTrainingState(AttentionLayer* attn)
{
    free(attn->gWq); free(attn->gWk); free(attn->gWv);
    free(attn->mWq); free(attn->mWk); free(attn->mWv);
    free(attn->vWq); free(attn->vWk); free(attn->vWv);
    attn->gWq = attn->gWk = attn->gWv = NULL;
    attn->mWq = attn->mWk = attn->mWv = NULL;
    attn->vWq = attn->vWk = attn->vWv = NULL;
}

double attentionGradSquaredNorm(const AttentionLayer* attn)
{
    int n = attn->embedDim * attn->headDim;
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += attn->gWq[i] * attn->gWq[i] + attn->gWk[i] * attn->gWk[i] + attn->gWv[i] * attn->gWv[i];
    return sum;
}

void applyAttentionGradients(AttentionLayer* attn, const AdamState* adam)
{
    int n = attn->embedDim * attn->headDim;
    adamUpdate(adam, attn->Wq, attn->gWq, attn->mWq, attn->vWq, n);
    adamUpdate(adam, attn->Wk, attn->gWk, attn->mWk, attn->vWk, n);
    adamUpdate(adam, attn->Wv, attn->gWv, attn->mWv, attn->vWv, n);
}

bool copyAttentionLayer(AttentionLayer* dst, const AttentionLayer* src)
{
    allocCaches(dst, src->maxSeqLen, src->embedDim, src->headDim);
    size_t n = sizeof(double) * (size_t)src->embedDim * (size_t)src->headDim;
    dst->Wq = (double*)malloc(n);
    dst->Wk = (double*)malloc(n);
    dst->Wv = (double*)malloc(n);
    if (!dst->Wq || !dst->Wk || !dst->Wv || !dst->Q || !dst->alpha || !dst->dQ) return false;

    memcpy(dst->Wq, src->Wq, n);
    memcpy(dst->Wk, src->Wk, n);
    memcpy(dst->Wv, src->Wv, n);
    return true;
}

void freeAttentionLayer(AttentionLayer* attn)
{
    freeAttentionTrainingState(attn);
    free(attn->Wq); free(attn->Wk); free(attn->Wv);
    free(attn->Q); free(attn->K); free(attn->V);
    free(attn->alpha); free(attn->out);
    free(attn->dQ); free(attn->dK); free(attn->dV);
    free(attn->dAlpha); free(attn->dScore);
    memset(attn, 0, sizeof(*attn));
}
