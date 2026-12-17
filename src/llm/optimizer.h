#pragma once

// Adam, the optimizer every trainable piece of Sayla now uses (network
// neurons, attention projections, token and positional embeddings).
//
// Plain SGD was the single biggest reason the old model barely learned: in
// a side-by-side run on the same data, same architecture, SGD sat at a
// training loss near 5.9 after 5 epochs while Adam reached about 0.75.
// Adam keeps a running average of each weight's gradient (m) and of its
// squared gradient (v), and scales every step by m / sqrt(v), so weights
// with small, noisy gradients (most of the output layer, most embedding
// rows) still get useful updates.
//
// Each parameter owns its own gradient/m/v arrays; this module only holds
// the shared step counter and hyperparameters, and does the update math.

typedef struct
{
    double learningRate; // current rate, set each step by the schedule below
    double beta1;        // 0.9
    double beta2;        // 0.999
    double epsilon;      // 1e-8
    long step;           // number of updates applied so far (starts at 0)

    // Precomputed per step by beginAdamStep() so the per-weight loops don't
    // repeat the pow() calls.
    double biasCorrection1;
    double biasCorrection2;
    double gradScale;    // gradient clipping factor for this step (1.0 = no clipping)
} AdamState;

void initAdam(AdamState* adam, double learningRate);

// Call once per optimizer step, before any adamUpdate() calls for that step.
// gradNorm is the global L2 norm of every gradient in the model; if it is
// larger than clipNorm (and clipNorm > 0), all gradients are scaled down so
// the step can't blow up on one unusual window.
void beginAdamStep(AdamState* adam, double learningRate, double gradNorm, double clipNorm);

// Updates n weights in place from their accumulated gradients, then zeroes
// the gradients.
void adamUpdate(const AdamState* adam, double* weights, double* grads, double* m, double* v, int n);

// Same, for a single scalar weight (a neuron's bias).
void adamUpdateScalar(const AdamState* adam, double* weight, double* grad, double* m, double* v);

// Learning-rate schedule: linear warmup for warmupSteps, then cosine decay
// from peakRate down to peakRate * finalFraction at totalSteps.
double scheduledLearningRate(long step, long totalSteps, long warmupSteps, double peakRate, double finalFraction);
