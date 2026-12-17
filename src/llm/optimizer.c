// Module includes
#include "optimizer.h"

// Core includes
#include <math.h>

#ifndef M_PI
  #define M_PI 3.14159265358979323846
#endif

void initAdam(AdamState* adam, double learningRate)
{
    adam->learningRate = learningRate;
    adam->beta1 = 0.9;
    adam->beta2 = 0.999;
    adam->epsilon = 1e-8;
    adam->step = 0;
    adam->biasCorrection1 = 1.0;
    adam->biasCorrection2 = 1.0;
    adam->gradScale = 1.0;
}

void beginAdamStep(AdamState* adam, double learningRate, double gradNorm, double clipNorm)
{
    adam->step++;
    adam->learningRate = learningRate;
    adam->biasCorrection1 = 1.0 - pow(adam->beta1, (double)adam->step);
    adam->biasCorrection2 = 1.0 - pow(adam->beta2, (double)adam->step);
    adam->gradScale = (clipNorm > 0.0 && gradNorm > clipNorm) ? clipNorm / gradNorm : 1.0;
}

void adamUpdate(const AdamState* adam, double* weights, double* grads, double* m, double* v, int n)
{
    const double b1 = adam->beta1;
    const double b2 = adam->beta2;
    const double oneMinusB1 = 1.0 - b1;
    const double oneMinusB2 = 1.0 - b2;
    const double stepSize = adam->learningRate / adam->biasCorrection1;
    const double invBc2 = 1.0 / adam->biasCorrection2;
    const double eps = adam->epsilon;
    const double scale = adam->gradScale;

    for (int i = 0; i < n; i++)
    {
        double g = grads[i] * scale;
        grads[i] = 0.0;

        m[i] = b1 * m[i] + oneMinusB1 * g;
        v[i] = b2 * v[i] + oneMinusB2 * g * g;
        weights[i] -= stepSize * m[i] / (sqrt(v[i] * invBc2) + eps);
    }
}

void adamUpdateScalar(const AdamState* adam, double* weight, double* grad, double* m, double* v)
{
    adamUpdate(adam, weight, grad, m, v, 1);
}

double scheduledLearningRate(long step, long totalSteps, long warmupSteps, double peakRate, double finalFraction)
{
    if (warmupSteps > 0 && step < warmupSteps)
        return peakRate * (double)(step + 1) / (double)warmupSteps;

    if (totalSteps <= warmupSteps) return peakRate;

    double progress = (double)(step - warmupSteps) / (double)(totalSteps - warmupSteps);
    if (progress > 1.0) progress = 1.0;
    if (progress < 0.0) progress = 0.0;

    double cosine = 0.5 * (1.0 + cos(M_PI * progress)); // 1 -> 0
    return peakRate * (finalFraction + (1.0 - finalFraction) * cosine);
}
