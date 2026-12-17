// Module includes
#include "neuron.h"

// Core includes
#include <math.h>
#include <stdlib.h>

void initNeuron(int numInputs, double lr, Neuron* neuron)
{
    initNeuronScaled(numInputs, 1.0, lr, globalRng(), neuron);
    neuron->bias = rngRange(globalRng(), -1.0, 1.0);
}

void initNeuronScaled(int numInputs, double initRange, double lr, Rng* rng, Neuron* neuron)
{
    neuron->learningRate = lr;
    neuron->numInputs = numInputs;
    neuron->bias = 0.0;

    neuron->weights = (double*)malloc(sizeof(double) * (size_t)numInputs);
    for (int i = 0; i < numInputs; ++i)
        neuron->weights[i] = rngRange(rng, -initRange, initRange);

    neuron->weightGrads = NULL;
    neuron->weightM = NULL;
    neuron->weightV = NULL;
    neuron->biasGrad = 0.0;
    neuron->biasM = 0.0;
    neuron->biasV = 0.0;
}

double neuronWeightedSum(const double* inputs, const Neuron* neuron)
{
    double sum = neuron->bias;
    const double* w = neuron->weights;
    int n = neuron->numInputs;

    for (int i = 0; i < n; ++i)
        sum += inputs[i] * w[i];

    return sum;
}

double feedForward(const double* inputs, int numInputs, Neuron* neuron)
{
    (void)numInputs; // neuron->numInputs is authoritative
    return sigmoid(neuronWeightedSum(inputs, neuron));
}

void trainNeuron(const double* inputs, int numInputs, double target, Neuron* neuron)
{
    double output = feedForward(inputs, numInputs, neuron);

    // Calculate error
    double error = target - output;

    // Derivative of sigmoid function
    double errorGradient = error * output * (1.0 - output);

    for (int i = 0; i < numInputs; ++i)
        neuron->weights[i] += neuron->learningRate * errorGradient * inputs[i];

    neuron->bias += neuron->learningRate * errorGradient;
}

double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

bool allocNeuronTrainingState(Neuron* neuron)
{
    if (neuron->weightGrads != NULL) return true;

    size_t n = (size_t)neuron->numInputs;
    neuron->weightGrads = (double*)calloc(n, sizeof(double));
    neuron->weightM = (double*)calloc(n, sizeof(double));
    neuron->weightV = (double*)calloc(n, sizeof(double));
    neuron->biasGrad = neuron->biasM = neuron->biasV = 0.0;

    if (!neuron->weightGrads || !neuron->weightM || !neuron->weightV)
    {
        freeNeuronTrainingState(neuron);
        return false;
    }
    return true;
}

void freeNeuronTrainingState(Neuron* neuron)
{
    free(neuron->weightGrads);
    free(neuron->weightM);
    free(neuron->weightV);
    neuron->weightGrads = NULL;
    neuron->weightM = NULL;
    neuron->weightV = NULL;
    neuron->biasGrad = neuron->biasM = neuron->biasV = 0.0;
}

void freeNeuron(Neuron* neuron)
{
    freeNeuronTrainingState(neuron);
    free(neuron->weights);
    neuron->weights = NULL;
}
