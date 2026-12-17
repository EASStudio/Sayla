// Module includes
#include "layer.h"

// Core includes
#include <stdlib.h>
#include <math.h>

static void allocLayerBuffers(Layer* layer, int numNeurons, int numInputs, Activation activation)
{
    layer->numNeurons = numNeurons;
    layer->numInputs = numInputs;
    layer->activation = activation;

    layer->neurons = (Neuron*)calloc((size_t)numNeurons, sizeof(Neuron));
    layer->outputs = (double*)calloc((size_t)numNeurons, sizeof(double));
    layer->deltas = (double*)calloc((size_t)numNeurons, sizeof(double));
}

void initLayer(Layer* layer, int numNeurons, int numInputs, double lr)
{
    allocLayerBuffers(layer, numNeurons, numInputs, ACTIVATION_SIGMOID);

    for (int i = 0; i < numNeurons; i++)
        initNeuron(numInputs, lr, &layer->neurons[i]);
}

void initLayerScaled(Layer* layer, int numNeurons, int numInputs, Activation activation, double lr, Rng* rng)
{
    allocLayerBuffers(layer, numNeurons, numInputs, activation);

    double range = sqrt(6.0 / (double)(numInputs + numNeurons));
    for (int i = 0; i < numNeurons; i++)
        initNeuronScaled(numInputs, range, lr, rng, &layer->neurons[i]);
}

double* feedForwardLayer(Layer* layer, const double* inputs)
{
    if (layer->activation == ACTIVATION_SOFTMAX)
    {
        // Raw logits first (no activation), stored directly into outputs
        // as scratch space -- normalized into real probabilities below.
        double maxRaw = -1.0e300;
        for (int j = 0; j < layer->numNeurons; j++)
        {
            double sum = neuronWeightedSum(inputs, &layer->neurons[j]);
            layer->outputs[j] = sum;
            if (sum > maxRaw) maxRaw = sum;
        }

        // Subtracting the max before exponentiating keeps this numerically
        // stable without changing the result (softmax is shift-invariant).
        double expSum = 0.0;
        for (int j = 0; j < layer->numNeurons; j++)
        {
            double e = exp(layer->outputs[j] - maxRaw);
            layer->outputs[j] = e;
            expSum += e;
        }

        for (int j = 0; j < layer->numNeurons; j++)
            layer->outputs[j] /= expSum;

        return layer->outputs;
    }

    if (layer->activation == ACTIVATION_TANH)
    {
        for (int i = 0; i < layer->numNeurons; i++)
            layer->outputs[i] = tanh(neuronWeightedSum(inputs, &layer->neurons[i]));
        return layer->outputs;
    }

    for (int i = 0; i < layer->numNeurons; i++)
        layer->outputs[i] = sigmoid(neuronWeightedSum(inputs, &layer->neurons[i]));

    return layer->outputs;
}

double activationDerivative(Activation activation, double output)
{
    switch (activation)
    {
        case ACTIVATION_TANH:    return 1.0 - output * output;
        case ACTIVATION_SIGMOID: return output * (1.0 - output);
        default:                 return 1.0; // softmax is handled together with cross-entropy in network.c
    }
}

bool allocLayerTrainingState(Layer* layer)
{
    for (int i = 0; i < layer->numNeurons; i++)
        if (!allocNeuronTrainingState(&layer->neurons[i])) return false;
    return true;
}

void freeLayerTrainingState(Layer* layer)
{
    for (int i = 0; i < layer->numNeurons; i++)
        freeNeuronTrainingState(&layer->neurons[i]);
}

void freeLayer(Layer* layer)
{
    if (layer->neurons != NULL)
    {
        for (int i = 0; i < layer->numNeurons; i++)
            freeNeuron(&layer->neurons[i]);
    }

    free(layer->neurons);
    free(layer->outputs);
    free(layer->deltas);
    layer->neurons = NULL;
    layer->outputs = NULL;
    layer->deltas = NULL;
    layer->numNeurons = 0;
}
