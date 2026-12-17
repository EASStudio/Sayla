// Module includes
#include "network.h"

// Core includes
#include <stdlib.h>
#include <string.h>
#include <math.h>

void initNetworkWithRng(Network* net, const int* layerSizes, int numLayers, double lr, Rng* rng)
{
    net->numLayers = numLayers;
    net->layers = (Layer*)calloc((size_t)numLayers, sizeof(Layer));

    for (int i = 0; i < numLayers; i++)
    {
        int inputsForThisLayer = layerSizes[i];
        int neuronsInThisLayer = layerSizes[i + 1];
        Activation activation = (i == numLayers - 1) ? ACTIVATION_SOFTMAX : ACTIVATION_TANH;
        initLayerScaled(&net->layers[i], neuronsInThisLayer, inputsForThisLayer, activation, lr, rng);
    }
}

void initNetwork(Network* net, const int* layerSizes, int numLayers, double lr)
{
    initNetworkWithRng(net, layerSizes, numLayers, lr, globalRng());
}

double* feedForwardNetwork(Network* net, const double* inputs)
{
    const double* current = inputs;

    for (int i = 0; i < net->numLayers; i++)
        current = feedForwardLayer(&net->layers[i], current);

    return net->layers[net->numLayers - 1].outputs;
}

void trainNetwork(Network* net, const double* inputs, const double* targets)
{
    feedForwardNetwork(net, inputs);

    Layer* outputLayer = &net->layers[net->numLayers - 1];

    // Deltas here follow this function's original convention: the
    // *negative* gradient, since weights are updated by adding lr * delta.
    for (int j = 0; j < outputLayer->numNeurons; j++)
    {
        double output = outputLayer->outputs[j];
        double error = targets[j] - output;
        outputLayer->deltas[j] = (outputLayer->activation == ACTIVATION_SOFTMAX)
            ? error
            : error * activationDerivative(outputLayer->activation, output);
    }

    for (int l = net->numLayers - 2; l >= 0; l--)
    {
        Layer* layer = &net->layers[l];
        Layer* nextLayer = &net->layers[l + 1];

        for (int j = 0; j < layer->numNeurons; j++)
        {
            double sum = 0.0;
            for (int k = 0; k < nextLayer->numNeurons; k++)
                sum += nextLayer->deltas[k] * nextLayer->neurons[k].weights[j];

            layer->deltas[j] = sum * activationDerivative(layer->activation, layer->outputs[j]);
        }
    }

    for (int l = 0; l < net->numLayers; l++)
    {
        Layer* layer = &net->layers[l];
        const double* layerInputs = (l == 0) ? inputs : net->layers[l - 1].outputs;

        for (int j = 0; j < layer->numNeurons; j++)
        {
            Neuron* n = &layer->neurons[j];

            for (int i = 0; i < layer->numInputs; i++)
                n->weights[i] += n->learningRate * layer->deltas[j] * layerInputs[i];

            n->bias += n->learningRate * layer->deltas[j];
        }
    }
}

double accumulateNetworkGradients(Network* net, const double* inputs, int target, double weight, double* inputGrad)
{
    feedForwardNetwork(net, inputs);

    Layer* outputLayer = &net->layers[net->numLayers - 1];
    double p = (target >= 0 && target < outputLayer->numNeurons) ? outputLayer->outputs[target] : 1e-12;
    double loss = -log(p > 1e-12 ? p : 1e-12);

    // Softmax + cross-entropy: d loss / d logit_j = p_j - y_j. (Here deltas
    // are the gradient itself, not its negative like trainNetwork's.)
    for (int j = 0; j < outputLayer->numNeurons; j++)
        outputLayer->deltas[j] = outputLayer->outputs[j] * weight;
    if (target >= 0 && target < outputLayer->numNeurons)
        outputLayer->deltas[target] -= weight;

    // Backpropagate deltas through the hidden layers, using the current
    // (not yet updated) weights.
    for (int l = net->numLayers - 2; l >= 0; l--)
    {
        Layer* layer = &net->layers[l];
        Layer* nextLayer = &net->layers[l + 1];

        for (int j = 0; j < layer->numNeurons; j++)
            layer->deltas[j] = 0.0;

        for (int k = 0; k < nextLayer->numNeurons; k++)
        {
            double d = nextLayer->deltas[k];
            const double* w = nextLayer->neurons[k].weights;
            for (int j = 0; j < layer->numNeurons; j++)
                layer->deltas[j] += d * w[j];
        }

        for (int j = 0; j < layer->numNeurons; j++)
            layer->deltas[j] *= activationDerivative(layer->activation, layer->outputs[j]);
    }

    // Gradient w.r.t. the network's inputs, also from pre-update weights.
    if (inputGrad != NULL)
    {
        Layer* first = &net->layers[0];
        for (int i = 0; i < first->numInputs; i++) inputGrad[i] = 0.0;

        for (int j = 0; j < first->numNeurons; j++)
        {
            double d = first->deltas[j];
            const double* w = first->neurons[j].weights;
            for (int i = 0; i < first->numInputs; i++)
                inputGrad[i] += d * w[i];
        }
    }

    // Accumulate weight gradients.
    for (int l = 0; l < net->numLayers; l++)
    {
        Layer* layer = &net->layers[l];
        const double* layerInputs = (l == 0) ? inputs : net->layers[l - 1].outputs;

        for (int j = 0; j < layer->numNeurons; j++)
        {
            Neuron* n = &layer->neurons[j];
            double d = layer->deltas[j];
            double* g = n->weightGrads;

            for (int i = 0; i < layer->numInputs; i++)
                g[i] += d * layerInputs[i];

            n->biasGrad += d;
        }
    }

    return loss;
}

bool allocNetworkTrainingState(Network* net)
{
    for (int l = 0; l < net->numLayers; l++)
        if (!allocLayerTrainingState(&net->layers[l])) return false;
    return true;
}

void freeNetworkTrainingState(Network* net)
{
    for (int l = 0; l < net->numLayers; l++)
        freeLayerTrainingState(&net->layers[l]);
}

double networkGradSquaredNorm(const Network* net)
{
    double sum = 0.0;
    for (int l = 0; l < net->numLayers; l++)
    {
        const Layer* layer = &net->layers[l];
        for (int j = 0; j < layer->numNeurons; j++)
        {
            const Neuron* n = &layer->neurons[j];
            for (int i = 0; i < n->numInputs; i++)
                sum += n->weightGrads[i] * n->weightGrads[i];
            sum += n->biasGrad * n->biasGrad;
        }
    }
    return sum;
}

void applyNetworkGradients(Network* net, const AdamState* adam)
{
    for (int l = 0; l < net->numLayers; l++)
    {
        Layer* layer = &net->layers[l];
        for (int j = 0; j < layer->numNeurons; j++)
        {
            Neuron* n = &layer->neurons[j];
            adamUpdate(adam, n->weights, n->weightGrads, n->weightM, n->weightV, n->numInputs);
            adamUpdateScalar(adam, &n->bias, &n->biasGrad, &n->biasM, &n->biasV);
        }
    }
}

bool copyNetwork(Network* dst, const Network* src)
{
    dst->numLayers = src->numLayers;
    dst->layers = (Layer*)calloc((size_t)src->numLayers, sizeof(Layer));
    if (!dst->layers) return false;

    for (int l = 0; l < src->numLayers; l++)
    {
        const Layer* s = &src->layers[l];
        Layer* d = &dst->layers[l];

        d->numNeurons = s->numNeurons;
        d->numInputs = s->numInputs;
        d->activation = s->activation;
        d->neurons = (Neuron*)calloc((size_t)s->numNeurons, sizeof(Neuron));
        d->outputs = (double*)calloc((size_t)s->numNeurons, sizeof(double));
        d->deltas = (double*)calloc((size_t)s->numNeurons, sizeof(double));
        if (!d->neurons || !d->outputs || !d->deltas) return false;

        for (int j = 0; j < s->numNeurons; j++)
        {
            const Neuron* sn = &s->neurons[j];
            Neuron* dn = &d->neurons[j];
            dn->numInputs = sn->numInputs;
            dn->bias = sn->bias;
            dn->learningRate = sn->learningRate;
            dn->weights = (double*)malloc(sizeof(double) * (size_t)sn->numInputs);
            if (!dn->weights) return false;
            memcpy(dn->weights, sn->weights, sizeof(double) * (size_t)sn->numInputs);
        }
    }
    return true;
}

void freeNetwork(Network* net)
{
    if (net->layers == NULL) return;

    for (int i = 0; i < net->numLayers; i++)
        freeLayer(&net->layers[i]);

    free(net->layers);
    net->layers = NULL;
    net->numLayers = 0;
}
