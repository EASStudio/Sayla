#pragma once

// Module include
#include "neuron.h"

// Core includes
#include <stdbool.h>

typedef enum
{
    ACTIVATION_SIGMOID, // the original hidden activation
    ACTIVATION_TANH,    // hidden activation for new models: zero-centered, trains much faster here
    ACTIVATION_SOFTMAX  // output layer: a probability distribution over the vocabulary
} Activation;

typedef struct
{
    Neuron *neurons;
    int numNeurons;
    int numInputs;
    double* outputs;
    double* deltas;         // gradient of the loss w.r.t. each neuron's weighted sum (training scratch)
    Activation activation;
}Layer;

// Legacy: sigmoid activation, weights uniform in [-1, 1].
void initLayer(Layer* layer, int numNeurons, int numInputs, double lr);

// Xavier/Glorot-style init (uniform in +-sqrt(6 / (fan_in + fan_out))),
// which keeps each layer's weighted sums in the range where tanh still has
// a useful slope, instead of saturating from the start.
void initLayerScaled(Layer* layer, int numNeurons, int numInputs, Activation activation, double lr, Rng* rng);

double* feedForwardLayer(Layer* layer, const double* inputs);
double activationDerivative(Activation activation, double output); // in terms of the activation's output
bool allocLayerTrainingState(Layer* layer);
void freeLayerTrainingState(Layer* layer);
void freeLayer(Layer* layer);
