#pragma once

// Module includes
#include "rng.h"

// Core includes
#include <stdbool.h>

typedef struct
{
    double* weights;
    int numInputs;
    double bias;
    double learningRate; // only used by the legacy SGD path (trainNeuron / trainNetwork)

    // Training state: gradients accumulated over a batch, plus Adam's two
    // running averages per weight. NULL until allocNeuronTrainingState(),
    // so a model loaded only for answering questions doesn't carry three
    // extra copies of every weight around.
    double* weightGrads;
    double* weightM;
    double* weightV;
    double biasGrad;
    double biasM;
    double biasV;
} Neuron;

// Legacy initialization: every weight uniform in [-1, 1]. Kept for
// compatibility, but too large for layers with many inputs -- the summed
// input saturates the activation and gradients vanish (see network.c).
void initNeuron(int numInputs, double lr, Neuron* neuron);

// Weights uniform in [-initRange, initRange], bias 0.
void initNeuronScaled(int numInputs, double initRange, double lr, Rng* rng, Neuron* neuron);

double neuronWeightedSum(const double* inputs, const Neuron* neuron); // bias + w . x
double feedForward(const double* inputs, int numInputs, Neuron* neuron); // sigmoid(weighted sum)
void trainNeuron(const double* inputs, int numInputs, double target, Neuron* neuron);
double sigmoid(double x);

bool allocNeuronTrainingState(Neuron* neuron);
void freeNeuronTrainingState(Neuron* neuron);
void freeNeuron(Neuron* neuron);