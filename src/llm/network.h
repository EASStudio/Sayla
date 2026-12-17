#pragma once

// Module includes
#include "layer.h"
#include "optimizer.h"

// Core includes
#include <stdbool.h>

typedef struct
{
    Layer* layers;
    int numLayers;
}Network;

// Hidden layers use tanh and Xavier-scaled weights; the last layer is a
// softmax over layerSizes[numLayers]. layerSizes has numLayers + 1 entries
// (the first is the input size).
void initNetwork(Network* net, const int* layerSizes, int numLayers, double lr);
void initNetworkWithRng(Network* net, const int* layerSizes, int numLayers, double lr, Rng* rng);

double* feedForwardNetwork(Network* net, const double* inputs);

// Legacy single-example SGD step (one-hot targets). Not used by the engine
// anymore; kept so older code and experiments still build.
void trainNetwork(Network* net, const double* inputs, const double* targets);

// One training example for the softmax + cross-entropy output: runs the
// forward pass, adds this example's gradients (scaled by weight) into each
// neuron's gradient buffers, and returns the example's loss, -ln p(target).
// If inputGrad is not NULL, it receives d(weight * loss)/d(inputs),
// computed from the weights *before* any update -- the old engine read the
// first layer's weights after trainNetwork() had already changed them,
// which fed a slightly wrong gradient back into attention every step.
// Requires allocNetworkTrainingState().
double accumulateNetworkGradients(Network* net, const double* inputs, int target, double weight, double* inputGrad);

bool allocNetworkTrainingState(Network* net);
void freeNetworkTrainingState(Network* net);
double networkGradSquaredNorm(const Network* net);
void applyNetworkGradients(Network* net, const AdamState* adam);

// Deep copy of the weights and shape (no training state). dst must not
// hold a network already.
bool copyNetwork(Network* dst, const Network* src);

void freeNetwork(Network* net);
