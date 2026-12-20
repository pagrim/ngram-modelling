# Ngram Modelling

This example is based on a [pytorch tutorial](https://docs.pytorch.org/tutorials/beginner/nlp/word_embeddings_tutorial.html). The example was motivated by researching LLM's and wanting to refresh understanding of embeddings.

In this simple example a neural network is trained on trigrams of `([word1, word2], word3)` where `word3` is the target to learn. The network uses an embedding layer and hidden layer with ReLu and softmax activation functions. The embedding layer enables the model to learn relative positioning. The ReLu activation enables the model to learn non-linear relationships. The loss function is negative log likelihood, which is minimised in the training phase.

Some small improvements were made over the original tutorial:
1. More intuitive bigram ordering
2. Using more meaningful learning rate and number of epochs
3. Clearer explanations (subjective!)
