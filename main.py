import torch
from torch import nn, optim

from ngram_modelling.src.constants import (
    CONTEXT_SIZE,
    EMBEDDING_DIM,
    HIDDEN_LAYER_SIZE,
    LEARNING_RATE,
)
from ngram_modelling.src.corpus import CORPUS, INDEX, REVERSE_INDEX, VOCAB
from ngram_modelling.src.model import NGramLanguageModel
from ngram_modelling.src.ngrams import build_ngrams
from ngram_modelling.src.train import train

# Construct ngrams from corpus
ngrams = build_ngrams(CONTEXT_SIZE, CORPUS)
print(f"First 3 ngrams:\n {ngrams[:3]}")

# Create a language model, choosing vocab, 10 dimensional embeddings, n=2 (bigrams)
# and hidden layer size 128. These are common choices but arbitrary.
model = NGramLanguageModel(len(VOCAB), EMBEDDING_DIM, CONTEXT_SIZE, HIDDEN_LAYER_SIZE)

# Use negative log likelihood loss function
loss_function = nn.NLLLoss()
# Optimise with stochastic gradient descent
optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)

losses = train(model, loss_function, optimizer, INDEX, ngrams)
print(f"We see decreasing losses: {losses}")

# Now we should be able to see words used together are closer in the embeddings
print(model.embeddings.weight[INDEX["beauty"]])

# We can predict subsequent words, test with the first two ngrams
for test_index in range(2):
    test_ngram = ngrams[test_index][0]
    print(f"Predicting on test ngram {test_ngram}")
    test_tensor = torch.tensor([INDEX[c] for c in test_ngram], dtype=torch.long)
    log_probs = model(test_tensor)
    print(f"Test tensor {test_tensor}")
    prediction = torch.argmax(log_probs, dim=1).item()
    print(
        f"Predicted subsequent word {REVERSE_INDEX[prediction]} at index {prediction}"
    )
