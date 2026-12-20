import torch

from ngram_modelling.src.constants import NUM_EPOCHS


def train(model, loss_function, optimizer, index, ngrams):
    losses = []

    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        for context, target in ngrams:
            # 1. Forward pass
            # Compute tensors from words
            corpus_indices = torch.tensor([index[w] for w in context], dtype=torch.long)
            # Reset gradients
            model.zero_grad()
            # Compute log probabilities
            log_probs = model(corpus_indices)
            # Compute loss
            loss = loss_function(
                log_probs, torch.tensor([index[target]], dtype=torch.long)
            )

            # 2. Backpropagation
            loss.backward()
            optimizer.step()

            # Increment total loss for this epoch
            total_loss += loss.item()
        losses.append(total_loss)
    return losses
