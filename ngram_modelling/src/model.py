from torch import nn
import torch.nn.functional as F

class NGramLanguageModel(nn.Module):
    """Neural network which can be trained to predict subsequent tokens from a vocabulary.
    Contains embedding layer and hidden layer. Embeddings are passed through a linear function
    with ReLu activation to the hidden layer, and then to a linear function with softmax activation
    to get log probabilities.
    """

    def __init__(self, vocab_size, embedding_dim, context_size, hidden_layer_size):
        super(NGramLanguageModel, self).__init__()
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.linear1 = nn.Linear(context_size * embedding_dim, hidden_layer_size)
        self.linear2 = nn.Linear(hidden_layer_size, vocab_size)

    def forward(self, inputs):
        embeds = self.embeddings(inputs).view((1, -1))
        out = F.relu(self.linear1(embeds))
        out = self.linear2(out)
        log_probs = F.log_softmax(out, dim=1)
        return log_probs


