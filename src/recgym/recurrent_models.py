import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size,
        num_classes,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    ):
        super().__init__()

        # LSTM processes the sensor measurements over time
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Convert the final hidden state into class scores
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x shape: (batch_size, time_steps, channels)

        # hidden contains the final hidden states of all layers
        _, (hidden, cell) = self.lstm(x)

        # Select the hidden state of the last LSTM layer
        last_hidden = hidden[-1]

        # Predict scores for every exercise category
        logits = self.classifier(last_hidden)

        return logits



class GRUClassifier(nn.Module):
    def __init__(
        self,
        input_size,
        num_classes,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    ):
        super().__init__()

        # GRU processes sensor measurements over time
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Convert the final hidden state into class scores
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x shape: (batch_size, time_steps, channels)

        # GRU returns the output sequence and final hidden states
        _, hidden = self.gru(x)

        # Select the hidden state of the last GRU layer
        last_hidden = hidden[-1]

        # Predict scores for each exercise category
        logits = self.classifier(last_hidden)

        return logits
