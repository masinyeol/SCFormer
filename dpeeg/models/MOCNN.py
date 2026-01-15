import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, maxpool=True, dropout=False):
        super(ConvBlock, self).__init__()

        # Convolutional layer
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride)
        # Batch normalization
        self.bn = nn.BatchNorm1d(out_channels)
        # ELU activation
        self.elu = nn.ELU()
        # Max pooling if specified
        self.maxpool = nn.MaxPool1d(kernel_size=2, stride=2) if maxpool else None
        # Dropout if specified
        self.dropout = nn.Dropout(p=0.5) if dropout else None

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.elu(x)

        if self.maxpool:
            x = self.maxpool(x)

        if self.dropout:
            x = self.dropout(x)

        return x

class MOCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        for key, value in config.items():
            setattr(self, key, value)

        # First branch using ConvBlock
        self.branch1 = nn.Sequential(
            ConvBlock(self.nCh, 32, kernel_size=20, stride=2),
            ConvBlock(32, 32, kernel_size=9, stride=2),
            ConvBlock(32, 32, kernel_size=5, stride=1, maxpool=False),
            ConvBlock(32, 32, kernel_size=5, stride=1),
            ConvBlock(32, 32, kernel_size=3, stride=1, maxpool=False),
            ConvBlock(32, 32, kernel_size=3, stride=1, dropout=True)
        )

        # Second branch using ConvBlock
        self.branch2 = nn.Sequential(
            ConvBlock(self.nCh, 32, kernel_size=13, stride=2),
            ConvBlock(32, 32, kernel_size=7, stride=2),
            ConvBlock(32, 32, kernel_size=5, stride=1),
            ConvBlock(32, 32, kernel_size=3, stride=1, maxpool=False),
            ConvBlock(32, 32, kernel_size=3, stride=1, dropout=True)
        )

        # Third branch using ConvBlock
        self.branch3 = nn.Sequential(
            ConvBlock(self.nCh, 32, kernel_size=15, stride=2),
            ConvBlock(32, 32, kernel_size=10, stride=2),
            ConvBlock(32, 32, kernel_size=5, stride=1),
            ConvBlock(32, 48, kernel_size=3, stride=1, dropout=True)
        )

        # Fully connected classification head
        self.fc = nn.Sequential(
            nn.Linear(self.get_size(self.nCh, self.nTime), self.nCls),
            nn.LogSoftmax(dim=1),
        )

    def forward(self, x):
        # Ensure input is in the expected shape (batch_size, channels, time_steps)
        x = x.squeeze(dim=1)  # Squeeze dimension 1 if not needed, or remove if dimensions are correct
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)

        # Flatten the outputs
        x1 = x1.view(x1.size(0), -1)
        x2 = x2.view(x2.size(0), -1)
        x3 = x3.view(x3.size(0), -1)

        # Concatenate the outputs from all branches
        x = torch.cat((x1, x2, x3), dim=1)

        # Classification head
        x = self.fc(x)

        return x

    def get_size(self, nCh, nTime):
        # Simulate a forward pass with random input to get the flattened size
        x = torch.randn(1, nCh, nTime)

        # Pass through each branch to calculate the flattened size
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)

        # Concatenate the outputs and return the flattened size
        out = torch.cat((out1.view(out1.size(0), -1), out2.view(out2.size(0), -1), out3.view(out3.size(0), -1)), dim=1)

        return out.size(1)
