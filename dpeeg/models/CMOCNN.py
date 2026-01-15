import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super(SEBlock, self).__init__()
        # Squeeze and Excitation block
        self.fc1 = nn.Linear(in_channels, in_channels // reduction)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Squeeze: Global average pooling
        avg_pool = torch.mean(x, dim=-1, keepdim=True)  # Global average pooling across the time axis
        
        # Excitation: Fully connected layers
        avg_pool = avg_pool.view(avg_pool.size(0), -1)  # Flatten the pooled output
        x_se = F.relu(self.fc1(avg_pool))  # First fully connected layer
        x_se = self.fc2(x_se)  # Second fully connected layer
        x_se = self.sigmoid(x_se).view(x_se.size(0), -1, 1)  # Sigmoid and reshape

        # Scale the input features by the excitation weights
        return x * x_se.expand_as(x)  # Broadcasting to match input size


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, maxpool=True, dropout=False, use_se=False):
        super(ConvBlock, self).__init__()
        
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride)
        self.bn = nn.BatchNorm1d(out_channels)
        self.elu = nn.ELU()
        self.maxpool = nn.MaxPool1d(kernel_size=2, stride=2) if maxpool else None
        self.dropout = nn.Dropout(p=0.5) if dropout else None
        self.use_se = use_se
        
        # Squeeze-and-Excitation block
        if self.use_se:
            self.se_block = SEBlock(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.elu(x)
        
        if self.maxpool:
            x = self.maxpool(x)
        
        if self.dropout:
            x = self.dropout(x)
        
        if self.use_se:
            x = self.se_block(x)
        
        return x

class CMOCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        for key, value in config.items():
            setattr(self, key, value)

        # First branch using ConvBlock
        self.branch1 = nn.Sequential(
            ConvBlock(self.nCh, 32, kernel_size=20, stride=2, use_se=True),
            ConvBlock(32, 32, kernel_size=9, stride=2, use_se=True),
            ConvBlock(32, 32, kernel_size=5, stride=1, maxpool=False, use_se=True),
            ConvBlock(32, 32, kernel_size=5, stride=1, use_se=True),
            ConvBlock(32, 32, kernel_size=3, stride=1, maxpool=False, use_se=True),
            ConvBlock(32, 32, kernel_size=3, stride=1, dropout=True, use_se=True)
        )

        # Second branch using ConvBlock
        self.branch2 = nn.Sequential(
            ConvBlock(self.nCh, 32, kernel_size=13, stride=2, use_se=True),
            ConvBlock(32, 32, kernel_size=7, stride=2, use_se=True),
            ConvBlock(32, 32, kernel_size=5, stride=1, use_se=True),
            ConvBlock(32, 32, kernel_size=3, stride=1, maxpool=False, use_se=True),
            ConvBlock(32, 32, kernel_size=3, stride=1, dropout=True, use_se=True)
        )

        # Third branch using ConvBlock
        self.branch3 = nn.Sequential(
            ConvBlock(self.nCh, 32, kernel_size=15, stride=2, use_se=True),
            ConvBlock(32, 32, kernel_size=10, stride=2, use_se=True),
            ConvBlock(32, 32, kernel_size=5, stride=1, use_se=True),
            ConvBlock(32, 48, kernel_size=3, stride=1, dropout=True, use_se=True)
        )

        # Fully connected classification head
        self.fc = nn.Sequential(
            nn.Linear(self.get_size(self.nCh, self.nTime), self.nCls),
            nn.LogSoftmax(dim=1),
        )

    def forward(self, x):
        # Get the output from each branch\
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