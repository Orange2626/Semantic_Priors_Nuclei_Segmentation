"""
    FCDenseNet-103 model definition
    ported from: https://github.com/bfortuner/pytorch_tiramisu
"""

import torch.nn as nn
import torch

import torch.nn.functional as F
from torchvision.models import resnet50

from .densenet_layers import *

class FCDenseNet_103(nn.Module):
    def __init__(self, in_channels, down_blocks=(4,5,7,10,12),
                 up_blocks=(12,10,7,5,4), bottleneck_layers=15,
                 growth_rate=16, out_chans_first_conv=48, out_chans_last=1, p=0.2):
        super().__init__()
        self.p = p
        self.down_blocks = down_blocks
        self.up_blocks = up_blocks
        cur_channels_count = 0
        skip_connection_channel_counts = []

        ## First Convolution ##

        self.add_module('firstconv', nn.Conv2d(in_channels=in_channels,
                  out_channels=out_chans_first_conv, kernel_size=3,
                  stride=1, padding=1, bias=True))
        cur_channels_count = out_chans_first_conv

        #####################
        # Downsampling path #
        #####################

        self.denseBlocksDown = nn.ModuleList([])
        self.transDownBlocks = nn.ModuleList([])
        for i in range(len(down_blocks)):
            self.denseBlocksDown.append(
                DenseBlock(cur_channels_count, growth_rate, down_blocks[i], p))
            cur_channels_count += (growth_rate*down_blocks[i])
            skip_connection_channel_counts.insert(0,cur_channels_count)
            self.transDownBlocks.append(TransitionDown(cur_channels_count, p))

        #####################
        #     Bottleneck    #
        #####################

        self.add_module('bottleneck',Bottleneck(cur_channels_count,
                                     growth_rate, bottleneck_layers, p))
        prev_block_channels = growth_rate*bottleneck_layers
        cur_channels_count += prev_block_channels

        #######################
        #   Upsampling path   #
        #######################

        self.transUpBlocks = nn.ModuleList([])
        self.denseBlocksUp = nn.ModuleList([])
        for i in range(len(up_blocks)-1):
            self.transUpBlocks.append(TransitionUp(prev_block_channels, prev_block_channels))
            cur_channels_count = prev_block_channels + skip_connection_channel_counts[i]

            self.denseBlocksUp.append(DenseBlock(
                cur_channels_count, growth_rate, up_blocks[i], p,
                    upsample=True))
            prev_block_channels = growth_rate*up_blocks[i]
            cur_channels_count += prev_block_channels

        ## Final DenseBlock ##

        self.transUpBlocks.append(TransitionUp(
            prev_block_channels, prev_block_channels))
        cur_channels_count = prev_block_channels + skip_connection_channel_counts[-1]

        self.denseBlocksUp.append(DenseBlock(
            cur_channels_count, growth_rate, up_blocks[-1], p,
                upsample=False))
        cur_channels_count += growth_rate*up_blocks[-1]

        self.finalConv = nn.Conv2d(in_channels=cur_channels_count,
               out_channels=out_chans_last, kernel_size=1, stride=1,
                   padding=0, bias=True)

    def forward(self, x):
        out = self.firstconv(x)

        skip_connections = []
        for i in range(len(self.down_blocks)):
            out = self.denseBlocksDown[i](out)
            skip_connections.append(out)
            out = self.transDownBlocks[i](out)

        out = self.bottleneck(out)
        for i in range(len(self.up_blocks)):
            skip = skip_connections.pop()
            out = self.transUpBlocks[i](out, skip)
            out = self.denseBlocksUp[i](out)

        out = self.finalConv(out)
        return out

class ResNetFCDenseNet_103(nn.Module):
    def __init__(self, in_channels=3,
                 up_blocks=(12, 10, 7, 5),
                 bottleneck_layers=15,
                 growth_rate=16,
                 out_chans_last=1,
                 out_chans_first_conv=48,
                 p=0.2,
                 pretrained=True,
                 freeze_encoder=True):
        super().__init__()
        self.p = p
        self.up_blocks = up_blocks
        self.growth_rate = growth_rate

        # -------------------------------
        # ResNet50 Encoder
        # -------------------------------
        resnet = resnet50(pretrained=pretrained)

        self.encoder = nn.Sequential(
            resnet.conv1,   # 64 channels
            resnet.bn1,
            resnet.relu,
        )
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1  # 256
        self.layer2 = resnet.layer2  # 512
        self.layer3 = resnet.layer3  # 1024
        self.layer4 = resnet.layer4  # 2048

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            for param in self.layer1.parameters():
                param.requires_grad = False

        # Save skip connection channels in reverse order
        self.skip_connection_channel_counts = [
            1024,  # layer3
            512,   # layer2
            256,   # layer1
            64     # after conv1/relu
        ]

        # -------------------------------
        # Bottleneck
        # -------------------------------
        self.bottleneck = Bottleneck(in_channels=2048,
                                     growth_rate=growth_rate,
                                     n_layers=bottleneck_layers,
                                     p=p)

        prev_block_channels = growth_rate * bottleneck_layers
        cur_channels_count = 2048 + prev_block_channels

        # -------------------------------
        # Decoder (Dense Upsampling Path)
        # -------------------------------
        self.transUpBlocks = nn.ModuleList([])
        self.denseBlocksUp = nn.ModuleList([])

        for i in range(len(up_blocks)-1):
            skip_channels = self.skip_connection_channel_counts[i]
            self.transUpBlocks.append(TransitionUp(prev_block_channels, prev_block_channels))

            cur_channels_count = prev_block_channels + skip_channels

            self.denseBlocksUp.append(DenseBlock(cur_channels_count,
                                                 growth_rate,
                                                 up_blocks[i],
                                                 p,
                                                 upsample=True))
            prev_block_channels = growth_rate * up_blocks[i]
            cur_channels_count += prev_block_channels

        # Final upsampling block
        self.transUpBlocks.append(TransitionUp(prev_block_channels, prev_block_channels))
        cur_channels_count = prev_block_channels + self.skip_connection_channel_counts[-1]

        self.denseBlocksUp.append(DenseBlock(cur_channels_count,
                                             growth_rate,
                                             up_blocks[-1],
                                             p,
                                             upsample=False))
        cur_channels_count += growth_rate * up_blocks[-1]

        # -------------------------------
        # Final 1x1 Conv Output
        # -------------------------------
        self.finalConv = nn.Conv2d(in_channels=cur_channels_count,
                                   out_channels=out_chans_last,
                                   kernel_size=1,
                                   stride=1,
                                   padding=0,
                                   bias=True)

    def forward(self, x):
        input_size = x.shape[2:]  # Save the input spatial size for later upsampling
        skip_connections = []

        # Encoder
        x = self.encoder(x)         # After conv1+bn+relu (64)
        skip_connections.append(x)

        x = self.maxpool(x)
        x = self.layer1(x)          # 256
        skip_connections.append(x)

        x = self.layer2(x)          # 512
        skip_connections.append(x)

        x = self.layer3(x)          # 1024
        skip_connections.append(x)

        x = self.layer4(x)          # 2048

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        for i in range(len(self.up_blocks)):
            skip = skip_connections.pop()
            x = self.transUpBlocks[i](x, skip)
            x = self.denseBlocksUp[i](x)

        # Final 1x1 conv
        x = self.finalConv(x)

        # Upsample to input size
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)

        return x