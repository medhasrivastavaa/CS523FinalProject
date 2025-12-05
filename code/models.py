"""
CIFAR-10 Model Definitions and Pretrained Weight Loading

This module provides CIFAR-10 trained models with pretrained weights.
Based on pytorch-cifar-models but vendored to avoid installation issues.

Author: CS523 Fall 2025 Project Team
"""

import torch
import torch.nn as nn
import urllib.request
from pathlib import Path


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = nn.Sequential()  # Changed from 'shortcut' to 'downsample' to match checkpoint
        if stride != 1 or in_planes != self.expansion * planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.downsample(x)  # Changed from 'shortcut' to 'downsample'
        out = torch.relu(out)
        return out


class ResNet_CIFAR(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, base_width=16):
        super(ResNet_CIFAR, self).__init__()
        self.in_planes = base_width

        self.conv1 = nn.Conv2d(3, base_width, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.layer1 = self._make_layer(block, base_width, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, base_width * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, base_width * 4, num_blocks[2], stride=2)
        self.fc = nn.Linear(base_width * 4 * block.expansion, num_classes)  # Changed from 'linear' to 'fc' to match checkpoint

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = torch.nn.functional.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


def resnet18_cifar10(pretrained=True, device='cuda'):
    """
    ResNet-20 for CIFAR-10 with optional pretrained weights.
    (Using resnet20 weights since resnet18 CIFAR-10 weights are not available)

    Args:
        pretrained (bool): If True, download and load pretrained weights
        device (str): Device to load model on

    Returns:
        nn.Module: ResNet-20 model
    """
    # ResNet-20: 3 layers with 3 blocks each, base_width=16
    model = ResNet_CIFAR(BasicBlock, [3, 3, 3], num_classes=10, base_width=16)

    if pretrained:
        # Try torch.hub first
        try:
            print("Loading ResNet-20 from pytorch-cifar-models via torch.hub...")
            model = torch.hub.load("chenyaofo/pytorch-cifar-models",
                                   "cifar10_resnet20",
                                   pretrained=True,
                                   trust_repo=True)
            print("✓ ResNet-20 pretrained weights loaded successfully")
            return model.to(device)
        except Exception as e:
            print(f"⚠ Failed to load from torch.hub: {e}")
            print("  Trying direct weight download...")

        # Fallback: Download weights if not cached
        cache_dir = Path.home() / ".cache" / "cifar10_models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        weight_path = cache_dir / "cifar10_resnet20.pt"  # Fixed filename
        weight_url = "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt"

        if not weight_path.exists():
            print(f"Downloading ResNet-20 pretrained weights to {weight_path}...")
            try:
                urllib.request.urlretrieve(weight_url, weight_path)
                print("✓ Download complete")
            except Exception as e:
                print(f"⚠ Failed to download weights: {e}")
                print("  Using randomly initialized weights instead")
                return model.to(device)

        try:
            print(f"Loading pretrained weights from {weight_path}...")
            state_dict = torch.load(weight_path, map_location=device, weights_only=False)
            model.load_state_dict(state_dict, strict=True)
            print("✓ ResNet-20 pretrained weights loaded successfully")
        except Exception as e:
            print(f"⚠ Failed to load weights: {e}")
            print("  Using randomly initialized weights instead")

    return model.to(device)


class WideBasicBlock(nn.Module):
    """Wide Basic Block for WideResNet"""
    def __init__(self, in_planes, out_planes, stride, dropout_rate=0.0):
        super(WideBasicBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != out_planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False),
            )

    def forward(self, x):
        out = self.conv1(torch.relu(self.bn1(x)))
        out = self.dropout(out)
        out = self.conv2(torch.relu(self.bn2(out)))
        out += self.shortcut(x)
        return out


class WideResNet(nn.Module):
    """WideResNet for CIFAR-10"""
    def __init__(self, depth=28, widen_factor=10, dropout_rate=0.0, num_classes=10):
        super(WideResNet, self).__init__()

        assert (depth - 4) % 6 == 0, 'depth should be 6n+4'
        n = (depth - 4) // 6
        k = widen_factor

        nStages = [16, 16*k, 32*k, 64*k]

        self.conv1 = nn.Conv2d(3, nStages[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.layer1 = self._make_layer(WideBasicBlock, nStages[0], nStages[1], n, stride=1, dropout_rate=dropout_rate)
        self.layer2 = self._make_layer(WideBasicBlock, nStages[1], nStages[2], n, stride=2, dropout_rate=dropout_rate)
        self.layer3 = self._make_layer(WideBasicBlock, nStages[2], nStages[3], n, stride=2, dropout_rate=dropout_rate)
        self.bn1 = nn.BatchNorm2d(nStages[3])
        self.fc = nn.Linear(nStages[3], num_classes)

    def _make_layer(self, block, in_planes, out_planes, num_blocks, stride, dropout_rate):
        layers = []
        layers.append(block(in_planes, out_planes, stride, dropout_rate))
        for _ in range(1, num_blocks):
            layers.append(block(out_planes, out_planes, 1, dropout_rate))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = torch.relu(self.bn1(out))
        out = torch.nn.functional.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


def wideresnet28_10_cifar10(pretrained=True, device='cuda'):
    """
    WideResNet-28-10 for CIFAR-10 with pretrained weights.
    Uses custom WideResNet implementation with CIFAR-10 pretrained weights.

    Args:
        pretrained (bool): If True, download and load pretrained weights
        device (str): Device to load model on

    Returns:
        nn.Module: WideResNet-28-10 model
    """
    # Use torch hub to load wideresnet from pytorch-cifar-models
    if pretrained:
        try:
            print("Loading WideResNet-28-10 from pytorch-cifar-models via torch.hub...")
            model = torch.hub.load("chenyaofo/pytorch-cifar-models",
                                   "cifar10_wideresnet28_10",
                                   pretrained=True,
                                   trust_repo=True)
            print("✓ WideResNet-28-10 pretrained weights loaded successfully")
            return model.to(device)
        except Exception as e:
            print(f"⚠ Failed to load from torch.hub: {e}")
            print("  Trying direct weight download...")

    # Fallback: Create model and download weights directly
    print("Creating WideResNet-28-10 model...")
    model = WideResNet(depth=28, widen_factor=10, dropout_rate=0.0, num_classes=10)

    if pretrained:
        cache_dir = Path.home() / ".cache" / "cifar10_models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        weight_path = cache_dir / "cifar10_wideresnet28_10.pt"
        weight_url = "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/wideresnet/cifar10_wideresnet28_10-059f1f7c.pt"

        if not weight_path.exists():
            print(f"Downloading WideResNet weights to {weight_path}...")
            try:
                urllib.request.urlretrieve(weight_url, weight_path)
                print("✓ Download complete")
            except Exception as e:
                print(f"⚠ Failed to download weights: {e}")
                print("  Using randomly initialized weights")
                return model.to(device)

        try:
            print(f"Loading pretrained weights from {weight_path}...")
            state_dict = torch.load(weight_path, map_location=device, weights_only=False)
            model.load_state_dict(state_dict, strict=True)
            print("✓ WideResNet-28-10 pretrained weights loaded successfully")
        except Exception as e:
            print(f"⚠ Failed to load weights: {e}")
            print("  Using randomly initialized weights")

    return model.to(device)


def vgg16_bn_cifar10(pretrained=True, device='cuda'):
    """
    VGG-16 with Batch Normalization for CIFAR-10.

    Args:
        pretrained (bool): If True, download and load pretrained weights
        device (str): Device to load model on

    Returns:
        nn.Module: VGG-16-BN model
    """
    # Use torch hub to load vgg from pytorch-cifar-models
    if pretrained:
        try:
            print("Loading VGG-16-BN from pytorch-cifar-models...")
            model = torch.hub.load("chenyaofo/pytorch-cifar-models",
                                   "cifar10_vgg16_bn",
                                   pretrained=True,
                                   trust_repo=True)
            print("✓ VGG-16-BN pretrained weights loaded successfully")
            return model.to(device)
        except Exception as e:
            print(f"⚠ Failed to load pretrained VGG: {e}")
            print("  Falling back to random weights")
            # Fallback to basic VGG implementation
            from torchvision.models import vgg16_bn
            model = vgg16_bn(num_classes=10)
            return model.to(device)

    from torchvision.models import vgg16_bn
    model = vgg16_bn(num_classes=10)
    return model.to(device)


def mobilenetv2_cifar10(pretrained=True, device='cuda'):
    """
    MobileNetV2 x1.0 for CIFAR-10 with pretrained weights.

    MobileNetV2 uses depthwise separable convolutions and inverted residuals,
    making it highly efficient for mobile/edge deployment.

    Args:
        pretrained (bool): If True, download and load pretrained weights
        device (str): Device to load model on

    Returns:
        nn.Module: MobileNetV2 model
    """
    if pretrained:
        try:
            print("Loading MobileNetV2 x1.0 from pytorch-cifar-models via torch.hub...")
            model = torch.hub.load("chenyaofo/pytorch-cifar-models",
                                   "cifar10_mobilenetv2_x1_0",
                                   pretrained=True,
                                   trust_repo=True)
            print("✓ MobileNetV2 pretrained weights loaded successfully")
            return model.to(device)
        except Exception as e:
            print(f"⚠ Failed to load pretrained MobileNetV2: {e}")
            print("  Using randomly initialized weights")
            # Try loading without pretrained as fallback
            model = torch.hub.load("chenyaofo/pytorch-cifar-models",
                                   "cifar10_mobilenetv2_x1_0",
                                   pretrained=False,
                                   trust_repo=True)
            return model.to(device)
    else:
        model = torch.hub.load("chenyaofo/pytorch-cifar-models",
                               "cifar10_mobilenetv2_x1_0",
                               pretrained=False,
                               trust_repo=True)
        return model.to(device)


def get_cifar10_model(model_name='resnet20', pretrained=True, device='cuda'):
    """
    Get a CIFAR-10 model by name.

    All models use pretrained weights from pytorch-cifar-models (chenyaofo)
    trained on CIFAR-10 for fair comparison.

    Args:
        model_name (str): Model architecture
            - 'resnet20': ResNet-20 (~92% clean accuracy)
            - 'mobilenetv2': MobileNetV2 x1.0 (~94% clean accuracy, efficient)
            - 'vgg16': VGG-16 with BatchNorm (~93% clean accuracy)
        pretrained (bool): Load pretrained weights
        device (str): Device to load on

    Returns:
        nn.Module: Requested model
    """
    model_name = model_name.lower()

    if model_name in ['resnet20', 'resnet18']:
        return resnet18_cifar10(pretrained=pretrained, device=device)
    elif model_name in ['mobilenetv2', 'mobilenet']:
        return mobilenetv2_cifar10(pretrained=pretrained, device=device)
    elif model_name in ['vgg16', 'vgg16_bn']:
        return vgg16_bn_cifar10(pretrained=pretrained, device=device)
    else:
        raise ValueError(f"Model {model_name} not supported. Choose from: resnet20, mobilenetv2, vgg16")
