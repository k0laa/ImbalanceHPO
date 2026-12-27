"""U-Net + ResNet34 baseline modeli."""

from __future__ import annotations

from torch import nn


def build_unet_resnet34(pretrained: bool = True) -> nn.Module:
    """Dört bağımsız logit kanalı üreten baseline modeli kur."""
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=4,
        activation=None,
    )


def build_model(architecture: str, pretrained: bool = True) -> nn.Module:
    """Kontrollü mimari karşılaştırması için dört kanallı model kur."""
    if architecture == "unet_resnet34":
        return build_unet_resnet34(pretrained)
    if architecture == "unetplusplus_resnet34":
        import segmentation_models_pytorch as smp

        return smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=4,
            activation=None,
        )
    if architecture == "fpn_resnet34":
        import segmentation_models_pytorch as smp

        return smp.FPN(
            encoder_name="resnet34",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=4,
            activation=None,
        )
    if architecture in {"deeplabv3plus_resnet34", "linknet_resnet34"}:
        import segmentation_models_pytorch as smp

        decoder = smp.DeepLabV3Plus if architecture == "deeplabv3plus_resnet34" else smp.Linknet
        return decoder(
            encoder_name="resnet34",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=4,
            activation=None,
        )
    raise ValueError(f"Bilinmeyen mimari: {architecture}")
