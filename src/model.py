
import segmentation_models_pytorch as smp


def create_model(num_classes=31):
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes,
        activation=None
    )

    return model


if __name__ == "__main__":
    model = create_model()

    print("Model: U-Net")
    print("Encoder: ResNet34")
    print("Classes:", model.segmentation_head[0].out_channels)
