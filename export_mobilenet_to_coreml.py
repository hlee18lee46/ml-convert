import torch
import torchvision.models as models
import coremltools as ct

def main():
    # 1. Load model + weights
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.eval()

    # 2. Get ImageNet labels from the weights metadata
    labels = weights.meta["categories"]  # 1000 class names

    # 3. Trace model
    example_input = torch.rand(1, 3, 224, 224)
    traced_model = torch.jit.trace(model, example_input)
    traced_model.eval()

    # 4. Build classifier config
    classifier_config = ct.ClassifierConfig(class_labels=labels)

    # 5. Convert to CoreML NEURALNETWORK classifier
    mlmodel = ct.convert(
        traced_model,
        inputs=[
            ct.ImageType(
                name="input",             # input name
                shape=example_input.shape,
                scale=1.0 / 255.0,
                bias=[0.0, 0.0, 0.0],
            )
        ],
        classifier_config=classifier_config,
        convert_to="neuralnetwork",
    )

    # 6. Save
    mlmodel.save("MobileNetV3SmallClassifier.mlmodel")
    print("✅ Exported MobileNetV3SmallClassifier.mlmodel")

if __name__ == "__main__":
    main()