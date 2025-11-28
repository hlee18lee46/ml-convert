import torch
import torchvision.models as models
import coremltools as ct

def main():
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.eval()

    example_input = torch.rand(1, 3, 224, 224)

    traced_model = torch.jit.trace(model, example_input)
    traced_model.eval()

    mlmodel = ct.convert(
        traced_model,
        inputs=[
            ct.ImageType(
                name="input",
                shape=example_input.shape,
                scale=1.0 / 255.0,
                bias=[0.0, 0.0, 0.0],
            )
        ],
        convert_to="mlprogram",  # keep this
    )

    # 👇 change extension here
    mlmodel.save("MobileNetV3Small.mlpackage")
    print("✅ Exported MobileNetV3Small.mlpackage")

if __name__ == "__main__":
    main()