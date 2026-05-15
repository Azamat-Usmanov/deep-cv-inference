import argparse

import numpy as np
import tritonclient.grpc as grpcclient


def make_image(batch_size: int, height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    image = rng.random((batch_size, height, width, 3), dtype=np.float32)
    image[..., 1] *= 0.25
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:8001")
    parser.add_argument("--model", default="image_stats")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    args = parser.parse_args()

    image = make_image(args.batch_size, args.height, args.width)
    client = grpcclient.InferenceServerClient(url=args.url)

    inputs = [grpcclient.InferInput("IMAGE", image.shape, "FP32")]
    inputs[0].set_data_from_numpy(image)
    outputs = [
        grpcclient.InferRequestedOutput("FEATURES"),
        grpcclient.InferRequestedOutput("CLASS_ID"),
    ]

    result = client.infer(args.model, inputs=inputs, outputs=outputs)
    print("FEATURES:")
    print(result.as_numpy("FEATURES"))
    print("CLASS_ID:")
    print(result.as_numpy("CLASS_ID"))


if __name__ == "__main__":
    main()
