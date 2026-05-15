import argparse

import numpy as np
import tritonclient.http as httpclient


def make_image(batch_size: int, height: int, width: int) -> np.ndarray:
    image = np.zeros((batch_size, height, width, 3), dtype=np.float32)
    image[..., 0] = 0.75
    image[..., 1] = np.linspace(0.0, 1.0, width, dtype=np.float32)
    image[..., 2] = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("--model", default="image_stats")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    args = parser.parse_args()

    image = make_image(args.batch_size, args.height, args.width)
    client = httpclient.InferenceServerClient(url=args.url)

    inputs = [httpclient.InferInput("IMAGE", image.shape, "FP32")]
    inputs[0].set_data_from_numpy(image)
    outputs = [
        httpclient.InferRequestedOutput("FEATURES"),
        httpclient.InferRequestedOutput("CLASS_ID"),
    ]

    result = client.infer(args.model, inputs=inputs, outputs=outputs)
    print("FEATURES:")
    print(result.as_numpy("FEATURES"))
    print("CLASS_ID:")
    print(result.as_numpy("CLASS_ID"))


if __name__ == "__main__":
    main()
