"""Download all models used by MyTravelHelper into the local Hugging Face cache."""
from huggingface_hub import snapshot_download

from travel_nlp.config import ALL_MODELS

# Only PyTorch weights are needed; skip TensorFlow/Flax/ONNX copies.
SKIP = ["*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite", "tf_*", "flax_*", "rust_*", "onnx/*"]

if __name__ == "__main__":
    for task, name in ALL_MODELS.items():
        print(f"Downloading {name} ({task}) ...")
        print("  ->", snapshot_download(name, ignore_patterns=SKIP))
    print("Done.")
