import os
import re
import cv2
import numpy as np
from torch.utils.data import Dataset

POS_TAGS = (
    [f"pos_x_{i}" for i in range(10)]
    + [f"pos_y_{i}" for i in range(10)]
    + [f"size_w_{i}" for i in range(10)]
    + [f"size_h_{i}" for i in range(10)]
)
IDIOMATIC_TAGS = []
COMPOSITIONAL_EXCEPTIONS = set(POS_TAGS + IDIOMATIC_TAGS)
STOP_WORDS = {}
TOKEN_REGEX = re.compile(r"(\b[a-zA-Z0-9_]+\b)")


def build_vocabulary_from_dataset(root_dir):
    """Scans the dataset directory to build a vocabulary and list of image files."""
    print("Building compositional vocabulary from dataset labels...")
    all_symbols = set()
    image_files = []
    for filename in os.listdir(root_dir):
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            label_filename = filename + "_hdv.txt"
            label_filepath = os.path.join(root_dir, label_filename)
            if os.path.exists(label_filepath):
                image_files.append(filename)
                with open(label_filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                    symbols_in_file = TOKEN_REGEX.findall(content)
                    for symbol in symbols_in_file:
                        if "_" in symbol and symbol not in COMPOSITIONAL_EXCEPTIONS:
                            parts = [
                                p for p in symbol.split("_") if p not in STOP_WORDS
                            ]
                            all_symbols.update(parts)
                        else:
                            all_symbols.add(symbol)

    keywords = {"BUNDLE", "BIND"}
    all_symbols.add("<UNK>")
    all_symbols = sorted(list(all_symbols - keywords))

    if not image_files:
        raise ValueError("No valid image/label pairs found.")

    print(
        f"Found {len(image_files)} images and {len(all_symbols)} unique vocabulary concepts."
    )
    return all_symbols, image_files


class MyDataset(Dataset):
    def __init__(self, root_dir, image_files, vocab):
        self.root_dir = root_dir
        self.image_files = image_files
        self.vocabulary = vocab

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_filename = self.image_files[idx]
        img_path = os.path.join(self.root_dir, img_filename)
        label_path = img_path + "_hdv.txt"

        # Load target image
        target = cv2.imread(img_path)
        target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
        target = (target.astype(np.float32) / 127.5) - 1.0

        # Load DSL prompt string
        with open(label_path, "r", encoding="utf-8") as f:
            dsl_prompt = f.read().strip()

        return dict(jpg=target, txt=dsl_prompt)
