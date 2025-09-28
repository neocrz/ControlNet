from share import *
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from hdc_dataset import MyDataset, build_vocabulary_from_dataset
from cldm.logger import ImageLogger
from cldm.model import create_model, load_state_dict
from ldm.util import instantiate_from_config
import re

# --- Configs ---
dataset_path = "./training/images_dataset"
resume_path = "./models/v1-5-pruned.ckpt"
batch_size = 4
logger_freq = 300
learning_rate = 1e-5
sd_locked = True
only_mid_control = False

# --- 1. Build Vocabulary from your dataset ---
print("Scanning dataset to build vocabulary...")
vocab, image_files = build_vocabulary_from_dataset(dataset_path)
word2idx = {word: i for i, word in enumerate(vocab)}
print(f"Vocabulary size: {len(vocab)}")

# --- 2. Create Model ---
print("Creating HDC-ControlNet model...")
model = create_model("./models/cldm_hdc.yaml").cpu()

# --- 3. Dynamically configure and instantiate the Symbolic Engine ---
# Inject the vocabulary created from the dataset into the model's config
model.model.symbolic_engine_config.params["vocab_size"] = len(vocab)
model.model.symbolic_engine_config.params["word2idx"] = word2idx

# instantiating the symbolic engine with the correct parameters
model.symbolic_engine = instantiate_from_config(model.model.symbolic_engine_config)
print("Symbolic Engine instantiated with dynamic vocabulary.")

# --- 4. Load weights ---
# Load the standard SD weights. `strict=False` is important because our model
# has new modules (ControlNet, SymbolicEngine) that are not in the SD checkpoint.
model.load_state_dict(load_state_dict(resume_path, location="cpu"), strict=False)
model.learning_rate = learning_rate
model.sd_locked = sd_locked
model.only_mid_control = only_mid_control
print("Stable Diffusion weights loaded.")

# --- 5. Setup Dataset and Dataloader ---
dataset = MyDataset(root_dir=dataset_path, image_files=image_files, vocab=vocab)
dataloader = DataLoader(dataset, num_workers=0, batch_size=batch_size, shuffle=True)
logger = ImageLogger(batch_frequency=logger_freq)
trainer = pl.Trainer(gpus=1, precision=32, callbacks=[logger])

# --- 6. Train! ---
print("Starting training...")
trainer.fit(model, dataloader)
