import torch
import torch.nn as nn
import re
from ldm.util import instantiate_from_config

TOKEN_REGEX = re.compile(r"(\b[a-zA-Z0-9_]+\b|\(|\))")


class SymbolicEngine(nn.Module):
    """
    Contains the learnable HDV dictionary and the logic for composing vectors
    from a DSL string.
    """

    def __init__(self, vocab_size, hdv_dim, word2idx):
        super().__init__()
        self.word2idx = word2idx
        self.unk_idx = word2idx.get("<UNK>", 0)
        self.hdv_dim = hdv_dim

        self.hdv_embedding = nn.Embedding(vocab_size, hdv_dim)
        self.hdv_embedding.weight.data.uniform_(-1, 1)
        self.hdv_embedding.weight.data = torch.sign(self.hdv_embedding.weight.data)

    def bind(self, hdv1, hdv2):
        return hdv1 * hdv2

    def bundle(self, hdvs):
        if not hdvs:
            return torch.zeros(self.hdv_dim, device=self.hdv_embedding.weight.device)
        return torch.sign(torch.sum(torch.stack(hdvs), dim=0))

    def get_atomic_hdv(self, token):
        token_idx = torch.tensor(
            self.word2idx.get(token, self.unk_idx), dtype=torch.long
        ).to(self.hdv_embedding.weight.device)
        return torch.sign(self.hdv_embedding(token_idx))

    def parse_and_compose(self, prompt_text: str) -> torch.Tensor:
        tokens = TOKEN_REGEX.findall(prompt_text)

        def parse_expr(token_list):
            if not token_list:
                return torch.zeros(
                    self.hdv_dim, device=self.hdv_embedding.weight.device
                )

            token = token_list.pop(0)

            if token.upper() == "BIND":
                token_list.pop(0)  # Consume '('
                role = parse_expr(token_list)
                val = parse_expr(token_list)
                token_list.pop(0)  # Consume ')'
                return self.bind(role, val)
            elif token.upper() == "BUNDLE":
                token_list.pop(0)  # Consume '('
                hdvs = []
                while token_list and token_list[0] != ")":
                    hdvs.append(parse_expr(token_list))
                if token_list:
                    token_list.pop(0)  # Consume ')'
                return self.bundle(hdvs)
            else:
                return self.get_atomic_hdv(token)

        return parse_expr(tokens)


class HDCProjector(nn.Module):
    """
    Projects the 1D clean_hdv into a 2D spatially-aware feature map.
    """

    def __init__(self, hdv_dim, output_channels, output_size):
        super().__init__()
        self.hdv_dim = hdv_dim
        self.output_channels = output_channels
        self.output_size = output_size

        self.projector = nn.Sequential(
            nn.Linear(hdv_dim, 256 * (output_size // 8) * (output_size // 8)),
            nn.ReLU(),
        )
        self.upsampler = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, output_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, hdv):
        B = hdv.shape[0]
        x = self.projector(hdv)
        x = x.view(B, 256, self.output_size // 8, self.output_size // 8)
        x = self.upsampler(x)
        return x
