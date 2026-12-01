"""LLaVA-OneVision 4.51.3 with recurrent Qwen2 tail and recurrent action head."""
import math
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
MODEL_REVISION = "74dd0bf867a4cda7950c17663794267c60cf4b40"


@dataclass
class Config:
    model_id: str = MODEL_ID
    revision: str = MODEL_REVISION
    vlm_layers: int = 2
    rank: int = 16
    width: int = 256
    chunk: int = 8
    tiny: bool = False
    state_dim: int = 14
    action_dim: int = 14


class LoRA(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(torch.empty(rank, base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.scale = 2.0

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.down.to(x.dtype)),
                                       self.up.to(x.dtype)) * self.scale


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


class Policy(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration, Qwen2Config
        from transformers.models.qwen2.modeling_qwen2 import Qwen2Model

        self.cfg = cfg
        if cfg.tiny:
            config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=3, num_attention_heads=4,
                                 num_key_value_heads=2, max_position_embeddings=64,
                                 sliding_window=None)
            config._attn_implementation = "sdpa"
            decoder = Qwen2Model(config).requires_grad_(False)
            self.tiny_pixels = nn.Linear(3, 32).requires_grad_(False)
        else:
            checkpoint = LlavaOnevisionForConditionalGeneration.from_pretrained(
                cfg.model_id, revision=cfg.revision, attn_implementation="sdpa",
                torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
            if cfg.revision == "main" and checkpoint.config._commit_hash:
                cfg.revision = checkpoint.config._commit_hash
            checkpoint.requires_grad_(False)
            self.processor = AutoProcessor.from_pretrained(
                cfg.model_id, revision=cfg.revision, use_fast=False)
            self.processor.tokenizer.padding_side = "right"
            decoder = checkpoint.language_model.model
            self.vision = checkpoint.vision_tower.eval()
            self.projector = checkpoint.multi_modal_projector
            self.image_newline = checkpoint.image_newline
            self.vision_config = checkpoint.config
            # Keep the native feature packing methods without registering the full LM twice.
            self.get_image_features = checkpoint.get_image_features
            self.pack_image_features = checkpoint.pack_image_features
            checkpoint.language_model = None

        if not 0 < cfg.vlm_layers < len(decoder.layers):
            raise ValueError("vlm_layers must leave at least one frozen prefix layer")
        self.recurrent = nn.ModuleList(decoder.layers[-cfg.vlm_layers:])
        decoder.layers = nn.ModuleList(decoder.layers[:-cfg.vlm_layers])
        self.decoder = decoder
        self.decoder.eval()
        for layer in self.recurrent:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, name, LoRA(getattr(layer.self_attn, name), cfg.rank))

        width = cfg.width
        self.context = nn.Linear(decoder.config.hidden_size, width)
        self.state = nn.Linear(cfg.state_dim, width) if cfg.state_dim else None
        self.queries = nn.Parameter(torch.randn(cfg.chunk, width) * 0.02)
        self.action_block = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, cfg.action_dim))
        self.to(device)

    @torch.no_grad()
    def prefix(self, images, instructions):
        device = self.queries.device
        if self.cfg.tiny:
            vision = torch.as_tensor(np.stack(images), device=device).float()
            vision = self.tiny_pixels(vision.mean(dim=(1, 2)) / 255).unsqueeze(1)
            ids = [[1, *(2 + b % 30 for b in text.encode()[:24]), 1] for text in instructions]
            length = max(map(len, ids))
            mask = torch.tensor([[1] * len(row) + [0] * (length - len(row)) for row in ids],
                                device=device)
            ids = torch.tensor([row + [0] * (length - len(row)) for row in ids], device=device)
            h = self.decoder.embed_tokens(ids)
            h[:, :1] = vision
        else:
            from PIL import Image
            prompts = [self.processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"},
                  {"type": "text", "text": text}]}], add_generation_prompt=True)
                for text in instructions]
            batch = self.processor(text=prompts, images=[Image.fromarray(im) for im in images],
                                   padding=True, return_tensors="pt")
            ids = batch.input_ids.to(device)
            mask = batch.attention_mask.to(device)
            cfg = self.vision_config
            features = self.get_image_features(
                batch.pixel_values.to(device=device, dtype=self.image_newline.dtype),
                batch.image_sizes, cfg.vision_feature_layer, cfg.vision_feature_select_strategy)
            features, sizes = self.pack_image_features(
                features, batch.image_sizes, self.image_newline, cfg.vision_aspect_ratio)
            image_tokens = ids == cfg.image_token_index
            if not torch.equal(image_tokens.sum(1), sizes):
                raise ValueError("OneVision processor and packed image token counts disagree")
            h = self.decoder.embed_tokens(ids)
            h[image_tokens] = features.to(h.dtype)
        positions = torch.arange(h.shape[1], device=device)
        kwargs = dict(attention_mask=self.decoder._update_causal_mask(mask, h, positions, None),
                      position_ids=positions[None], cache_position=positions,
                      position_embeddings=self.decoder.rotary_emb(h, positions[None]),
                      use_cache=False)
        for layer in self.decoder.layers:
            h = layer(h, **kwargs)[0]
        return h, kwargs, mask.sum(1) - 1

    def forward(self, images, instructions, state, vlm_depths, action_depths):
        if not vlm_depths or not action_depths or min(*vlm_depths, *action_depths) < 1:
            raise ValueError("Both loop budgets must be positive")
        h, kwargs, last = self.prefix(images, instructions)
        row = torch.arange(len(images), device=h.device)
        proprio = self.state(state) if self.state is not None else 0
        outputs = {}
        for v in range(1, max(vlm_depths) + 1):
            for layer in self.recurrent:
                h = layer(h, **kwargs)[0]
            if v in vlm_depths:
                condition = self.context(self.decoder.norm(h[row, last])) + proprio
                tokens = torch.cat([condition[:, None],
                                    condition[:, None] + self.queries[None]], dim=1)
                for a in range(1, max(action_depths) + 1):
                    for layer in self.action_block:
                        tokens = layer(tokens)
                    if a in action_depths:
                        outputs[v, a] = self.readout(tokens[:, 1:])
        return outputs


def masked_loss(prediction, target, mask):
    element = F.smooth_l1_loss(prediction.float(), target, reduction="none")
    return (element * mask[..., None]).sum() / (mask.sum() * target.shape[-1])


def trainable_state(model):
    return {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, weights):
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if weights.keys() != expected:
        raise ValueError("Checkpoint trainable keys do not match the model")
    model.load_state_dict(weights, strict=False)
