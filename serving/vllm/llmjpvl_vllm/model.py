"""vLLM model + multimodal processor for LLM-jp-VL (``architectures: ["LLMjpVLModel"]``).

Mirrors llmjpvl/modeling_llmjpvl.py + llmjpvl/processing_llmjpvl.py:

- model: SigLIP2 vision tower (vLLM ``SiglipVisionModel``, GELU-tanh from the config,
  post-layernorm, pooling head dropped) -> pixel shuffle (downsample_ratio 0.5, ps v2)
  -> ``mlp1`` (LayerNorm, Linear, GELU, Linear) -> Llama LM (vLLM ``LlamaForCausalLM``).
  Based on vLLM's ``internvl.py`` / ``eagle2_5_vl.py`` (same InternVL-style design).
  The checkpoint's weight names load as-is: the submodules are named like the HF ones
  (``vision_backbone.vision_model.*``, ``mlp1.*``, ``language_model.{model,lm_head}.*``);
  q/k/v are fused by vLLM's SigLIP loader.
- processor: the HF tiling (``dynamic_preprocess``, vendored verbatim; the per-image tile
  cap comes from the text-token budget ``tokenizer.model_max_length - text_tokens``, as in
  ``LLMjpVLProcessor.__call__``), the checkpoint's own ``SiglipImageProcessor`` for the
  normalization, and ``<image>`` -> ``<|image_start|><|image_pad|> x (256 x tiles)<|image_end|>``.

  ``<image>`` is not a token of the llm-jp tokenizer (it encodes as ``▁<`` ``image`` ``>``,
  merged with its neighbours depending on the context), and the HF processor expands it
  on the TEXT, so the text after an image starts a new tokenizer segment (``▁Describe``,
  not ``Describe``). vLLM hands the processor already tokenized prompts, so ``apply()``
  re-tokenizes every run of ordinary tokens that contains ``<image>`` the way the HF
  processor does (split at ``<image>``, encode each piece on its own, put
  ``<|image_start|><|image_end|>`` in between); the prompt replacement then expands that
  marker. The prompt token ids are identical to the HF processor's input_ids.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from functools import cached_property
from typing import Annotated, Literal, TypeAlias

import torch
import torch.nn as nn
from PIL import Image
from transformers import BatchFeature

from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.siglip import SiglipVisionModel
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import (
    ImageEmbeddingItems,
    ImageProcessorItems,
    ImageSize,
    MultiModalDataItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    ProcessorInputs,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
    TimingContext,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.processor import cached_image_processor_from_config
from vllm.utils.tensor_schema import TensorSchema, TensorShape

logger = init_logger(__name__)

IMAGE_PLACEHOLDER = "<image>"
IMG_START = "<|image_start|>"
IMG_END = "<|image_end|>"
IMG_CONTEXT = "<|image_pad|>"

# hf_processor_mm_kwargs key set by get_dummy_inputs (memory profiling): tile every dummy
# image with the full max_dynamic_patch instead of the text-token budget.
_NO_BUDGET_KEY = "llmjpvl_no_tile_budget"


# --- vendored from llmjpvl/processing_llmjpvl.py (identical tiling) --------------------
def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _target_ratios(min_num, max_num):
    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    return sorted(target_ratios, key=lambda x: x[0] * x[1])


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=512, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = _target_ratios(min_num, max_num)
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def num_tiles(width, height, *, min_num, max_num, image_size, use_thumbnail):
    """Number of tiles dynamic_preprocess returns for a width x height image."""
    ratio = find_closest_aspect_ratio(
        width / height, _target_ratios(min_num, max_num), width, height, image_size
    )
    blocks = ratio[0] * ratio[1]
    return blocks + 1 if use_thumbnail and blocks != 1 else blocks


# --- processing --------------------------------------------------------------------------
class LLMjpVLImagePixelInputs(TensorSchema):
    """Dimensions:
    - bn: Batch size * number of images
    - bnp: Batch size * number of images * tiles per image
    - h, w: tile height / width
    """

    type: Literal["pixel_values"]
    pixel_values_flat: Annotated[torch.Tensor, TensorShape("bnp", 3, "h", "w")]
    num_patches: Annotated[torch.Tensor, TensorShape("bn")]


class LLMjpVLImageEmbeddingInputs(TensorSchema):
    """Dimensions:
    - n: Number of images
    - f: Total image feature size
    - h: Hidden size of the language model
    """

    type: Literal["image_embeds"]
    data: Annotated[torch.Tensor | list[torch.Tensor], TensorShape("n", "f", "h")]


LLMjpVLImageInputs: TypeAlias = LLMjpVLImagePixelInputs | LLMjpVLImageEmbeddingInputs


class LLMjpVLProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    @property
    def image_size(self) -> int:
        cfg = self.get_hf_config()
        return int(getattr(cfg, "force_image_size", None) or cfg.vision_config.image_size)

    @property
    def num_image_token(self) -> int:
        cfg = self.get_hf_config()
        return int((self.image_size // cfg.vision_config.patch_size) ** 2 * cfg.downsample_ratio**2)

    def tiling_options(self, mm_kwargs: Mapping[str, object] | None = None) -> dict:
        cfg = self.get_hf_config()
        merged = self.ctx.get_merged_mm_kwargs(mm_kwargs or {})
        return dict(
            min_num=int(merged.get("min_dynamic_patch", getattr(cfg, "min_dynamic_patch", 1))),
            max_num=int(merged.get("max_dynamic_patch", getattr(cfg, "max_dynamic_patch", 12))),
            image_size=self.image_size,
            use_thumbnail=bool(getattr(cfg, "use_thumbnail", True)),
        )

    @cached_property
    def image_processor(self):
        """The checkpoint's own image processor (SiglipImageProcessor: rescale + normalize)."""
        return cached_image_processor_from_config(self.ctx.model_config)

    @cached_property
    def token_ids(self) -> dict[str, int]:
        tok = self.get_tokenizer()
        ids = {t: tok.convert_tokens_to_ids(t) for t in (IMG_START, IMG_END, IMG_CONTEXT)}
        unk = getattr(tok, "unk_token_id", None)
        assert all(isinstance(i, int) and i >= 0 and i != unk for i in ids.values()), ids
        return ids

    @cached_property
    def added_token_ids(self) -> frozenset[int]:
        """Ids of the tokenizer's added tokens: the HF tokenizer splits the text at them and
        normalizes (prefixes with ``▁``) every segment in between on its own."""
        return frozenset(self.get_tokenizer().get_added_vocab().values())

    @cached_property
    def budget_len(self) -> int:
        """Token budget of the HF processor's tile cap: tokenizer.model_max_length (4096 for
        llm-jp-4-vl-9b, 65536 for llm-jp-4.1-vl-9b-*), else the model's max_model_len."""
        mml = getattr(self.get_tokenizer(), "model_max_length", None)
        if isinstance(mml, int) and 0 < mml < 10**8:
            return mml
        return int(self.ctx.model_config.max_model_len)

    def get_num_image_tokens(self, *, image_width: int, image_height: int, max_num: int | None = None) -> int:
        opts = self.tiling_options()
        if max_num is not None:
            opts["max_num"] = max_num
        return num_tiles(image_width, image_height, **opts) * self.num_image_token

    def get_image_size_with_most_features(self) -> ImageSize:
        opts = self.tiling_options()
        best, best_size = -1, None
        for wr, hr in _target_ratios(opts["min_num"], opts["max_num"]):
            w, h = opts["image_size"] * wr, opts["image_size"] * hr
            n = self.get_num_image_tokens(image_width=w, image_height=h)
            if n > best:
                best, best_size = n, ImageSize(width=w, height=h)
        return best_size

    def get_max_image_tokens(self) -> int:
        size = self.get_image_size_with_most_features()
        return self.get_num_image_tokens(image_width=size.width, image_height=size.height)


class LLMjpVLDummyInputsBuilder(BaseDummyInputsBuilder[LLMjpVLProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return IMAGE_PLACEHOLDER * mm_counts.get("image", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        size = self.info.get_image_size_with_most_features()
        return {
            "image": self._get_dummy_images(
                width=size.width,
                height=size.height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            )
        }


class LLMjpVLMultiModalProcessor(BaseMultiModalProcessor[LLMjpVLProcessingInfo]):
    # ---- prompt: HF-equivalent tokenization around <image> -------------------------------
    def _rewrite_prompt(self, prompt: list[int]) -> tuple[list[int], int]:
        """Return (prompt with every <image> as [<|image_start|>, <|image_end|>], number of
        text tokens of the HF tile budget = len(encode(text.replace("<image>", ""))))."""
        tok = self.info.get_tokenizer()
        added = self.info.added_token_ids
        start, end = self.info.token_ids[IMG_START], self.info.token_ids[IMG_END]
        out: list[int] = []
        n_text = 0
        run: list[int] = []

        def flush():
            nonlocal n_text
            if not run:
                return
            text = tok.decode(run, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if IMAGE_PLACEHOLDER not in text:
                out.extend(run)
                n_text += len(run)
            else:
                pieces = text.split(IMAGE_PLACEHOLDER)
                for i, piece in enumerate(pieces):
                    if i:
                        out.extend((start, end))
                    if piece:
                        out.extend(tok.encode(piece, add_special_tokens=False))
                rest = "".join(pieces)
                if rest:
                    n_text += len(tok.encode(rest, add_special_tokens=False))
            run.clear()

        for t in prompt:
            if t in added:
                flush()
                out.append(t)
                n_text += 1
            else:
                run.append(t)
        flush()
        return out, n_text

    def get_dummy_inputs(self, seq_len, mm_counts, mm_options) -> ProcessorInputs:
        inputs = super().get_dummy_inputs(seq_len, mm_counts, mm_options)
        return replace(
            inputs, hf_processor_mm_kwargs={**inputs.hf_processor_mm_kwargs, _NO_BUDGET_KEY: True}
        )

    def apply(self, inputs: ProcessorInputs, timing_ctx: TimingContext):
        prompt, n_text = self._rewrite_prompt(list(inputs.prompt))
        mm_kwargs = dict(inputs.hf_processor_mm_kwargs)
        no_budget = bool(mm_kwargs.pop(_NO_BUDGET_KEY, False))
        num_images = inputs.mm_data_items.get_all_counts().get("image", 0)
        if num_images:
            # LLMjpVLProcessor.__call__: tiles per image capped by the text-token budget.
            # The effective cap goes into the processor kwargs, so it is part of the
            # multimodal hash (processor / encoder cache keys).
            max_num = self.info.tiling_options(mm_kwargs)["max_num"]
            if not no_budget:
                cap = ((self.info.budget_len - n_text) // num_images - 2) // self.info.num_image_token - 1
                max_num = max(1, min(max_num, cap))
            mm_kwargs["max_dynamic_patch"] = max_num
        return super().apply(replace(inputs, prompt=prompt, hf_processor_mm_kwargs=mm_kwargs), timing_ctx)

    # ---- images -------------------------------------------------------------------------
    def _call_hf_processor(self, hf_data: Mapping[str, object], hf_kwargs: Mapping[str, object]) -> BatchFeature:
        images = hf_data.get("images") or []
        if not isinstance(images, list):
            images = [images]
        opts = self.info.tiling_options(hf_kwargs)
        pv_list, nums = [], []
        for image in images:
            if not isinstance(image, Image.Image):
                raise ValueError(f"LLMjpVL: unsupported image type {type(image)}")
            tiles = dynamic_preprocess(image.convert("RGB"), **opts)
            pv = self.info.image_processor(images=tiles, return_tensors="pt")["pixel_values"]
            pv_list.append(pv)
            nums.append(pv.shape[0])
        size = self.info.image_size
        return BatchFeature(
            {
                "pixel_values_flat": torch.cat(pv_list) if pv_list else torch.empty(0, 3, size, size),
                "image_num_patches": torch.tensor(nums, dtype=torch.long),
            }
        )

    def _get_mm_fields_config(
        self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        image_num_patches = hf_inputs.get("image_num_patches", torch.empty(0))
        return dict(
            pixel_values_flat=MultiModalFieldConfig.flat_from_sizes("image", image_num_patches),
            image_num_patches=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
            image_embeds=MultiModalFieldConfig.batched("image"),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        ids = self.info.token_ids
        start, end, pad = ids[IMG_START], ids[IMG_END], ids[IMG_CONTEXT]
        out = out_mm_kwargs.get_data()
        nums = out["image_num_patches"].tolist() if "image_num_patches" in out else []

        def replacement(item_idx: int):
            images = mm_items.get_items("image", (ImageEmbeddingItems, ImageProcessorItems))
            if isinstance(images, ImageEmbeddingItems):
                n = images.get_feature_size(item_idx)
            else:
                n = int(nums[item_idx]) * self.info.num_image_token
            return PromptUpdateDetails.select_token_id([start] + [pad] * n + [end], pad)

        return [PromptReplacement(modality="image", target=[start, end], replacement=replacement)]


# --- model -------------------------------------------------------------------------------
@MULTIMODAL_REGISTRY.register_processor(
    LLMjpVLMultiModalProcessor,
    info=LLMjpVLProcessingInfo,
    dummy_inputs=LLMjpVLDummyInputsBuilder,
)
class LLMjpVLForConditionalGeneration(nn.Module, SupportsMultiModal, SupportsPP):
    supports_encoder_tp_data = True

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_PLACEHOLDER
        raise ValueError("Only image modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        self.config = config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"

        image_size = getattr(config, "force_image_size", None) or config.vision_config.image_size
        self.image_size = image_size
        self.downsample_ratio = config.downsample_ratio
        self.num_image_token = int((image_size // config.vision_config.patch_size) ** 2 * self.downsample_ratio**2)
        if getattr(config, "select_layer", -1) != -1:
            raise NotImplementedError("LLMjpVL vLLM port supports select_layer == -1 only")
        if getattr(config, "ps_version", "v2") != "v2":
            raise NotImplementedError("LLMjpVL vLLM port supports ps_version v2 only")
        llm_arch = config.text_config.architectures[0]
        if llm_arch != "LlamaForCausalLM":
            logger.warning("LLMjpVL vLLM port was verified with LlamaForCausalLM only (got %s)", llm_arch)

        with self._mark_tower_model(vllm_config, "image"):
            # HF: SiglipVisionModel(...).last_hidden_state = post-layernormed last layer,
            # no pooling head. Activation from the config (gelu_pytorch_tanh).
            self.vision_backbone = SiglipVisionModel(
                config.vision_config,
                quant_config=quant_config,
                require_post_norm=True,
                use_head=False,
                prefix=maybe_prefix(prefix, "vision_backbone"),
            )
            vit_hidden = config.vision_config.hidden_size * int(1 / self.downsample_ratio) ** 2
            llm_hidden = config.text_config.hidden_size
            self.mlp1 = nn.Sequential(
                nn.LayerNorm(vit_hidden),
                nn.Linear(vit_hidden, llm_hidden),
                nn.GELU(),
                nn.Linear(llm_hidden, llm_hidden),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    # ---- vision ---------------------------------------------------------------------------
    @staticmethod
    def pixel_shuffle(x: torch.Tensor, scale_factor: float = 0.5) -> torch.Tensor:
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(n, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor * scale_factor)))
        x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """(tiles, 3, H, W) -> (tiles, num_image_token, llm_hidden)"""
        vit_embeds = self.vision_backbone(pixel_values=pixel_values)
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        return self.mlp1(vit_embeds)

    def _parse_and_validate_image_input(self, **kwargs: object) -> LLMjpVLImageInputs | None:
        pixel_values_flat = kwargs.pop("pixel_values_flat", None)
        image_num_patches = kwargs.pop("image_num_patches", None)
        image_embeds = kwargs.pop("image_embeds", None)
        if pixel_values_flat is None and image_embeds is None:
            return None
        if image_embeds is not None:
            return LLMjpVLImageEmbeddingInputs(type="image_embeds", data=image_embeds)
        return LLMjpVLImagePixelInputs(
            type="pixel_values",
            pixel_values_flat=pixel_values_flat,
            num_patches=image_num_patches,
            resolve_bindings={"h": self.image_size, "w": self.image_size},
        )

    def _process_image_input(self, image_input: LLMjpVLImageInputs) -> tuple[torch.Tensor, ...]:
        if image_input["type"] == "image_embeds":
            return image_input["data"]
        image_embeds = self.extract_feature(image_input["pixel_values_flat"])
        hidden = self.config.text_config.hidden_size
        num_patches = image_input["num_patches"]
        if len(num_patches) == 1:
            return (image_embeds.view(-1, hidden),)
        feature_size = image_embeds.shape[1]
        image_embeds = image_embeds.view(-1, hidden)
        return image_embeds.split([int(n) * feature_size for n in num_patches])

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return []
        return tuple(self._process_image_input(image_input))

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if multimodal_embeddings is None or is_multimodal is None:
            return super().embed_input_ids(input_ids)
        return super().embed_input_ids(
            input_ids, multimodal_embeddings=multimodal_embeddings, is_multimodal=is_multimodal
        )

    # ---- LM -------------------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # vision_backbone.vision_model.head.* (SigLIP pooling head) is dropped by vLLM's
        # SigLIP loader (use_head=False); everything else maps 1:1.
        return AutoWeightsLoader(self).load_weights(weights)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="mlp1",
            tower_model="vision_backbone",
        )
