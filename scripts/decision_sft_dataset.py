"""veRL data adapter for saved decisions with optional image evidence."""
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset


class DecisionSFTDataset(Dataset):
    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        paths = [parquet_files] if isinstance(parquet_files, (str, Path)) else list(parquet_files)
        rows = []
        for path in paths:
            parquet = pq.ParquetFile(path)
            columns = ["messages"]
            if "image_path" in parquet.schema_arrow.names:
                columns.append("image_path")
            rows.extend(parquet.read(columns=columns).to_pylist())
        if max_samples > 0:
            rows = rows[:max_samples]
        if not rows or tokenizer.eos_token_id is None or config.pad_mode != "no_padding":
            raise ValueError("The fixed-evidence dataset requires nonempty rows, EOS and no_padding collation")
        self.samples = []
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = config.max_length
        self.with_vision = any(row.get("image_path") for row in rows)
        if self.with_vision and processor is None:
            raise ValueError("Image evidence requires a vision processor")
        for row in rows:
            messages = row["messages"]
            if [m["role"] for m in messages] != ["user", "assistant"]:
                raise ValueError("Expected a visible decision prompt followed by a teacher response")
            prefix = tokenizer.apply_chat_template(
                messages[:1], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
            )
            answer = tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
            if not answer or len(prefix) + len(answer) + 1 > config.max_length:
                raise ValueError("Teacher answer or context budget is invalid")
            self.samples.append((prefix, [*answer, tokenizer.eos_token_id], messages[0], row.get("image_path")))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        prefix, answer, user, image_path = self.samples[index]
        # Keep the exact inference prefix, including the empty thinking block;
        # supervise only the answer and its EOS.
        vision = {}
        if image_path:
            from workflow_posttrain import load_image

            content = [{"type": "image", "image": load_image(image_path)},
                       {"type": "text", "text": user["content"]}]
            encoded = self.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True,
                return_tensors="pt",
            )
            prefix = encoded["input_ids"][0].tolist()
            vision = {key: encoded[key] for key in ("pixel_values", "image_grid_thw")}
        if len(prefix) + len(answer) > self.max_length:
            raise ValueError("Expanded evidence exceeds the context budget")
        ids = torch.tensor(prefix + answer, dtype=torch.long)
        positions = torch.arange(ids.numel(), dtype=torch.long)
        sample = dict(input_ids=ids, position_ids=positions,
                      loss_mask=torch.tensor([0] * len(prefix) + [1] * len(answer), dtype=torch.long))
        if self.with_vision:
            from verl.models.transformers.qwen3_vl import get_rope_index

            visual_positions = positions.expand(3, -1)
            if image_path:
                visual_positions = get_rope_index(self.processor, input_ids=ids,
                                                  image_grid_thw=vision["image_grid_thw"])
            sample["position_ids"] = torch.cat((positions.unsqueeze(0), visual_positions))
            sample["multi_modal_inputs"] = vision
        return sample
