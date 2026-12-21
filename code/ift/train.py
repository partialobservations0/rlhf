
import torch
from torch.utils.data import Dataset
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

device = 'cpu'
model = "allenai/OLMo-2-0425-1B"
chat_template_source = "allenai/OLMo-2-0425-1B-SFT"
bf16 = True
dtype = torch.bfloat16 if bf16 else torch.float32
attn_implementation = "sdpa"
dataset_name = "HuggingFaceH4/no_robots"
raw_dataset = load_dataset(dataset_name, split="train")
max_length = 512
IGNORE_INDEX = -100


def get_tokenizer(model_name: str = model) -> PreTrainedTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if tokenizer.chat_template is None:
        temp = AutoTokenizer.from_pretrained(chat_template_source, trust_remote_code=False)
        tokenizer.chat_template = temp.chat_template

    return tokenizer

tokenizer = get_tokenizer()

def get_model(model_name: str = model) -> AutoModelForCausalLM:
    model = AutoModelForCausalLM.from_pretrained(model_name,
                                                 torch_dtype=dtype,
                                                 attn_implementation=attn_implementation)
    return model

model = get_model()

def get_dataset(batch):

    # first filter all messages that do not have a final answer from the assistant
    conversations = [messages for messages in batch["messages"]
                     if messages and messages[-1]["role"] == "assistant"]

    if not conversations:
        return {"input_ids": [], "labels": []}

    prompt_ids_batches = tokenizer.apply_chat_template([messages[:-1]for messages in conversations],
                                                       tokenize=True,
                                                       add_generated_prompt=True,
                                                       return_dict=False,
                                                       truncate=True,
                                                       max_length=max_length)

    full_ids_batches = tokenizer.apply_chat_template([messages for messages in conversations],
                                                     tokenize=True,
                                                     add_generated_prompt=False,
                                                     return_dict=False,
                                                     truncate=True,
                                                     max_length=max_length)

    input_ids, labels = [], []
    for prompt_ids, full_ids in zip(prompt_ids_batches, full_ids_batches, strict=True):
        len_prompt = min(len(prompt_ids), len(full_ids))
        if len(full_ids) <= len_prompt:
            continue
        input_ids.append(prompt_ids)
        labels.append([IGNORE_INDEX] * len_prompt + full_ids[len_prompt:])
        
    return {"input_ids": input_ids, "labels": labels}


class SFTDataset(Dataset):

    def __init__(self, encoded):
        self.encoded = encoded

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, idx):
        return self.encoded[idx]
    
@dataclass
class SFTBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor

    def to(self, device):
        return SFTBatch(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            labels=self.labels.to(device)
        )

def _collate(examples: list[dict{str, torch.Tensor}], pad_token_id: int):
    
    max_len = max([i.size(0) for i in input_ids])
    input_ids, atention_mask, labels = [], [], []

    for example in examples:
        id, label = example["input_ids"], example["labels"]
        len_ex = example["input_ids"].size(0)
        pad_len = max_len - len_ex

        # pad input_ids 
        pads = torch.full((pad_len,), pad_token_id, dtype=torch.long)
        input_ids.append(torch.cat([id, pads]))

        # attention mask
        mask_pad = torch.zeros((pad_len,), dtype=torch.long)
        mask = torch.cat([torch.ones((id.size(0),)), mask_pad])
        attention_mask.append(mask)

        # pad labels 
        label_pad = torch.full((pad_len,), IGNORE_INDEX, dtype=torch.long)
        ilabel = torch.cat([label, label_pad])
        labels.append(ilabel)

        return SFTBatch(
            input_ids=torch.stack(input_ids),
            attention_mask=torch.stack(attention_mask),
            labels=torch.stack(labels)
        )



