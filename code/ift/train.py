
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

device = 'cpu'
model = "allenai/OLMo-2-0425-1B"
chat_template_source = "allenai/OLMo-2-0425-1B-SFT"
bf16 = True
dtype = torch.bfloat16 if bf16 else torch.float32
attn_implementation = "sdpa"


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

