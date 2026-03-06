from transformers import AutoTokenizer

model_id = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
prompt = "<|im_start|>\n<image>\n<|im_end|>\nwhat is in this image?"

tokenizer = AutoTokenizer.from_pretrained(model_id)

image_token_id = tokenizer.convert_tokens_to_ids("<image>")
print(f"const IMAGE_TOKEN_ID: u32 = {image_token_id};")

prompt_token_ids = tokenizer.encode(prompt)
print(f"let prompt_tokens: Vec<u32> = vec!{repr(prompt_token_ids)};")