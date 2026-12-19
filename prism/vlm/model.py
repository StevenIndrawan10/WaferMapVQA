"""Qwen3-VL loading with (Q)LoRA, and chat-template encoding helpers."""
import torch

from .data import record_image
from .prompts import build_prompt, system_prompt


def load_vlm(vc: dict, train=True, adapter=None):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    name = vc.get("model", "Qwen/Qwen3-VL-4B-Instruct")
    kw = {"torch_dtype": torch.bfloat16, "device_map": vc.get("device_map", "auto")}
    if vc.get("load_in_4bit", True):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_use_double_quant=True)
    if vc.get("attn_implementation"):
        kw["attn_implementation"] = vc["attn_implementation"]
    if vc.get("tiny_random"):  # code smoke test only: same architecture, random tiny weights
        model = _tiny_random(name)
    else:
        model = AutoModelForImageTextToText.from_pretrained(name, **kw)
    proc = AutoProcessor.from_pretrained(name, min_pixels=vc.get("min_pixels", 128 * 28 * 28),
                                         max_pixels=vc.get("max_pixels", 448 * 448))
    proc.tokenizer.padding_side = "left"
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    elif train and vc.get("lora", True):
        if vc.get("load_in_4bit", True):
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lc = LoraConfig(r=vc.get("lora_r", 16), lora_alpha=vc.get("lora_alpha", 32), lora_dropout=0.05,
                        target_modules=vc.get("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj",
                                                                "gate_proj", "up_proj", "down_proj"]),
                        task_type="CAUSAL_LM")
        model = get_peft_model(model, lc)
        model.print_trainable_parameters()
    if train:
        model.config.use_cache = False
    return model, proc


def _tiny_random(name):
    from transformers import AutoConfig, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(name)
    t, v = cfg.text_config, cfg.vision_config
    t.hidden_size, t.num_hidden_layers, t.num_attention_heads, t.num_key_value_heads = 64, 2, 4, 2
    t.intermediate_size, t.head_dim = 128, 16
    if getattr(t, "rope_scaling", None) and "mrope_section" in t.rope_scaling:
        t.rope_scaling["mrope_section"] = [4, 2, 2]
    v.depth, v.hidden_size, v.num_heads, v.intermediate_size, v.out_hidden_size = 2, 64, 4, 128, 64
    if hasattr(v, "deepstack_visual_indexes"):
        v.deepstack_visual_indexes = [0]
    m = AutoModelForImageTextToText.from_config(cfg)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return m.to(dev)


def messages(rec, with_card=True):
    prompt = build_prompt(rec["dataset"], rec["qid"], rec["question"], rec.get("options"),
                          rec.get("card") if with_card else None)
    return [{"role": "system", "content": [{"type": "text", "text": system_prompt(rec["dataset"])}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]


def encode_batch(proc, recs, with_card=True, with_answer=False, device=None):
    imgs = [record_image(r) for r in recs]
    prompts = [proc.apply_chat_template(messages(r, with_card), tokenize=False, add_generation_prompt=True)
               for r in recs]
    if not with_answer:
        enc = proc(text=prompts, images=imgs, return_tensors="pt", padding=True)
        return enc.to(device) if device else enc
    eos = proc.tokenizer.eos_token or "<|im_end|>"
    full = [p + (r["answer"] or "") + "<|im_end|>" for p, r in zip(prompts, recs)]
    proc.tokenizer.padding_side = "right"
    enc = proc(text=full, images=imgs, return_tensors="pt", padding=True)
    pre = proc(text=prompts, images=imgs, return_tensors="pt", padding=True)
    proc.tokenizer.padding_side = "left"
    labels = enc["input_ids"].clone()
    for i in range(len(recs)):
        n_pre = int(pre["attention_mask"][i].sum())
        labels[i, :n_pre] = -100
    labels[enc["attention_mask"] == 0] = -100
    enc["labels"] = labels
    return enc.to(device) if device else enc


@torch.no_grad()
def generate(model, proc, recs, with_card=True, max_new_tokens=48, do_sample=False, temperature=1.0,
             num_return_sequences=1):
    device = next(model.parameters()).device
    enc = encode_batch(proc, recs, with_card, device=device)
    for mod in model.modules():  # Qwen-VL caches M-RoPE deltas between calls; reset them
        if hasattr(mod, "rope_deltas"):
            mod.rope_deltas = None
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample, use_cache=True,
                         temperature=temperature if do_sample else None, top_p=1.0 if do_sample else None,
                         num_return_sequences=num_return_sequences, pad_token_id=proc.tokenizer.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return proc.batch_decode(gen, skip_special_tokens=True), enc, gen
