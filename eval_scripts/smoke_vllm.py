import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("HF_HOME", "/workspace/huggingface")
os.environ.setdefault("HF_DATASETS_CACHE", "/workspace/huggingface/datasets")
if os.path.exists("/workspace/huggingface/token"):
    tok = open("/workspace/huggingface/token").read().strip()
    os.environ["HF_TOKEN"] = tok
    os.environ["HUGGING_FACE_HUB_TOKEN"] = tok


def main():
    from vllm import LLM, SamplingParams

    print("creating LLM...", flush=True)
    llm = LLM(
        model="HuggingFaceTB/SmolLM2-1.7B",
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
        max_model_len=2048,
        seed=42,
    )
    print("generate...", flush=True)
    out = llm.generate(
        ["English: Hello\nAmharic:"],
        SamplingParams(max_tokens=16, temperature=0),
    )
    print(out[0].outputs[0].text, flush=True)
    print("OK", flush=True)


if __name__ == "__main__":
    main()
