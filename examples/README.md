# Examples

| File                         | What it shows                                                                                        |
| ---------------------------- | ---------------------------------------------------------------------------------------------------- |
| `api_client.py`              | OpenAI SDK chat, continuing a conversation, corrections via the feedback endpoint, streaming, status |
| `train_and_evaluate.py`      | Library API: train an adapter from JSONL and read its evaluation report                              |
| `data/sample_sft.jsonl`      | Training-data format (`{"messages": [...], "response": "..."}` per line)                             |
| `../configs/examples/*.yaml` | Config profiles: laptop, always-on, production, experimental                                         |

Quick CLI equivalents:

```bash
livemodels train sft --model HuggingFaceTB/SmolLM2-135M-Instruct --data examples/data/sample_sft.jsonl -o ./forge-adapter
livemodels eval --adapter ./forge-adapter
livemodels chat --model HuggingFaceTB/SmolLM2-135M-Instruct --lora ./forge-adapter
```
