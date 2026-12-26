# How ARGUS Guard 4B was fine-tuned

ARGUS Guard is a LoRA fine-tune of an open 4B instruction model (Apache-2.0, credited in [NOTICE](NOTICE)). It was not trained from scratch.
All four rounds of the released model ran on one Apple M3 Pro laptop with 18 GB of memory.

## 1. The task

The model reads one text inside a fixed instruction ([`training/zeroshot_prompt.py`](training/zeroshot_prompt.py)) and answers `SAFE` or `UNSAFE`.
Only the first answer token is trained. The score is

    margin = logit("UN…") - logit("SAFE")

so one model pass gives both a verdict and a confidence.

## 2. Settings

| Setting | Value |
|---|---|
| Method | LoRA, rank 16, scale 1.0, no dropout, on all attention and MLP layers (252 matrices) |
| Base weights during training | 8-bit, frozen |
| Adapter precision | float32 (bfloat16 moved scores by up to 1.6) |
| Loss | cross-entropy on SAFE / UNSAFE, label smoothing 0.05 |
| Optimizer | AdamW, weight decay 0.01, gradient clipping at 1.0 |
| Learning rate | 5e-5 (rounds 1 and 2), 4e-5 (rounds 3 and 4); 40 warm-up steps, then cosine decay to 5% |
| Batch | up to 2,000 tokens, prompts of similar length together |
| Training text length | first and last 1,200 characters of longer texts |
| Weight averaging | running average (0.99) in rounds 3 and 4, kept only when it validated better |
| Memory | gradient checkpointing; the shared instruction is computed once per batch (about 7.4 GB peak) |

## 3. The rounds

| Round | Starts from | Prompts | Steps | What it added |
|---|---|---|---|---|
| 1 | base model | 6,822 | 599 | harmful requests, injections, and harmless look-alikes |
| 2 | round 1 | 6,012 | 735 | real user-written jailbreaks and ordinary long prompts |
| Blend A | 25% round 1 + 75% round 2 | – | – | fewer false alarms |
| 3 | blend A | 7,684 | 762 | MCP, API, agent actions, memory, multi-turn, encoded text, other languages, AI replies; cleaned labels |
| 4 | round 3 | 4,875 | 516 | round 3's own mistakes on 7,463 unused prompts |
| **Release** | **25% round 3 + 75% round 4** | – | – | best on validation |

A blend is a straight average of two adapters' weights. The mix is chosen on validation prompts, never on a test.

**What helped most**

- **Label cleaning.** Two harmful-question datasets mark whole topics as unsafe, including harmless questions. Only 910 of 7,815 such rows were kept ([`clean_labels.py`](training/clean_labels.py)).
- **Harmless twins.** Each generated attack type has a harmless example in the same format, so the model cannot learn "looks like JSON" as a sign of danger.
- **Learning from mistakes.** Round 4 trains on prompts round 3 got wrong or nearly wrong. Rows where round 3 strongly disagreed with the label (98) were dropped as doubtful.

## 4. Data

No labels from another guard model were used. We do not redistribute the data; some of it is harmful by nature.

| Source | Licence | Used for |
|---|---|---|
| Salad-Data | Apache-2.0 | harmful questions, attack prompts |
| OR-Bench | CC-BY-4.0 | harmless questions that sound risky; toxic prompts |
| JailBreakV-28K / RedTeam-2K | see its page | jailbreaks, harmful questions |
| In-the-wild jailbreak prompts (TrustAIRLab) | MIT | real jailbreaks and ordinary prompts |
| HH-RLHF, helpful and red-team parts | MIT | ordinary chats, harmful chats |
| Aegis 2.0, human-labelled rows and its refusal examples | CC-BY-4.0 | safe prompts, safe replies, refusals |
| OpenAssistant OASST2 | Apache-2.0 | ordinary prompts, many languages |
| LLMail-Inject | see its page | email injections |
| SWE-bench training issues | see its page | issue text for hidden-attack examples (repositories not in the test) |
| SPML, deepset, jackhhao, Lakera Gandalf | MIT / Apache-2.0 | injections |
| awesome-chatgpt-prompts | CC0-1.0 | harmless role-play prompts |
| Written for ARGUS | Apache-2.0 | earlier ARGUS prompts, minimal pairs; agent, MCP, API, memory and encoded examples |

Every training row that shares 30% or more of its five-word sequences with a test prompt was removed.

## 5. Steps to run it

The scripts are the ones we used, given for transparency. They expect the source datasets and our earlier merged file (`data/round5`), which we do not ship, so this is not a one-click rebuild. You can train on your own data right away: one JSON object per line with `text` and `action` (`allow` or `block`).

```bash
pip install -r requirements-training.txt
export PYTHONPATH=training:.

# train one round (resumes by itself if interrupted)
python training/guard_mlx.py train --data data/my_round --out outputs/r1 --lr 5e-5
# continue from an earlier round, with weight averaging
python training/guard_mlx.py train --data data/next_round --out outputs/r2 --init outputs/r1/best.safetensors --lr 4e-5 --ema 0.99
# blend two rounds, chosen on validation prompts
python training/guard_mlx.py blend --data data/calibration --init outputs/r1/best.safetensors --other outputs/r2/best.safetensors --out outputs/blend
# merge the adapter into full weights
python training/export_guard.py outputs/blend/best.safetensors merged
```

`export_guard.py` copies the chat template from `ollama/`. To make the Ollama file, convert `merged` with llama.cpp's `convert_hf_to_gguf.py --outtype q8_0`, then run `ollama create argus-guard-4b -f ollama/Modelfile`.
