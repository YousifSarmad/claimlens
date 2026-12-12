<div align="center">

# 🧾 ClaimLens

**Snap a receipt and get a pre-filled insurance claim in about 2 seconds, or an honest "a human should type this one."**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_Transformers-Donut-FFD21E)
![Gradio](https://img.shields.io/badge/Gradio-F97316?logo=gradio&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?logo=uv&logoColor=white)
 
<img src="assets/fast-lane.jpg" alt="ClaimLens drafting a clinic receipt into a claim in the fast lane" width="900">

</div>

---

## The problem

Health insurers still type most member receipts into claim forms **by hand**. For a mid-sized insurer that's about 200,000 receipts a year at roughly 4 minutes each, which comes to **around $400,000 a year in adjuster time** and about 13,000 hours of typing.

ClaimLens reads the receipt photo, drafts the claim, and then **decides whether to trust its own draft**:

| Lane | When | What the adjuster does |
|---|---|---|
| 🟢 **Fast lane** | Every rule check passes and the model is confident | Checks and approves (~10 s instead of ~4 min) |
| 🟠 **Manual lane** | Any check fails or confidence is low | Types it by hand, exactly like today |

> **The design rule:** the worst case is today's process, never a wrong payout.

## How it works

```mermaid
flowchart LR
    A["📱 Receipt photo<br/>from member app"] --> B["Donut<br/>Swin encoder + BART decoder"]
    B -->|"CORD-style JSON<br/>items, prices, total"| C["claim.py<br/>map to claim fields"]
    B -->|token probabilities| D["Per-field confidence<br/>= lowest token prob"]
    C --> E{"Rule checks<br/>items priced · total exists<br/>items sum to total"}
    E -->|any fail| M["🟠 Manual lane"]
    E -->|all pass| F{"Confidence ≥ threshold?"}
    D --> F
    F -->|yes| G["🟢 Fast lane<br/>adjuster approves"]
    F -->|no| M
```

1. **Donut** (an OCR-free document transformer) reads the image straight to structured JSON. There's no separate OCR step.
2. **`claim.py`** keeps lines whose price looks like money. Header lines the retail-trained model mistakes for items, like the clinic name or a timestamp, are set aside as *Ignored*.
3. **Rule checks:** at least one item, every item has an amount, a total exists, and **the items add up to the total**.
4. **Confidence** for each field is the *lowest* token probability the decoder gave inside that field. One shaky character is enough to flag the field.
5. A claim is pre-filled only if every check passes **and** confidence is at or above the threshold slider (default 50%).

## See it catch its own mistake

A blurry, tilted pharmacy photo. Donut misreads the items, so they no longer add up to the total, and the receipt goes to the manual lane instead of a wrong payout:

<img src="assets/manual-lane.jpg" alt="ClaimLens routing a faded receipt to the manual lane because items don't add up" width="900">

## The business case

| | |
|---|---|
| Value per receipt | **$0.78** = 0.85 × $2.00 saved − 0.15 × $6.00 rework − $0.02 inference |
| Value per year (200k receipts) | **~$156,000** |
| Breakeven accuracy | **75.3%** of receipts fully correct |
| One-time build cost | **~$3,200** (labelled receipts + under $200 of GPU) |
| Running cost | **~2¢ per receipt** |

*These are venture-case estimates built on stated assumptions (85% accuracy after fine-tuning, $30/h adjuster time). They aren't measured production results.*

## Run it

Needs [uv](https://docs.astral.sh/uv/) (`brew install uv` on a Mac).

```bash
git clone https://github.com/YousifSarmad/claimlens.git && cd claimlens
uv run app.py                  # first run downloads ~800 MB of weights → http://127.0.0.1:7860
uv run python claim.py         # self-test of claim mapping + rule checks
uv run python make_samples.py  # regenerate the 3 fictional sample receipts
```

About 2 s per receipt on an Apple Silicon Mac. It runs fully offline once the weights are cached.

## Project structure

```
app.py           Gradio claims-desk UI: loads Donut, runs inference, scores per-field confidence
claim.py         CORD JSON → claim fields, filters non-priced lines, rule checks (+ self-test)
make_samples.py  Draws the fictional clinic / pharmacy / faded-photo receipts
samples/         The three demo receipts
assets/          README screenshots
```

## Honest limits

- Uses the public [`donut-base-finetuned-cord-v2`](https://huggingface.co/naver-clova-ix/donut-base-finetuned-cord-v2) checkpoint (MIT), trained on retail receipts and **not yet fine-tuned on medical receipts**. Provider and service date stay blank because that checkpoint has no such fields. Fine-tuning on an insurer's own receipts is the pilot.
- Confidence is a raw token probability and isn't calibrated yet. Calibrating the threshold on held-out receipts is part of the pilot.
- Currency is assumed to be CAD.
- Every insurer, clinic, member ID and receipt in the demo is fictional.

## About

Built for MMAI 5500 *Neural Networks & Deep Learning in Business* at the Schulich School of Business (Fall 2026), as a 4-person venture pitch. I designed and wrote all of the code: the model pipeline, the confidence and rule-check logic, and the claims-desk demo.

Based on [Kim et al., *OCR-free Document Understanding Transformer*, ECCV 2022](https://arxiv.org/abs/2111.15664).

**Yousif Sarmad** · [LinkedIn](https://www.linkedin.com/in/yousif-sarmad-16794692) · [Portfolio](https://portfolio.yousif-sarmad.workers.dev)
