"""ClaimLens demo: a claims adjuster's desk. A member's receipt comes in, ClaimLens drafts the claim,
routes it to the fast lane (check and approve) or the manual lane, and the savings add up.

Model: naver-clova-ix/donut-base-finetuned-cord-v2 (MIT), the public receipt checkpoint.
Run: uv run app.py   then open http://127.0.0.1:7860
"""
import json
import math
import re
import time
from pathlib import Path

import gradio as gr
import torch
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

from claim import MONEY, check, to_claim

MODEL = "naver-clova-ix/donut-base-finetuned-cord-v2"
TASK = "<s_cord-v2>"
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading {MODEL} on {DEVICE} ...")
processor = DonutProcessor.from_pretrained(MODEL)
model = VisionEncoderDecoderModel.from_pretrained(MODEL).to(DEVICE).eval()
tok = processor.tokenizer


def field_confidences(token_ids, probs):
    """One (tag, text, lowest token probability) per field the decoder wrote, in order."""
    fields, stack = [], []
    for t, p in zip(token_ids, probs):
        m = re.fullmatch(r"<(/?)s_([^>]+)>", tok.convert_ids_to_tokens(t))
        if m and not m.group(1):
            stack.append([m.group(2), [], []])
        elif m:
            if stack:
                tag, ids, ps = stack.pop()
                if ids:
                    fields.append((tag, tok.decode(ids).strip(), min(ps)))
        elif stack and t not in tok.all_special_ids:
            stack[-1][1].append(t)
            stack[-1][2].append(p)
    return fields


@torch.inference_mode()
def read_receipt(image, threshold):
    t0 = time.perf_counter()
    pixel_values = processor(image.convert("RGB"), return_tensors="pt").pixel_values.to(DEVICE)
    prompt = tok(TASK, add_special_tokens=False, return_tensors="pt").input_ids.to(DEVICE)
    out = model.generate(
        pixel_values,
        decoder_input_ids=prompt,
        max_length=model.decoder.config.max_position_embeddings,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        use_cache=True,
        bad_words_ids=[[tok.unk_token_id]],
        return_dict_in_generate=True,
        output_scores=True,
    )
    seconds = time.perf_counter() - t0

    gen_ids = out.sequences[0, prompt.shape[1]:].tolist()
    logp = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0].tolist()
    probs = [math.exp(x) for x in logp]

    seq = tok.decode(out.sequences[0]).replace(tok.eos_token, "").replace(tok.pad_token, "")
    seq = re.sub(r"<.*?>", "", seq, count=1).strip()
    cord = processor.token2json(seq)
    claim = to_claim(cord)
    checks = check(claim)

    # Confidence only over the fields that end up on the claim: kept item names, money amounts.
    ignored = set(claim["ignored_lines"])
    key = [(tag, text, p) for tag, text, p in field_confidences(gen_ids, probs)
           if (tag == "nm" and text not in ignored)
           or (tag in ("price", "subtotal_price", "total_price") and MONEY.match(text))]
    lowest = min((p for *_, p in key), default=0.0)
    checks_ok = all(ok for _, ok, _ in checks)
    prefill = checks_ok and lowest >= threshold

    return claim, checks, key, lowest, checks_ok, prefill, seconds, cord


# ---------- The claims-desk demo ----------
# Fictional insurer and members, so the demo shows who uses ClaimLens and what it saves.
INSURER = "Northfield Mutual"
MINUTES_TYPING = 4      # manual keying today (venture brief)
SAVED_PER_RECEIPT = 2.0  # $ = 4 min at $30/h, the B in the EV model
SUBMISSIONS = {
    "clinic.png": ("MBR-20417", "Extended Health · Gold", "Physiotherapy visit"),
    "pharmacy.png": ("MBR-31188", "Extended Health · Silver", "Pharmacy prescription"),
    "pharmacy_faded.png": ("MBR-07752", "Extended Health · Gold", "Pharmacy, photo taken in poor light"),
}
samples = sorted(str(p) for p in (Path(__file__).parent / "samples").glob("*.png"))


def submission(path):
    member, plan, what = SUBMISSIONS.get(Path(path or "").name, ("MBR-50001", "Extended Health · Silver", "Uploaded receipt"))
    return member, plan, what


def banner(prefill, reason, seconds, lowest):
    if prefill:
        return (f"<div class='lane fast'><b>FAST LANE · check and approve</b>"
                f"<span>Claim drafted in {seconds:.1f} s · lowest confidence {lowest:.0%} · all checks passed</span>"
                f"<span>Saves about {MINUTES_TYPING} min of typing (${SAVED_PER_RECEIPT:.2f})</span></div>")
    return (f"<div class='lane manual'><b>MANUAL LANE · adjuster types this one</b>"
            f"<span>{reason}</span><span>Nothing lost: this is exactly today's process</span></div>")


def stats_html(queue):
    n = len(queue)
    fast = sum(1 for r in queue if r[3] == "Fast lane")
    tile = lambda big, small: f"<div class='tile'><p class='big'>{big}</p><p>{small}</p></div>"
    return ("<div class='tiles'>"
            + tile(f"{n}", "claims handled this session")
            + tile(f"{fast} of {n}" if n else "0", "went through the fast lane")
            + tile(f"{fast * MINUTES_TYPING} min", "of typing saved")
            + tile(f"${fast * SAVED_PER_RECEIPT:.2f}", "saved this session")
            + "</div><p class='scale'>At Northfield's volume (200,000 receipts a year, 85% in the fast lane after "
              "fine-tuning) that is <b>$156,000 a year</b> of adjuster time, about <b>5,200 hours</b>.</p>")


def on_image(path):
    member, plan, what = submission(path)
    return f"**Member** {member} · {plan}  \n**Submitted in the member app:** {what}"


def on_read(path, threshold):
    if not path:
        raise gr.Error("Pick a receipt first.")
    claim, checks, key, lowest, checks_ok, prefill, seconds, cord = read_receipt(Image.open(path), threshold)
    member, plan, what = submission(path)
    failed = [f"{n} ({d})" for n, ok, d in checks if not ok]
    unsure = min(key, key=lambda k: k[2]) if key else None
    reason = ("Check failed: " + "; ".join(failed)) if failed else \
             (f"Not sure about “{unsure[1]}” ({unsure[2]:.0%} confident)" if unsure else "Nothing readable found")
    items = [[i["service"], i["quantity"], i["amount"]] for i in claim["line_items"]] or [["", "", None]]
    rows = "\n".join(f"| {'✅' if ok else '❌'} | {n} | {d} |" for n, ok, d in checks)
    rows += "\n" + "\n".join(f"| {p:.0%} | confidence `{tag}` | {text} |" for tag, text, p in key)
    rows += "\n" + "\n".join(f"| ➖ | ignored, not a priced line | {x} |" for x in claim["ignored_lines"])
    why = f"| Result | Check | Detail |\n|---|---|---|\n{rows}"
    lane = "Fast lane" if prefill else "Manual lane"
    return (banner(prefill, reason, seconds, lowest), member, "", "", items, claim["total"], why, cord,
            {"member": member, "lane": lane, "seconds": seconds})


def on_approve(current, provider, total, queue):
    if not current:
        raise gr.Error("Read a receipt first.")
    queue = queue + [[current["member"], provider or "(to confirm)", f"${total:.2f}" if total else "?", current["lane"],
                      f"{current['seconds']:.1f} s" if current["lane"] == "Fast lane" else f"~{MINUTES_TYPING} min"]]
    return queue, queue, stats_html(queue), None


CSS = """
.gradio-container {max-width: 1280px !important}
.hero {background:#0F2A2E; color:#F6F7F4; padding:22px 28px; border-radius:14px}
.hero h1 {margin:0; font-size:28px; color:#F6F7F4} .hero p {margin:6px 0 0; color:#D6E6E3}
.hero .who {display:inline-block; margin-top:12px; background:#E8603C; color:#fff; padding:4px 12px; border-radius:99px; font-size:14px}
.lane {display:flex; flex-direction:column; gap:4px; padding:16px 20px; border-radius:12px; font-size:15px}
.lane b {font-size:18px} .fast {background:#E3F2EC; border:2px solid #2E8B6A; color:#14533F}
.manual {background:#FDEDE6; border:2px solid #E8603C; color:#8A2F14}
.tiles {display:grid; grid-template-columns:repeat(4,1fr); gap:12px}
.tile {background:#F6F7F4; border-radius:12px; padding:14px 18px} .tile p {margin:0; color:#33474A}
.tile .big {font-size:30px; font-weight:700; color:#0F2A2E} .scale {margin-top:10px; color:#33474A}
"""

with gr.Blocks(title="ClaimLens · claims desk demo") as demo:
    gr.HTML(f"<div class='hero'><h1>ClaimLens · claims desk</h1>"
            f"<p>{INSURER} is a fictional mid-sized health insurer: 200,000 receipts a year, each typed by hand "
            f"today in about {MINUTES_TYPING} minutes.</p>"
            f"<span class='who'>You are a claims adjuster. ClaimLens drafts the claim; you check and approve.</span></div>")
    current = gr.State(None)
    queue = gr.State([])
    with gr.Row():
        with gr.Column(scale=5):
            gr.Markdown("### 1 · A member submits a receipt")
            image = gr.Image(type="filepath", label="Receipt photo from the member app", height=460)
            member_info = gr.Markdown()
            if samples:
                gr.Examples(samples, inputs=image, label="Today's incoming receipts")
            run = gr.Button("Draft the claim with ClaimLens", variant="primary", size="lg")
        with gr.Column(scale=6):
            gr.Markdown("### 2 · The adjuster's claim form")
            lane = gr.HTML("<div class='lane'><span>Waiting for a receipt…</span></div>")
            with gr.Row():
                member = gr.Textbox(label="Member ID", interactive=False)
                provider = gr.Textbox(label="Provider", placeholder="Adjuster fills in (added by fine-tuning)")
                date = gr.Textbox(label="Service date", placeholder="Adjuster fills in (added by fine-tuning)")
            items = gr.Dataframe(headers=["Service", "Qty", "Amount ($)"], datatype=["str", "str", "number"],
                                 label="Line items (editable)", interactive=True, column_count=3)
            total = gr.Number(label="Claim total ($)")
            approve = gr.Button("Approve claim", variant="primary")
            with gr.Accordion("Why ClaimLens chose this lane", open=False):
                why = gr.Markdown()
            with gr.Accordion("Settings and raw output", open=False):
                threshold = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Confidence needed for the fast lane")
                raw = gr.JSON(label="Raw model output (CORD-v2)")
    gr.Markdown("### 3 · What it saves")
    stats = gr.HTML(stats_html([]))
    table = gr.Dataframe(headers=["Member", "Provider", "Total", "Lane", "Handling time"], label="Approved today",
                         interactive=False)

    image.change(on_image, image, member_info)
    run.click(on_read, [image, threshold], [lane, member, provider, date, items, total, why, raw, current])
    approve.click(on_approve, [current, provider, total, queue], [queue, table, stats, current])

if __name__ == "__main__":
    # Light theme always, so the colours read on a projector whatever the laptop's dark-mode setting.
    demo.launch(css=CSS, js="() => { if (!location.search.includes('__theme')) location.search = '__theme=light' }")
