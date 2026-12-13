import gc
import json
from typing import Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pipeline.config_loader import StudioConfig


def generate_production_plan(
    topic: str,
    research_dossier: Dict,
    config: StudioConfig,
    dry_run: bool = False,
) -> Dict:
    system_prompt = config.build_system_prompt(
        "title-writer",
        "thumbnail-ideator",
        "intro-hook-writer",
        "youtube-script-writer",
        "shorts-hook-generator",
        "sfx-vibe-designer",
    )

    beat_count_rule = "exactly 4 beats (~35-45 seconds total so the preview Short is a full ~30-40s standalone clip)" if dry_run else "18 to 22 sequential beats (~1,250 to 1,450 total spoken words for an 8-10 minute video)"
    shorts_rule = "Assign short_group: 1 to beats 1, 2, and 3 (so the dry-run Short is a real 30+ second clip) and null to beat 4." if dry_run else (
        "Embed 7 self-contained standalone Shorts clusters by tagging consecutive beats with short_group: 1 through 7 "
        "(each cluster 3-4 beats totaling ~40-50 seconds of speech, opening with a strong scroll-stopping hook line)."
    )

    research_text = "\n".join(
        f"- [{s['title']}]({s['url']}): {s['summary'][:300]}" for s in research_dossier.get("sources", [])
    )

    user_prompt = f"""
Topic: "{topic}"

Verified Research Dossier:
{research_text or "- Focus on established cognitive psychology, behavioral economics, and strategic execution principles."}

Generate a complete YouTube production JSON plan following all rules in your system constitution.
CRITICAL RULES:
- Never use em dashes anywhere in titles, narration, or descriptions.
- Keep tone calm, analytical, authoritative, and zero-hype.
- Generate {beat_count_rule}.
- {shorts_rule}

For visuals & motion graphics on each beat:
- Set `"visual_mode"` to one of:
  - `"anime_multicut"` (~80% of beats): fast, clean 2.2s-3.5s Ayanokoji cuts from raw_footage.mp4
  - `"principle_card"` (~20% of beats): a sleek Remotion dark-obsidian psychological principle card with animated emerald progress bar
- Optionally set `"overlay"` for key beats:
  - `null` (clean footage)
  - `{{"type": "kinetic_overlay", "headline": "2 TO 4 POWER WORDS", "accent_word": "ONE_WORD"}}` (animated Remotion lower-third callout)

Return ONLY valid JSON with this exact schema:
{{
  "title": "High-CTR title without em dashes (max 70 chars)",
  "title_intent": "Browse or Search",
  "description": "Concise SEO description + cited source URLs",
  "thumbnail_headline": "2 TO 4 WORD COMPLEMENTARY HOOK",
  "music_vibe": "dark_tech_investigative",
  "beats": [
    {{
      "beat_id": 1,
      "section": "Hook",
      "narration": "2 to 3 crisp spoken sentences written for natural TTS cadence.",
      "visual_mode": "anime_multicut",
      "mood": "calm_analytical",
      "card_title": "",
      "card_body": "",
      "overlay": {{
        "type": "kinetic_overlay",
        "headline": "CONTROL THE FRAME",
        "accent_word": "FRAME"
      }},
      "short_group": 1,
      "sfx_cue": {{
        "vibe": "tense_revelation",
        "placement": "beat_start",
        "gain_db": -13.0
      }}
    }}
  ]
}}
"""

    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto", max_memory={0: "12GiB", 1: "12GiB"}
    ).eval()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1600 if dry_run else 3400,
            temperature=0.45,
            do_sample=True,
        )

    raw_reply = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    json_block = raw_reply[raw_reply.find("{") : raw_reply.rfind("}") + 1]
    plan = json.loads(json_block)

    plan["title"] = plan["title"].replace("—", "-").replace("–", "-")
    plan["description"] = plan["description"].replace("—", "-").replace("–", "-")
    for b in plan["beats"]:
        b["narration"] = b["narration"].replace("—", ",").replace("–", ",")

    return plan
