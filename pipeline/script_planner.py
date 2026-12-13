import json
import re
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
    """
    Uses Qwen2.5-7B-Instruct + your private skills (channel-bible, title-writer,
    thumbnail-ideator, intro-hook-writer, youtube-script-writer, shorts-hook-generator,
    sfx-vibe-designer) to produce a complete beat-by-beat JSON production script.
    """
    system_prompt = config.build_system_prompt(
        "title-writer",
        "thumbnail-ideator",
        "intro-hook-writer",
        "youtube-script-writer",
        "shorts-hook-generator",
        "sfx-vibe-designer",
    )

    beat_count_rule = "exactly 3 beats (short dry-run test)" if dry_run else "18 to 22 sequential beats (~1,250 to 1,450 total spoken words for an 8-10 minute video)"
    shorts_rule = "Assign short_group: 1 to beat 1 and null to others." if dry_run else (
        "Embed 7 self-contained standalone Shorts clusters by tagging consecutive beats with short_group: 1 through 7 "
        "(each cluster 3-4 beats totaling ~40-50 seconds of speech, opening with a strong scroll-stopping hook line)."
    )

    research_text = "\n".join(
        f"- [{s['title']}]({s['url']}): {s['summary'][:350]}" for s in research_dossier.get("sources", [])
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

Return ONLY valid JSON with this exact schema:
{{
  "title": "High-CTR title without em dashes (max 70 chars)",
  "title_intent": "Browse or Search",
  "description": "Concise SEO description + cited source URLs",
  "thumbnail_headline": "2 TO 4 WORD COMPLEMENTARY HOOK TEXT",
  "thumbnail_prompt": "Detailed visual prompt for dark/black background, high-contrast Ayanokoji-style silhouette or psychological focal point, clean negative space, no text",
  "music_vibe": "dark_tech_investigative",
  "beats": [
    {{
      "beat_id": 1,
      "section": "Hook",
      "narration": "2 to 3 crisp spoken sentences written for natural TTS cadence.",
      "visual_source": "raw_footage",
      "visual_directive": "Specific description of what Ayanokoji expression/action or visual metaphor is needed here",
      "camera_motion": "slow_zoom_in",
      "short_group": 1,
      "sfx_cue": {{
        "vibe": "tense_revelation",
        "placement": "beat_start",
        "gain_db": -13.0
      }}
    }}
  ]
}}

For `visual_source`, alternate between `"raw_footage"` (for Ayanokoji scenes from raw_footage.mp4, ~65% of beats) and `"ai_image"` (for dark minimalist psychological diagrams/metaphors generated via SDXL-Turbo, ~35% of beats).
For `sfx_cue`, include it on ~45% of key beats (hooks, transitions, major insights) and set `"sfx_cue": null` on the rest.
"""

    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto"
    ).eval()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=3600, temperature=0.45, do_sample=True)

    raw_reply = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    del model, tokenizer
    torch.cuda.empty_cache()

    json_block = raw_reply[raw_reply.find("{") : raw_reply.rfind("}") + 1]
    plan = json.loads(json_block)

    # Enforce no-em-dash guardrail programmatically
    plan["title"] = plan["title"].replace("—", "-").replace("–", "-")
    plan["description"] = plan["description"].replace("—", "-").replace("–", "-")
    for b in plan["beats"]:
        b["narration"] = b["narration"].replace("—", ",").replace("–", ",")

    return plan
