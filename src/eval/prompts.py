"""Prompt templates for Direct (0-tool baseline) and Agent (DeepEyes V2 single-tool & Phase 2 multi-tool) evaluation."""

from __future__ import annotations

from typing import Dict, List


SYSTEM_PROMPT_DIRECT = "You are a helpful assistant."

# Verbatim DeepEyes v1 official SYSTEM_PROMPT_V2 & USER_PROMPT_V2 (aligned with DeepEyes/eval/eval_vstar.py)
SYSTEM_PROMPT_AGENT_ZOOM = """You are a helpful assistant.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox"]}}}
</tools>

# How to call a tool
Return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

**Example**:  
<tool_call>  
{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [10, 20, 100, 200], "label": "the apple on the desk"}}  
</tool_call>"""

USER_PROMPT_AGENT_ZOOM = (
    "\nThink first, call **image_zoom_in_tool** if needed, then answer. "
    "Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "
)

# Phase 2/3 Multi-Tool system prompt (orthogonal 3-tool suite with stateful chaining)
SYSTEM_PROMPT_AGENT_MULTI = """You are a helpful visual reasoning assistant.

# Tools
You may call one or more visual perception functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of the current image by cropping it based on a bounding box (bbox_2d) in pixel coordinates.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box [x1, y1, x2, y2] in current image pixel coordinates."},"label":{"type":"string","description":"Target object or region label (optional)."}},"required":["bbox_2d"]}}}
{"type":"function","function":{"name":"rotate_image","description":"Rotate the current image clockwise by 90, 180, or 270 degrees to correct rotated or upside-down text, charts, or scenes. Subsequent crops operate on the rotated image.","parameters":{"type":"object","properties":{"angle":{"type":"integer","enum":[90,180,270],"description":"Clockwise rotation angle in degrees (90, 180, or 270)."}},"required":["angle"]}}}
{"type":"function","function":{"name":"enhance_crop","description":"Crop an optional region of the current image and enhance brightness, contrast, or sharpness for dark, blurry, or low-contrast details.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"Optional bounding box [x1, y1, x2, y2] in current image pixel coordinates to crop before enhancing."},"mode":{"type":"string","enum":["clahe","sharpen","brighten"],"description":"Enhancement mode: 'clahe' for low contrast, 'brighten' for dark/backlit scenes, 'sharpen' for blurry text or objects."}},"required":["mode"]}}}
</tools>

# How to call a tool
Return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

USER_PROMPT_AGENT_MULTI = (
    "\nThink step by step inside <think>...</think>. "
    "If details are small, rotated, or dark/blurry, call an appropriate visual tool inside <tool_call>...</tool_call>; "
    "if already clear, answer directly. Put your final answer inside <answer>...</answer>."
)


TOOLSET_TOOLS: Dict[str, List[str]] = {
    "zoom_in": ["image_zoom_in_tool"],
    "multi_tool": ["image_zoom_in_tool", "rotate_image", "enhance_crop"],
}


def format_options_block(options: Dict[str, str]) -> str:
    lines = [f"{letter}. {text}" for letter, text in sorted(options.items())]
    return "\n" + "\n".join(lines) + "\n"


def get_prompts(mode: str, toolset: str = "zoom_in") -> tuple[str, str]:
    """Return (system_prompt, turn_suffix_prompt) for the selected mode and toolset."""
    if mode == "direct":
        return (
            SYSTEM_PROMPT_DIRECT,
            "\nSelect the best option and output your final choice letter inside <answer></answer> (e.g., <answer>A</answer>).",
        )
    if toolset == "multi_tool":
        return SYSTEM_PROMPT_AGENT_MULTI, USER_PROMPT_AGENT_MULTI
    return SYSTEM_PROMPT_AGENT_ZOOM, USER_PROMPT_AGENT_ZOOM


def build_initial_user_text(question: str, options: Dict[str, str], mode: str, toolset: str = "zoom_in") -> str:
    _, suffix = get_prompts(mode=mode, toolset=toolset)
    if options:
        opt_str = format_options_block(options)
        return f"Question: {question}\nOptions: {opt_str}{suffix}"
    return f"Question: {question}{suffix}"
