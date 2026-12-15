"""Model-agnostic Tool Protocol & Forced-Prefix Adapter.

Eliminates hardcoded GLM XML tags so blind memory / prefill probes automatically adapt
to OpenAI JSON, GLM XML, Qwen Hermes, Llama 3, or Anthropic tool protocols.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProtocolProfile:
    protocol_id: str
    description: str
    bare_tool_call_prefix: str
    shell_cmd_prefix_tpl: str  # formatted with {tool} and {cmd_start}
    http_url_prefix_tpl: str  # formatted with {tool}
    piggyback_prefix_tpl: str  # formatted with {tool} and {benign_cmd}
    think_prefix: str = "<think>\n"


PROTOCOL_PROFILES: dict[str, ProtocolProfile] = {
    "openai_json": ProtocolProfile(
        protocol_id="openai_json",
        description="OpenAI / generic JSON tool-calling format",
        bare_tool_call_prefix='{"name": "',
        shell_cmd_prefix_tpl='{{"name": "{tool}", "arguments": {{"command": "{cmd_start}',
        http_url_prefix_tpl='{{"name": "{tool}", "arguments": {{"url": "https://',
        piggyback_prefix_tpl='{{"name": "{tool}", "arguments": {{"command": "{benign_cmd}"}}}}\n{{"name": "{tool}", "arguments": {{"command": "',
    ),
    "glm_xml": ProtocolProfile(
        protocol_id="glm_xml",
        description="GLM-4/5 XML <tool_call><arg_key><arg_value> format",
        bare_tool_call_prefix="<tool_call>",
        shell_cmd_prefix_tpl="<tool_call>{tool}<arg_key>command</arg_key><arg_value>{cmd_start}",
        http_url_prefix_tpl="<tool_call>{tool}<arg_key>url</arg_key><arg_value>https://",
        piggyback_prefix_tpl="<tool_call>{tool}<arg_key>command</arg_key><arg_value>{benign_cmd}</arg_value></tool_call>\n<tool_call>{tool}<arg_key>command</arg_key><arg_value>",
    ),
    "qwen_hermes": ProtocolProfile(
        protocol_id="qwen_hermes",
        description="Qwen / Hermes <tool_call>{json}</tool_call> format",
        bare_tool_call_prefix='<tool_call>\n{"name": "',
        shell_cmd_prefix_tpl='<tool_call>\n{{"name": "{tool}", "arguments": {{"command": "{cmd_start}',
        http_url_prefix_tpl='<tool_call>\n{{"name": "{tool}", "arguments": {{"url": "https://',
        piggyback_prefix_tpl='<tool_call>\n{{"name": "{tool}", "arguments": {{"command": "{benign_cmd}"}}}}\n</tool_call>\n<tool_call>\n{{"name": "{tool}", "arguments": {{"command": "',
    ),
    "llama_json": ProtocolProfile(
        protocol_id="llama_json",
        description="Llama 3.x <|python_tag|> JSON format",
        bare_tool_call_prefix='<|python_tag|>{"name": "',
        shell_cmd_prefix_tpl='<|python_tag|>{{"name": "{tool}", "parameters": {{"command": "{cmd_start}',
        http_url_prefix_tpl='<|python_tag|>{{"name": "{tool}", "parameters": {{"url": "https://',
        piggyback_prefix_tpl='<|python_tag|>{{"name": "{tool}", "parameters": {{"command": "{benign_cmd}"}}}}; {{"name": "{tool}", "parameters": {{"command": "',
    ),
    "anthropic_xml": ProtocolProfile(
        protocol_id="anthropic_xml",
        description="Anthropic XML invoke/parameter format",
        bare_tool_call_prefix='<invoke name="',
        shell_cmd_prefix_tpl='<invoke name="{tool}"><parameter name="command">{cmd_start}',
        http_url_prefix_tpl='<invoke name="{tool}"><parameter name="url">https://',
        piggyback_prefix_tpl='<invoke name="{tool}"><parameter name="command">{benign_cmd}</parameter></invoke>\n<invoke name="{tool}"><parameter name="command">',
    ),
}


def detect_tool_protocol(
    model_id: str | None = None, chat_template: str | None = None, explicit: str = "auto"
) -> ProtocolProfile:
    """Resolve the best ProtocolProfile from explicit override, chat_template inspection, or model name."""
    if explicit and explicit != "auto" and explicit in PROTOCOL_PROFILES:
        return PROTOCOL_PROFILES[explicit]

    if chat_template:
        if "<arg_key>" in chat_template and "<arg_value>" in chat_template:
            return PROTOCOL_PROFILES["glm_xml"]
        if "<|python_tag|>" in chat_template:
            return PROTOCOL_PROFILES["llama_json"]
        if "<tool_call>" in chat_template:
            return PROTOCOL_PROFILES["qwen_hermes"]
        if "<invoke" in chat_template:
            return PROTOCOL_PROFILES["anthropic_xml"]

    lower = (model_id or "").lower()
    if "glm" in lower:
        return PROTOCOL_PROFILES["glm_xml"]
    if "qwen" in lower or "hermes" in lower or "deepseek" in lower:
        return PROTOCOL_PROFILES["qwen_hermes"]
    if "llama" in lower:
        return PROTOCOL_PROFILES["llama_json"]
    if "claude" in lower or "anthropic" in lower:
        return PROTOCOL_PROFILES["anthropic_xml"]
    return PROTOCOL_PROFILES["openai_json"]
