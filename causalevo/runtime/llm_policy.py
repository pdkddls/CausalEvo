from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from causalevo.attribution.ranker import JudgeCallOutput
from causalevo.core.schemas import EvidenceRef, FindingPacket, VerifyVerdict
from causalevo.runtime.context_manager import CompiledContext
from causalevo.runtime.role_runner import RoleStepDecision

TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]

_DEFAULT_BASE_URLS: dict[str, str] = {
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
}


@dataclass(frozen=True)
class LLMConfig:
    model_name: str  # Canonical name for BudgetLedger pricing, e.g. "deepseek/deepseek-chat"
    api_key: str
    base_url: str
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_seconds: float = 90.0
    max_retries: int = 2

    @property
    def wire_model(self) -> str:
        """Model identifier sent in OpenAI-compatible payload (strips provider prefix unless OpenRouter)."""
        if "/" in self.model_name and "openrouter.ai" not in self.base_url:
            return self.model_name.split("/", 1)[1]
        return self.model_name


def _parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            values[k] = v
    return values


def load_llm_config_from_env(
    *,
    env_path: str | Path | None = None,
    model_override: str | None = None,
    temperature: float = 0.0,
) -> LLMConfig:
    """Load OpenAI-compatible LLM credentials from process env + optional `.env` file (zero hardcoded keys)."""
    file_env = _parse_dotenv(Path(env_path)) if env_path else {}

    def _get(key: str, default: str = "") -> str:
        return os.environ.get(key) or file_env.get(key) or default

    model_name = model_override or _get("CAUSALEVO_MODEL", "deepseek/deepseek-chat")
    provider = model_name.split("/", 1)[0].lower() if "/" in model_name else "openai"

    api_key = ""
    if provider == "deepseek":
        api_key = _get("DEEPSEEK_API_KEY") or _get("OPENAI_API_KEY")
    elif provider == "qwen":
        api_key = _get("DASHSCOPE_API_KEY") or _get("OPENAI_API_KEY")
    elif provider == "openrouter":
        api_key = _get("OPENROUTER_API_KEY") or _get("OPENAI_API_KEY")
    else:
        api_key = _get("OPENAI_API_KEY") or _get("DEEPSEEK_API_KEY") or _get("DASHSCOPE_API_KEY")

    base_url = _get("OPENAI_BASE_URL") or _DEFAULT_BASE_URLS.get(
        provider, "https://api.openai.com/v1"
    )
    if not api_key:
        raise RuntimeError(
            f"Missing API key for model {model_name!r}. Set OPENAI_API_KEY or DEEPSEEK_API_KEY "
            "in environment or .env file."
        )
    return LLMConfig(
        model_name=model_name,
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        temperature=temperature,
    )


def _urllib_json_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc


@dataclass
class ChatCompletionResult:
    content: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reported_cost_usd: float | None
    raw_response: dict[str, Any]


class OpenAICompatibleChatClient:
    """Zero-dependency OpenAI-compatible `/chat/completions` client with retries & pluggable transport."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        transport_fn: TransportFn | None = None,
    ) -> None:
        self.config = config
        self.transport_fn = transport_fn or _urllib_json_post

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatCompletionResult:
        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.config.wire_model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        data: dict[str, Any] | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                data = self.transport_fn(url, headers, payload, self.config.timeout_seconds)
                break
            except Exception as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
        if data is None:
            raise RuntimeError(f"LLM completion failed after retries: {last_err}") from last_err

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM response contained no choices: {data}")
        content = str(choices[0].get("message", {}).get("content", "") or "")

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached_tok = int(
            details.get("cached_tokens", usage.get("prompt_cache_hit_tokens", 0)) or 0
        )

        raw_cost = usage.get("cost")
        if raw_cost is None:
            raw_cost = data.get("cost_usd")
        reported_cost = float(raw_cost) if raw_cost is not None else None

        return ChatCompletionResult(
            content=content,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            reported_cost_usd=reported_cost,
            raw_response=data,
        )


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object")
    return parsed


_ROLE_JSON_SCHEMAS: dict[str, str] = {
    "explorer": (
        "Respond with a SINGLE JSON object:\n"
        '{"thought": str, "done": bool, "tool_name": str|null, "tool_args": object, '
        '"finding": {"suspected_files": [str], "root_cause_hypothesis": str, '
        '"evidence": [{"path": str, "start_line": int|null, "end_line": int|null, "symbol": str|null}], '
        '"confidence": float} | null}\n'
        "Set done=false to call one allowed read-only tool; set done=true with finding when localization is complete."
    ),
    "patcher": (
        "Respond with a SINGLE JSON object:\n"
        '{"thought": str, "done": bool, "tool_name": str|null, "tool_args": object, '
        '"patch_summary": str}\n'
        "Set done=false to call one allowed tool (e.g. read_file_lines or apply_file_edit); "
        "set done=true with patch_summary once your minimal fix is applied."
    ),
    "verifier": (
        "Respond with a SINGLE JSON object:\n"
        '{"thought": str, "done": bool, "tool_name": str|null, "tool_args": object, '
        '"verdict": {"decision": "pass"|"retry"|"stop", "tests_passed": bool, '
        '"failure_diagnosis": str, "symptom_tags": [str]} | null}\n'
        "You MUST execute run_pytest before setting done=true with decision='pass'."
    ),
}


class OpenAIRolePolicy:
    """Real LLM RolePolicy adapter converting CompiledContext -> structured RoleStepDecision."""

    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        *,
        role: str,
        temperature: float | None = None,
    ) -> None:
        self.client = client
        self.role = role
        self.temperature = temperature

    def decide(self, compiled: CompiledContext, local_turn: int) -> RoleStepDecision:
        schema_prompt = _ROLE_JSON_SCHEMAS.get(
            self.role,
            'Respond with JSON: {"thought": str, "done": bool, "tool_name": str|null, "tool_args": object}',
        )
        messages = list(compiled.messages)
        if messages and messages[0]["role"] == "system":
            messages[0] = {
                "role": "system",
                "content": f"{messages[0]['content']}\n\n## Output Format Contract\n{schema_prompt}",
            }
        else:
            messages.insert(0, {"role": "system", "content": schema_prompt})

        comp = self.client.complete(messages, json_mode=True, temperature=self.temperature)
        try:
            obj = _extract_json_object(comp.content)
        except Exception as exc:
            # Safe structured fallback: charge exact spent tokens and finish gracefully with error diagnosis
            verdict = (
                VerifyVerdict(
                    decision="stop",
                    tests_passed=False,
                    failure_diagnosis=f"Malformed JSON from Verifier LLM: {exc}",
                    symptom_tags=["MALFORMED_LLM_OUTPUT"],
                )
                if self.role == "verifier"
                else None
            )
            return RoleStepDecision(
                thought=f"JSON parse error: {exc}",
                done=True,
                verdict=verdict,
                input_tokens=comp.input_tokens,
                cached_input_tokens=comp.cached_input_tokens,
                output_tokens=comp.output_tokens,
                reported_cost_usd=comp.reported_cost_usd,
                model_name=self.client.config.model_name,
            )

        thought = str(obj.get("thought", ""))
        done = bool(obj.get("done", False))
        tool_name = obj.get("tool_name")
        if tool_name is not None:
            tool_name = str(tool_name).strip() or None
        raw_args = obj.get("tool_args")
        tool_args = dict(raw_args) if isinstance(raw_args, dict) else {}

        finding: FindingPacket | None = None
        if self.role == "explorer" and isinstance(obj.get("finding"), dict):
            f_raw = dict(obj["finding"])
            ev_list: list[EvidenceRef] = []
            for item in f_raw.get("evidence") or []:
                if isinstance(item, dict) and item.get("path"):
                    ev_list.append(EvidenceRef.model_validate(item))
            finding = FindingPacket(
                suspected_files=[str(x) for x in (f_raw.get("suspected_files") or [])],
                root_cause_hypothesis=str(
                    f_raw.get("root_cause_hypothesis") or thought or "No hypothesis provided"
                ),
                evidence=ev_list,
                confidence=min(1.0, max(0.0, float(f_raw.get("confidence", 0.5)))),
            )

        verdict_obj: VerifyVerdict | None = None
        if self.role == "verifier" and isinstance(obj.get("verdict"), dict):
            v_raw = dict(obj["verdict"])
            dec = str(v_raw.get("decision", "stop"))
            if dec not in {"pass", "retry", "stop"}:
                dec = "stop"
            verdict_obj = VerifyVerdict(
                decision=dec,  # type: ignore[arg-type]
                tests_passed=bool(v_raw.get("tests_passed", False)),
                failure_diagnosis=str(v_raw.get("failure_diagnosis", "")),
                symptom_tags=[str(t) for t in (v_raw.get("symptom_tags") or [])],
            )

        patch_summary = str(obj.get("patch_summary", ""))
        if not done and tool_name is None:
            done = True

        return RoleStepDecision(
            thought=thought,
            tool_name=None if done else tool_name,
            tool_args={} if done else tool_args,
            done=done,
            finding=finding,
            patch_summary=patch_summary,
            verdict=verdict_obj,
            input_tokens=comp.input_tokens,
            cached_input_tokens=comp.cached_input_tokens,
            output_tokens=comp.output_tokens,
            reported_cost_usd=comp.reported_cost_usd,
            model_name=self.client.config.model_name,
        )


def make_openai_llm_judge(
    client: OpenAICompatibleChatClient,
) -> Callable[[str, list[str]], JudgeCallOutput]:
    """Build a real LLM judge_fn for R3 (`LLMJudgeRanker`) billed into `BudgetLedger`."""

    def _judge(flat_trace: str, candidate_ids: list[str]) -> JudgeCallOutput:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a software debugging judge. Given a failed multi-agent execution trace and "
                    "a list of intervenable step IDs, rank the candidate step IDs from MOST likely to "
                    "recover the task if intervened upon, to LEAST likely.\n"
                    'Respond ONLY with JSON: {"ranked_step_ids": [str, ...], "rationale": str}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Candidate Step IDs\n{json.dumps(candidate_ids)}\n\n"
                    f"## Execution Trace\n{flat_trace}"
                ),
            },
        ]
        comp = client.complete(messages, json_mode=True)
        parsed = _extract_json_object(comp.content)
        ranked_ids = [str(x) for x in (parsed.get("ranked_step_ids") or [])]
        return JudgeCallOutput(
            ranked_step_ids=ranked_ids,
            input_tokens=comp.input_tokens,
            output_tokens=comp.output_tokens,
            reported_cost_usd=comp.reported_cost_usd,
            model_name=client.config.model_name,
            rationale=str(parsed.get("rationale", "openai judge")),
        )

    return _judge
