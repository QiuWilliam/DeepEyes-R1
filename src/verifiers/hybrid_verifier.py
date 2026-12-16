"""Two-tier Hybrid Verifier shared by evaluation and RL training.

Tier 1 (CPU, zero GPU / network overhead):
- Multiple-choice deterministic extraction & unambiguous matching
- Math symbolic equivalence via `math_verify`
- Deterministic short-text normalized exact matching (Yes/No, numbers, exact strings)

Tier 2 (LLM-as-a-Judge fallback via OpenAI-compatible vLLM / API):
- Invoked only when Tier 1 cannot confidently decide
- Uses DeepEyes official 7-shot VQA prompt / Math equivalence prompt
- Explicitly disables environment HTTP proxies for loopback/LAN endpoints
"""

from __future__ import annotations

import os
import random
import re
import string
from dataclasses import dataclass
from typing import Dict, Optional

import httpx
from openai import OpenAI

try:
    from math_verify import parse as math_parse
    from math_verify import verify as math_verify_fn
except ImportError:
    math_parse = None
    math_verify_fn = None


VQA_JUDGE_TEMPLATE = """Below are two answers to a question. Question is [Question], [Standard Answer] is the standard answer to the question, and [Model_answer] is the answer extracted from a model's output to this question. Determine whether these two answers are consistent.
Note that [Model Answer] is consistent with [Standard Answer] whenever they are essentially the same. If the meaning is expressed in the same way, it is considered consistent, for example, 'pink' and 'it is pink'.
If they are consistent, Judgement is 1; if they are different, Judgement is 0. Just output Judgement and don't output anything else.

[Question]: Is the countertop tan or blue?
[Standard Answer]: A. The countertop is tan.
[Model_answer] : tan
Judgement: 1

[Question]: On which side of the picture is the barrier?
[Standard Answer]: A. The barrier is on the left side of the picture.
[Model_answer] : A
Judgement: 1

[Question]: Is the kite brown and large?
[Standard Answer]: A. Yes, the kite is brown and large.
[Model_answer] : Yes
Judgement: 1

[Question]: Are the spots on a giraffe?
[Standard Answer]: A. No, the spots are on a banana.
[Model_answer] : no
Judgement: 1

[Question]: Who is wearing pants?
[Standard Answer]: A. The boy is wearing pants.
[Model_answer] : C. The girl in the picture is wearing pants.
Judgement: 0

[Question]: Is the man phone both blue and closed?
[Standard Answer]: A. Yes, the man phone is both blue and closed.
[Model_answer] : No.
Judgement: 0

[Question]: What color is the towel in the center of the picture?
[Standard Answer]: A. The towel in the center of the picture is blue.
[Model_answer] : The towel in the center of the picture is pink.
Judgement: 0

[Question]: {question}
[Standard Answer]: {standard_answer}
[Model_answer] : {model_answer}
Judgement:"""


MATH_VERIFY_PROMPT = """# CONTEXT #
I am a teacher, and I have some high-level math problems. I am tasked with evaluating the correctness of a student's answer.
Below, I am provided with a problem and a reference answer. Additionally, a student's answer is provided. My job is to assess whether the student's answer captures the same meaning as the reference answer, even when expressed with different wording or format.

# OBJECTIVE #
I need you to judge whether the student's answer is correct given the ground truth answer.

Your tasks include:
1. Identify Mathematical or Notational Equivalence: Pay special attention to any LaTeX expressions in both answers. Confirm that the mathematical relationships, variables, and operations conveyed are equivalent.

# TONE #
Professional, scientific.

# RESPONSE: MARKDOWN REPORT #
## Equivalence Judgement
[Whether the student's answer share the same meaning with the reference answer. (TRUE or FALSE)]

# ATTENTION #
 - The reference answer is ALWAYS correct. You should carefully judge whether the student gives the same answer as reference answer.
 - The Equivalence Judgement is only TRUE or FALSE. The answer is FALSE even if the student's final answer almost correct with a minor mistakes.
 - Don't give extra explanation.

**Question**:
{query}

**Reference Answer**
{gold_ans}

## Student Final Answer
{pred_ans}"""


@dataclass
class VerificationResult:
    score: float
    tier: str  # "rule" | "math_verify" | "llm_judge" | "empty"
    detail: str = ""


def extract_answer_tag(text: str) -> str:
    """Extract content inside the last <answer>...</answer> tag, or strip think tags as fallback."""
    if not text:
        return ""
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if matches:
        return matches[-1].strip()
    # If <answer> was opened without closing
    if "<answer>" in text:
        return text.split("<answer>")[-1].strip()
    # Otherwise remove <think>...</think> blocks if present
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned if cleaned else text.strip()


def extract_boxed(text: str) -> Optional[str]:
    """Extract content of the last \\boxed{...} with balanced brace support."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth == 0:
        return text[start : pos - 1].strip()
    return None


def _normalize_text(text: str) -> str:
    s = text.strip().lower()
    s = s.strip(string.punctuation + " \t\n\r")
    s = re.sub(r"\s+", " ", s)
    return s


def _extract_choice_letter(pred: str, valid_letters: set[str]) -> Optional[str]:
    """Extract an unambiguous multiple-choice letter (e.g., A, (A), A., Option A, The answer is B)."""
    s = pred.strip()
    if not s:
        return None

    boxed = extract_boxed(s)
    if boxed is not None:
        s = boxed.strip()

    letters_pat = "|".join(sorted(valid_letters))

    # 1. Exact short formats: "A", "(A)", "A.", "A)", "[A]", "**A**"
    m = re.fullmatch(
        rf"[\(\[\*\s]*({letters_pat})[\)\]\*\.\:\s]*",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).upper()

    # 2. Explicit option prefix at start: "A. The car is red" or "(B) cotton"
    m = re.match(
        rf"^\s*[\(\[]?({letters_pat})[\)\]\.\:]\s+\S+",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        # Ensure it's not listing multiple options like "A. foo\nB. bar"
        other_prefixes = re.findall(
            rf"(?:^|\n)\s*[\(\[]?({letters_pat})[\)\]\.\:]\s+",
            s,
            flags=re.IGNORECASE,
        )
        if len(set(x.upper() for x in other_prefixes)) == 1:
            return m.group(1).upper()

    # 3. Explicit answer phrasing: "The answer is (B)", "Answer: C.", "Option D"
    phrase_matches = re.findall(
        rf"(?:the\s+(?:correct\s+|final\s+)?answer\s+is|answer\s*[:\-]|option\s+|choice\s+)"
        rf"\s*[\(\[\*\s]*({letters_pat})(?:[\)\]\*\.\:\s,]|$)",
        s,
        flags=re.IGNORECASE,
    )
    if phrase_matches:
        unique = set(x.upper() for x in phrase_matches)
        if len(unique) == 1:
            return next(iter(unique))

    return None


def _is_local_or_lan_url(url: str) -> bool:
    return any(
        host in url
        for host in ("127.0.0.1", "localhost", "::1", "192.168.", "10.", "172.16.", "172.17.", "172.18.")
    )


class HybridVerifier:
    """Two-tier verifier: fast deterministic CPU rules first, 72B Judge fallback second."""

    def __init__(
        self,
        judge_base_url: Optional[str] = None,
        judge_api_key: Optional[str] = None,
        judge_model: Optional[str] = None,
        timeout: float = 30.0,
        enable_llm_judge: bool = True,
    ) -> None:
        self.judge_base_url = judge_base_url or os.environ.get("LLM_AS_A_JUDGE_BASE", "http://127.0.0.1:18901/v1")
        self.judge_api_key = judge_api_key or os.environ.get("LLM_AS_A_JUDGE_API_KEY", "EMPTY")
        self.judge_model = judge_model or os.environ.get("LLM_AS_A_JUDGE_MODEL")
        self.timeout = timeout
        self.enable_llm_judge = enable_llm_judge
        self._client: Optional[OpenAI] = None

    def _get_client(self) -> tuple[OpenAI, str]:
        if self._client is None:
            trust_env = not _is_local_or_lan_url(self.judge_base_url)
            http_client = httpx.Client(trust_env=trust_env, timeout=self.timeout)
            self._client = OpenAI(
                api_key=self.judge_api_key,
                base_url=self.judge_base_url,
                http_client=http_client,
            )
            if not self.judge_model:
                models = self._client.models.list()
                self.judge_model = models.data[0].id
        return self._client, self.judge_model

    def verify_mcq(
        self,
        pred_answer: str,
        answer_letter: str,
        choices: Dict[str, str],
        question: str,
        max_answer_chars: int = 1000,
    ) -> VerificationResult:
        """Verify multiple-choice answers cleanly (fixes substring false positives)."""
        pred = pred_answer.strip()
        if not pred:
            return VerificationResult(score=0.0, tier="empty", detail="empty prediction")
        if len(pred) >= max_answer_chars:
            return VerificationResult(score=0.0, tier="rule", detail="answer too long")

        gold_letter = answer_letter.strip().upper()
        gold_text = choices.get(gold_letter, "").strip()
        valid_letters = {k.strip().upper() for k in choices.keys()} | {gold_letter}

        # Tier 1a: Unambiguous choice letter extraction
        extracted_letter = _extract_choice_letter(pred, valid_letters)
        if extracted_letter is not None:
            is_correct = extracted_letter == gold_letter
            return VerificationResult(
                score=1.0 if is_correct else 0.0,
                tier="rule",
                detail=f"letter={extracted_letter} vs gold={gold_letter}",
            )

        # Tier 1b: Exact normalized option-text match (only if unique among choices)
        norm_pred = _normalize_text(extract_boxed(pred) or pred)
        norm_choices = {k.strip().upper(): _normalize_text(v) for k, v in choices.items() if v.strip()}
        matched_letters = [k for k, v in norm_choices.items() if v and norm_pred == v]
        if len(matched_letters) == 1:
            is_correct = matched_letters[0] == gold_letter
            return VerificationResult(
                score=1.0 if is_correct else 0.0,
                tier="rule",
                detail=f"exact_option_text={matched_letters[0]} vs gold={gold_letter}",
            )

        # Tier 2: 72B LLM Judge fallback with full option text so Judge knows what the letter means
        if not self.enable_llm_judge:
            return VerificationResult(score=0.0, tier="rule", detail="no_rule_match_and_judge_disabled")

        standard_answer = f"{gold_letter}. {gold_text}" if gold_text else gold_letter
        options_str = "\n".join(f"{k}. {v}" for k, v in sorted(choices.items()))
        full_question = f"{question}\nOptions:\n{options_str}" if choices else question
        return self._call_vqa_judge(pred=pred, standard_answer=standard_answer, question=full_question)

    def verify_open_vqa(
        self,
        pred_answer: str,
        ground_truth: str,
        question: str,
        max_answer_chars: int = 1000,
    ) -> VerificationResult:
        """Verify open-ended VQA answers (used for RL training vstar/chart splits)."""
        pred = pred_answer.strip()
        if not pred:
            return VerificationResult(score=0.0, tier="empty", detail="empty prediction")
        if len(pred) >= max_answer_chars:
            return VerificationResult(score=0.0, tier="rule", detail="answer too long")

        norm_pred = _normalize_text(extract_boxed(pred) or pred)
        norm_gt = _normalize_text(ground_truth)

        # Tier 1a: Exact normalized equality
        if norm_pred and norm_pred == norm_gt:
            return VerificationResult(score=1.0, tier="rule", detail="exact_normalized_match")

        # Tier 1b: Single-letter ground truth (e.g., ArxivQA/Chart MCQ stored in DeepEyes-47k)
        if re.fullmatch(r"[a-f]", norm_gt):
            extracted = _extract_choice_letter(pred, {"A", "B", "C", "D", "E", "F"})
            if extracted is not None:
                return VerificationResult(
                    score=1.0 if extracted.lower() == norm_gt else 0.0,
                    tier="rule",
                    detail=f"single_letter={extracted} vs gold={norm_gt.upper()}",
                )

        # Tier 1c: Strict Yes/No fast path (supports both bare "yes"/"no" and sentence GTs like "No, the car is not...")
        gt_yn_m = re.match(r"^(yes|no)\b", norm_gt)
        pred_yn_m = re.match(r"^(yes|no)\b", norm_pred)
        if gt_yn_m and pred_yn_m:
            gt_yn = gt_yn_m.group(1)
            pred_yn = pred_yn_m.group(1)
            if pred_yn != gt_yn:
                return VerificationResult(
                    score=0.0,
                    tier="rule",
                    detail=f"yes_no_contradict={pred_yn} vs gold={gt_yn}",
                )
            if norm_pred in {"yes", "no"}:
                return VerificationResult(
                    score=1.0,
                    tier="rule",
                    detail=f"yes_no={pred_yn} vs gold={gt_yn}",
                )

        # Tier 2: 72B Judge fallback
        if not self.enable_llm_judge:
            return VerificationResult(score=0.0, tier="rule", detail="no_rule_match_and_judge_disabled")

        return self._call_vqa_judge(pred=pred, standard_answer=ground_truth, question=question)

    def verify_math(
        self,
        pred_answer: str,
        ground_truth: str,
        question: str,
    ) -> VerificationResult:
        """Verify math answers with math_verify Tier 1 + 72B Judge Tier 2."""
        pred = pred_answer.strip()
        if not pred:
            return VerificationResult(score=0.0, tier="empty", detail="empty prediction")

        boxed = extract_boxed(pred)
        candidate = boxed if boxed is not None else pred

        norm_cand = _normalize_text(candidate)
        norm_gt = _normalize_text(ground_truth)
        if norm_cand and norm_cand == norm_gt:
            return VerificationResult(score=1.0, tier="rule", detail="exact_math_match")

        # Strict Yes/No fast path for boolean reasoning questions
        if norm_gt in {"yes", "no"} and norm_cand in {"yes", "no"}:
            return VerificationResult(
                score=1.0 if norm_cand == norm_gt else 0.0,
                tier="rule",
                detail=f"math_yes_no={norm_cand} vs gold={norm_gt}",
            )

        # Strict bare-number fast path (avoids wasting 72B Judge on clearly unequal plain numbers like 8 vs -4)
        cand_clean = candidate.strip().replace(",", "")
        gt_clean = ground_truth.strip().replace(",", "")
        num_pat = r"^[-+]?(?:\d+(?:\.\d+)?|\.\d+)$"
        if re.fullmatch(num_pat, cand_clean) and re.fullmatch(num_pat, gt_clean):
            try:
                diff = abs(float(cand_clean) - float(gt_clean))
                if diff <= 1e-6:
                    return VerificationResult(score=1.0, tier="rule", detail="exact_numeric_match")
                return VerificationResult(
                    score=0.0,
                    tier="rule",
                    detail=f"numeric_mismatch={cand_clean} vs {gt_clean}",
                )
            except ValueError:
                pass

        if math_parse is not None and math_verify_fn is not None:
            try:
                if math_verify_fn(math_parse(ground_truth), math_parse(candidate)):
                    return VerificationResult(score=1.0, tier="math_verify", detail="symbolic_match")
            except Exception:
                pass

        if not self.enable_llm_judge:
            return VerificationResult(score=0.0, tier="math_verify", detail="symbolic_mismatch_and_judge_disabled")

        return self._call_math_judge(pred=candidate, ground_truth=ground_truth, question=question)

    def _call_vqa_judge(self, pred: str, standard_answer: str, question: str) -> VerificationResult:
        prompt = VQA_JUDGE_TEMPLATE.format(
            question=question,
            standard_answer=standard_answer,
            model_answer=pred,
        )
        client, model_name = self._get_client()
        last_err = ""
        for _ in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=16,
                    seed=random.randint(0, 1_000_000),
                )
                text = (resp.choices[0].message.content or "").strip()
                parsed = text.split("Judgement:")[-1].strip() if "Judgement:" in text else text
                if parsed.startswith("1") or ("1" in parsed and "0" not in parsed):
                    return VerificationResult(score=1.0, tier="llm_judge", detail=f"judge={text!r}")
                if parsed.startswith("0") or ("0" in parsed and "1" not in parsed):
                    return VerificationResult(score=0.0, tier="llm_judge", detail=f"judge={text!r}")
                return VerificationResult(score=0.0, tier="llm_judge", detail=f"unparsed_judge={text!r}")
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
        return VerificationResult(score=0.0, tier="llm_judge", detail=f"judge_error={last_err}")

    def _call_math_judge(self, pred: str, ground_truth: str, question: str) -> VerificationResult:
        prompt = MATH_VERIFY_PROMPT.format(query=question, gold_ans=ground_truth, pred_ans=pred)
        client, model_name = self._get_client()
        last_err = ""
        for _ in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=64,
                    seed=random.randint(0, 1_000_000),
                )
                text = (resp.choices[0].message.content or "").strip()
                judgement = text.split("## Equivalence Judgement")[-1].lower()
                if "true" in judgement and "false" not in judgement:
                    return VerificationResult(score=1.0, tier="llm_judge", detail=f"math_judge=TRUE")
                return VerificationResult(score=0.0, tier="llm_judge", detail=f"math_judge={text[:80]!r}")
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
        return VerificationResult(score=0.0, tier="llm_judge", detail=f"math_judge_error={last_err}")
