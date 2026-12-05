import re
import json
import os
from fractions import Fraction
from decimal import Decimal
from typing import Optional
import httpx
import time
from openai import OpenAI

from reward.base_reward_calculator import BaseRewardCalculator


# Initialize OpenAI client for LLM-based reward calculation
openai_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
    base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1"),
    http_client=httpx.Client(verify=False)
)


class GoogleandPythonRewardCalculator(BaseRewardCalculator):
    """Reward calculator using LLM-based semantic matching."""

    @staticmethod
    def __llm_judge(pred: str, gold: str) -> float:
        """Content reward, call OpenAI GPT to judge if pred and gold are semantically consistent."""
        prompt = (
            f"Predicted Answer: {pred}\n"
            f"Expected Answer: {gold}\n"
            "Determine if the predicted answer is semantically correct (case-insensitive). "
            'Reply **only** a JSON object in the format: {"correct": 0} or {"correct": 1} '
            "Do not include any additional text or markdown formatting."
        )
        try:
            t0_sum = time.perf_counter()
            resp = openai_client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-oss"),
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=int(os.getenv("REWARD_LLM_JUDGE_MAX_TOKENS", "32")),
                temperature=0
            )
            t1_sum = time.perf_counter()
            print(f"LLM JUDGE took {t1_sum-t0_sum:.3f}s")
            
            raw = resp.choices[0].message.content.strip()
            print("[DEBUG] LLM raw return:", raw)
            
            # Handle special formatting
            raw = re.split(r'<\|start\|>assistant<\|channel\|>final<\|message\|>', raw)[-1]
            text = raw.split(r'<\|end\|>')[0]
            text = text.strip()
            text = re.sub(r'^```json\s*', '', text, flags=re.I)
            text = re.sub(r'^```\s*', '', text)
            text = re.sub(r'\s*```\s*$', '', text)
            data = json.loads(text)["correct"]
            return float(data)

        except Exception as e:
            print(f"[DEBUG] LLM judge error: {e}")
            return 0.0

    @staticmethod
    def extract_output(output_str: str) -> str:
        """Extract output from the response string."""
        return output_str

    @staticmethod
    def _extract_boxed(text: str) -> Optional[str]:
        """Extract the last LaTeX \\boxed{...} answer, allowing simple nesting."""
        marker = r"\boxed{"
        start = text.rfind(marker)
        if start < 0:
            return None

        i = start + len(marker)
        depth = 1
        out = []
        while i < len(text):
            ch = text[i]
            if ch == "{":
                depth += 1
                out.append(ch)
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return "".join(out).strip()
                out.append(ch)
            else:
                out.append(ch)
            i += 1
        return None

    @classmethod
    def _extract_final_answer(cls, text: str) -> str:
        """Prefer explicit final-answer wrappers, then fall back to boxed answers."""
        if not text:
            return ""

        answer_matches = re.findall(
            r"<ANSWER>\s*(.*?)\s*</ANSWER>",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if answer_matches:
            return answer_matches[-1].strip()

        boxed = cls._extract_boxed(text)
        if boxed:
            return boxed.strip()

        # Qwen-family and other chat models often emit unboxed final answers
        # despite strict prompts. Support explicit final-answer labels before
        # falling back to short atomic last lines.
        label_patterns = [
            r"(?:final\s+answer|answer|final)\s*(?:is|:|=)\s*(.+)",
            r"(?:答案|最终答案|结果)\s*(?:是|为|:|：)?\s*(.+)",
        ]
        for pattern in label_patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            if matches:
                candidate = matches[-1].strip()
                candidate = re.split(r"(?:\n|$)", candidate, maxsplit=1)[0].strip()
                candidate = candidate.strip("。.;；")
                boxed_candidate = cls._extract_boxed(candidate)
                return (boxed_candidate or candidate).strip()

        nonempty_lines = [line.strip() for line in text.splitlines() if line.strip()]
        if nonempty_lines:
            last = nonempty_lines[-1].strip()
            last = re.sub(r"^(?:assistant|final|answer)\s*[:：]\s*", "", last, flags=re.I)
            last = last.strip("。.;；")
            if cls._looks_like_atomic_answer(last):
                return last

        return ""

    @staticmethod
    def _looks_like_atomic_answer(text: str) -> bool:
        text = text.strip().strip("$")
        if not text or len(text) > 120:
            return False
        patterns = [
            r"[-+]?\d+(?:\.\d+)?",
            r"[-+]?\d+/\d+",
            r"\\frac\{[^{}]+\}\{[^{}]+\}",
            r"\[?\s*[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+\s*\]?",
            r"[-+]?\d+\\frac\{[^{}]+\}\{[^{}]+\}",
        ]
        return any(re.fullmatch(pattern, text) for pattern in patterns)

    @staticmethod
    def _strip_answer_wrappers(text: str) -> str:
        text = str(text).strip()
        text = re.sub(r"^\\boxed\{(.+)\}$", r"\1", text)
        text = re.sub(r"^\\\((.+)\\\)$", r"\1", text)
        text = text.strip().strip("$").strip()
        text = text.strip("。.;；")
        return text

    @classmethod
    def _normalize_scalar(cls, value) -> str:
        text = cls._strip_answer_wrappers(value)
        text = re.sub(r"^```(?:json|text)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = re.sub(r"\\(?:mathrm|text)\{([^{}]*)\}", r"\1", text)
        text = text.replace("\\,", "")
        text = re.sub(r"\s+", "", text)
        text = text.rstrip(".")

        frac_match = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", text)
        if frac_match:
            text = f"{frac_match.group(1)}/{frac_match.group(2)}"

        try:
            # Decimal handles 0.0 vs 0 and Fraction handles rational strings.
            return str(Fraction(Decimal(text)))
        except Exception:
            pass
        try:
            return str(Fraction(text))
        except Exception:
            return text.lower()

    @classmethod
    def _normalize_list(cls, value) -> Optional[tuple[str, ...]]:
        text = cls._strip_answer_wrappers(value)
        text = text.strip("[](){}")
        if "," not in text:
            return None
        parts = [part.strip() for part in text.split(",") if part.strip()]
        if len(parts) < 2:
            return None
        return tuple(cls._normalize_scalar(part) for part in parts)

    @staticmethod
    def _normalize_answer(value) -> str:
        text = str(value).strip()
        text = re.sub(r"^```(?:json|text)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
        text = text.strip("$")
        text = text.strip()
        text = re.sub(r"\\(?:mathrm|text)\{([^{}]*)\}", r"\1", text)
        text = text.replace("\\,", "")
        text = text.replace(",", "")
        text = re.sub(r"\s+", "", text)
        text = text.rstrip(".")
        return text.lower()

    @classmethod
    def _exact_match(cls, pred, expected) -> bool:
        pred_list = cls._normalize_list(pred)
        expected_list = cls._normalize_list(expected)
        if pred_list is not None or expected_list is not None:
            return pred_list == expected_list

        pred_norm = cls._normalize_answer(pred)
        expected_norm = cls._normalize_answer(expected)
        if not pred_norm or not expected_norm:
            return False
        if pred_norm == expected_norm:
            return True

        # Common LaTeX fraction output, e.g. \frac{3}{4}.
        frac_match = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", pred_norm)
        if frac_match:
            pred_norm = f"{frac_match.group(1)}/{frac_match.group(2)}"
        frac_match = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", expected_norm)
        if frac_match:
            expected_norm = f"{frac_match.group(1)}/{frac_match.group(2)}"

        try:
            return Fraction(pred_norm) == Fraction(expected_norm)
        except Exception:
            return False

    @classmethod
    def _verify_correction(cls, extracted_output, identity: dict) -> float:
        """Verify correctness by extracting answer and comparing with ground truth."""
        pred = cls._extract_final_answer(extracted_output)
        expected = str(identity)

        print("[REWARD] identity:", identity)
        print("[REWARD] pred:", pred)

        if cls._exact_match(pred, expected):
            print("[REWARD] exact_match: 1")
            return 1.0

        a_score = cls.__llm_judge(pred, expected) if pred else 0.0
        total_reward = a_score
        print("[REWARD] total_reward:", total_reward)
        return total_reward
