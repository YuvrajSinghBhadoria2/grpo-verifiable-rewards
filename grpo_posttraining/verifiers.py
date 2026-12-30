import re
import ast
import subprocess
import tempfile
import os


def extract_boxed(text: str):
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    if m:
        return m.group(1).strip()
    m = re.search(r"####\s*(.+)", text)
    if m:
        return m.group(1).strip()
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


def normalize_number(s: str):
    if s is None:
        return None
    s = s.replace(",", "").replace("%", "").replace("$", "").strip()
    s = s.rstrip(".").strip()
    try:
        return float(s)
    except Exception:
        try:
            return float(ast.literal_eval(s))
        except Exception:
            return None


def math_correct(prediction: str, ground_truth) -> bool:
    ans = extract_boxed(prediction)
    if ans is None:
        return False
    target_text = extract_boxed(str(ground_truth))
    if target_text is None:
        target_text = str(ground_truth).strip()
    pa = normalize_number(ans)
    gt = normalize_number(target_text)
    if pa is not None and gt is not None:
        return abs(pa - gt) < 1e-6
    return ans.strip().lower() == target_text.strip().lower()


def format_ok(text: str) -> bool:
    return ("\\boxed" in text) or ("####" in text) or ("<answer>" in text)


def run_code_solution(solution: str, tests: str, timeout: int = 5) -> bool:
    src = solution + "\n" + tests
    fd, path = tempfile.mkstemp(suffix=".py")
    os.close(fd)
    try:
        with open(path, "w") as f:
            f.write(src)
        proc = subprocess.run(
            ["python3", path], capture_output=True, text=True, timeout=timeout
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        if os.path.exists(path):
            os.unlink(path)
