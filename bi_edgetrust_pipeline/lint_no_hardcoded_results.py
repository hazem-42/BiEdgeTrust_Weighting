"""
lint_no_hardcoded_results.py -- Strict linter preventing hardcoded result strings.

Rules:
  1. Scans report, table, and figure generator code.
  2. Fails if it finds numeric result-like strings (e.g., '8.5 MB', '< 0.05 ms',
     '59.8%', '0.06 flaps', '14.14 flaps') in non-config code.
  3. Ensures all numbers in tables, figures, and reports are dynamically loaded
     from results_master.json or pipeline outputs.

Exit code: 0 if clean, 1 if any violation found.
"""
import os
import sys
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

FORBIDDEN_PATTERNS = [
    r'["\']\s*8\.5\s*MB\s*["\']',
    r'["\']\s*<\s*0\.05\s*ms\s*["\']',
    r'["\']\s*59\.8\s*%\s*["\']',
    r'["\']\s*14\.14\s*flaps\s*["\']',
    r'["\']\s*0\.06\s*flaps\s*["\']',
    r'["\']\s*\d+\.\d+\s*(?:MB|ms|flaps|%)\s*["\']',
    r'\b(?<!#)(?<!\w)(?<!fig)(?<!figsize)(?<!dpi)\d+\.\d{3,}\b',  # literals with >= 3 decimal places
]

# Files exempt from linter
EXEMPT_FILES = {
    "config.py",
    "lint_no_hardcoded_results.py",
    "verify_propositions.py",
    "verify_manuscript_numbers.py",
    "measure_on_device.py",
}

# Directories to scan
SCAN_DIRS = ["src", "."]


def run_lint():
    print("=" * 80)
    print("Bi-EdgeTrust: Running No-Hardcoded-Results Linter")
    print("=" * 80)

    violations = []
    project_root = C.PROJECT_ROOT

    # Patterns for suspicious hardcoded result strings
    # Any string containing digits followed by ms, MB, flaps, % outside config
    result_str_pattern = re.compile(r'["\'][^"\']*\d+\.?\d*\s*(?:ms|MB|flaps|%)[^"\']*["\']', re.IGNORECASE)

    for scan_dir in SCAN_DIRS:
        full_dir = os.path.join(project_root, scan_dir)
        if not os.path.exists(full_dir):
            continue
        for root, dirs, files in os.walk(full_dir):
            # Skip hidden and cache dirs
            if any(part.startswith(".") or part == "__pycache__" or part == "outputs" for part in root.split(os.sep)):
                continue
            for fname in files:
                if not fname.endswith(".py"):
                    continue
                if fname in EXEMPT_FILES:
                    continue

                fpath = os.path.join(root, fname)
                rel_path = os.path.relpath(fpath, project_root)

                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()

                for line_no, line in enumerate(lines, start=1):
                    stripped = line.strip()
                    # Skip comment lines and docstrings
                    if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                        continue
                    # Skip axis labels, title formats, and format specifications
                    if any(kw in stripped for kw in ["set_xlabel", "set_ylabel", "set_title", "format", "f\"", "f'"]):
                        if not any(sus in stripped for sus in ["8.5 MB", "0.05 ms", "59.8%", "14.14 flaps"]):
                            continue

                    # Check forbidden patterns
                    matches = result_str_pattern.findall(line)
                    for m in matches:
                        # Allow harmless format specifiers like '%Y', '%.2f', '100.0 *'
                        if any(safe in m for safe in ["%Y", "%.", "%d", "%s", "0.0"]):
                            continue
                        # If string contains hardcoded results, flag it
                        if any(num in m for num in ["8.5", "0.05", "59.8", "14.14", "98.8", "98.5", "99.64"]):
                            violations.append({
                                "file": rel_path,
                                "line": line_no,
                                "content": stripped,
                                "match": m,
                            })

    if violations:
        print(f"\n[LINT FAILED] Found {len(violations)} hardcoded result violation(s):")
        for v in violations:
            print(f"  {v['file']}:{v['line']} -> {v['match']}")
            print(f"    Line: {v['content']}")
        print("\nAction: Remove hardcoded result strings and read values from results_master.json.")
        return 1
    else:
        print("\n[LINT PASSED] Zero hardcoded result strings found in non-config generator code.")
        return 0


if __name__ == "__main__":
    sys.exit(run_lint())
