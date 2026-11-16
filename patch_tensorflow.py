"""Patch TensorFlow .pyd imports blocked by Windows Application Control.

Scans all Python files under the TensorFlow package for direct imports of
_pywrap_* modules (which are .pyd native DLLs) and wraps them in try/except
so that TensorFlow can still load for inference even when profiler/analyzer
DLLs are blocked by WDAC/AppLocker.
"""

import os
import re
import sys

TF_ROOT = os.path.join(
    os.path.dirname(sys.executable),
    "..", "Lib", "site-packages", "tensorflow"
)
TF_ROOT = os.path.normpath(TF_ROOT)

ALREADY_PATCHED_MARKER = "# PATCHED_BY_ESI"
patched_count = 0
skipped_count = 0

# trace.py is already patched manually, skip it
SKIP_FILES = {"trace.py"}


def patch_file(filepath):
    global patched_count, skipped_count

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    if ALREADY_PATCHED_MARKER in content:
        skipped_count += 1
        return

    # Match lines like:
    #   from tensorflow.xxx import _pywrap_something
    #   from tensorflow.xxx import _pywrap_something as alias
    pattern = r'^(from\s+\S+\s+import\s+(_pywrap_\w+)(?:\s+as\s+(\w+))?)$'

    lines = content.split('\n')
    new_lines = []
    changed = False

    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(pattern, line)
        if m:
            full_import = m.group(1)
            module_name = m.group(2)
            alias = m.group(3) or module_name
            indent = len(line) - len(line.lstrip())
            ind = " " * indent

            new_lines.append(f"{ind}try:  {ALREADY_PATCHED_MARKER}")
            new_lines.append(f"{ind}    {full_import}")
            new_lines.append(f"{ind}except (ImportError, OSError):")
            new_lines.append(f"{ind}    {alias} = None")
            changed = True
        else:
            new_lines.append(line)
        i += 1

    if changed:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write('\n'.join(new_lines))
        patched_count += 1
        print(f"  PATCHED: {filepath}")


print(f"Scanning TensorFlow at: {TF_ROOT}")
for root, dirs, files in os.walk(TF_ROOT):
    for fname in files:
        if fname.endswith(".py") and fname not in SKIP_FILES:
            filepath = os.path.join(root, fname)
            try:
                with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                if "_pywrap_" in content and "import _pywrap_" in content:
                    patch_file(filepath)
            except Exception as e:
                print(f"  ERROR reading {filepath}: {e}")

print(f"\nDone. Patched {patched_count} files, skipped {skipped_count} already-patched.")
