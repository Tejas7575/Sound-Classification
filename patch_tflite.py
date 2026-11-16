"""Patch TFLite _pywrap_*.py wrapper scripts that use __try_import().

These files raise RuntimeError when native DLLs can't load. We patch them
to silently pass so TensorFlow can still initialize (TFLite features
will be unavailable but the core framework + Keras will work).
"""

import os
import sys
import glob

TF_ROOT = os.path.join(
    os.path.dirname(sys.executable),
    "..", "Lib", "site-packages", "tensorflow"
)
TF_ROOT = os.path.normpath(TF_ROOT)

# Find all _pywrap_*.py files with __try_import pattern
pattern = os.path.join(TF_ROOT, "**", "_pywrap_*.py")
files = glob.glob(pattern, recursive=True)

patched = 0
for filepath in files:
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    if "__try_import" in content and "raise RuntimeError" in content:
        # Replace the RuntimeError raise with a pass
        new_content = content.replace(
            "  raise RuntimeError",
            "  return  # PATCHED: silently skip when DLLs blocked\n  _raise_RuntimeError_disabled = RuntimeError"
        )
        if new_content != content:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(new_content)
            patched += 1
            print(f"  PATCHED: {filepath}")

print(f"\nDone. Patched {patched} TFLite wrapper files.")
