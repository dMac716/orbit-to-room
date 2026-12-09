"""Alert when a drawing image still carries readable text.

    python text_check.py IMAGE [IMAGE ...]

A generic OCR check using the Tesseract command-line program (install it separately). It does not remove or alter anything.
Use it to flag inputs before training or evaluation, because printed labels can give a model information it should not have.
Only counts are printed, never the recognised text. Exit status: 0 no text found, 1 text found, 2 the check could not run.
A clean result does not prove that there is no text: small, stylised or outlined lettering can be missed.
"""
import csv
import io
import shutil
import subprocess
import sys

MIN_CONFIDENCE = 60   # Tesseract word confidence, 0 to 100
MIN_CHARS = 2         # ignore single marks, which drawings produce in large numbers


def count_words(path, min_confidence=MIN_CONFIDENCE, min_chars=MIN_CHARS):
    """Number of word-like tokens that Tesseract reads in one image (sparse-text layout mode)."""
    if shutil.which("tesseract") is None:
        raise RuntimeError("tesseract is not installed")
    run = subprocess.run(["tesseract", str(path), "stdout", "--psm", "11", "tsv"], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError("tesseract could not read the image")
    found = 0
    for row in csv.DictReader(io.StringIO(run.stdout), delimiter="\t", quoting=csv.QUOTE_NONE):
        token = (row.get("text") or "").strip()
        if sum(c.isalnum() for c in token) >= min_chars and float(row.get("conf") or -1) >= min_confidence:
            found += 1
    return found


def main(argv=None):
    paths = argv if argv is not None else sys.argv[1:]
    if not paths:
        print(__doc__)
        return 2
    status = 0
    for number, path in enumerate(paths, start=1):
        try:
            words = count_words(path)
        except RuntimeError as error:
            print(f"image {number}: NOT CHECKED ({error})")
            status = 2
            continue
        print(f"image {number}: " + (f"ALERT, {words} readable word(s): review before use" if words else "no readable text found"))
        if words and status == 0:
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
