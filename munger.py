"""Bundles your CSC 411/511 Final Project repository into one .txt file for submission.

Run this from the TOP FOLDER of your project repository:

    python3 munger.py

It asks for your student ID, your name and your course (411 or 511), then writes

    <ID>_<Name>_final_bundle.txt

containing your git commit history, your project tree, a manifest of your
data files with their SHA-256 checksums, and the contents of every source,
test, results and documentation file in your project. Upload that file to
Part B of the Final Project on Canvas every day you work (on Day 1, to Part A
as well); the last one uploaded before you start the quiz is graded.

DO NOT MODIFY THIS FILE. Every bundle records the SHA-256 of the script that
produced it, and that digest is checked against the published one when your
submission is graded. A modified munger is treated as a submission integrity
problem, not a clever workaround.

What goes where:
  - Source, tests, notes and results (.py, .cpp, .h, .md, .txt, .csv, ...) are
    copied into the bundle. Text files larger than MAX_TEXT_BYTES are cut to
    their first and last lines, with a marker saying how much was left out,
    and their checksum is recorded in the data manifest.
  - Jupyter notebooks are copied with their outputs removed.
  - MERL .binary files and other binary data are never copied; their size and
    checksum go in the data manifest.
  - Images, PDFs and videos are listed under FILES NOT BUNDLED. A plot cannot
    be graded from an image: the CSV behind it is what is read.

It is still your responsibility to open the bundle and confirm your work is in
it before you upload. If this script misses something your project needs
included, email the instructor - do not edit the script.
"""

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime

# Text files copied into the bundle.
TEXT_EXTENSIONS = {
    '.nnw',
    '.py', '.ipynb', '.cpp', '.cc', '.cxx', '.c', '.h', '.hpp',
    '.md', '.txt', '.csv', '.tsv', '.json', '.toml', '.cfg', '.ini',
    '.yml', '.yaml', '.sh', '.bat', '.log', '.svg',
}
TEXT_NAMES = {'Makefile', 'makefile', 'CMakeLists.txt', 'requirements.txt', '.gitignore', 'VERSION'}

# Binary data: checksummed in the manifest, never copied.
DATA_EXTENSIONS = {'.binary', '.npy', '.npz', '.pkl', '.pickle', '.bin', '.dat', '.h5'}

IGNORE_DIRS = {
    '.git', '.idea', '.vscode', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.ruff_cache', '.ipynb_checkpoints', 'venv', '.venv', 'env', 'node_modules',
    'build', 'cmake-build-debug', 'cmake-build-release',
}

FRAMEWORKS = ('torch', 'tensorflow', 'keras', 'jax', 'sklearn', 'scikit_learn', 'flax', 'theano', 'mxnet')
FRAMEWORK_RE = re.compile(r'^\s*(?:import|from)\s+(' + '|'.join(FRAMEWORKS) + r')\b', re.M)

# Starter files students must not change. A changed one is bundled in full and reported.
DO_NOT_MODIFY = {'munger.py', 'conftest.py', 'src/nn_diagram.py', 'src/brdf_inputs.py', 'src/export_model.py',
                 'renderer/brdf_render.cpp', 'tests/test_provided.py', 'brdf/MERL-SHA256.txt'}

MAX_TEXT_BYTES = 200 * 1024      # larger text files are truncated
HEAD_LINES, TAIL_LINES = 60, 20  # kept from a truncated file
WARN_BUNDLE_BYTES = 1536 * 1024  # warn above this total


def clean_string(text):
    """Removes special characters to create a safe filename."""
    return re.sub(r'[^a-zA-Z0-9]', '_', text.strip())


def is_bundle(filename):
    """True for any bundle this script has produced, so a re-run never includes an old one."""
    return filename.endswith('_bundle.txt')


def sha256_file(path):
    """SHA-256 of a file, read in chunks so large data files do not fill memory."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def self_digest():
    """SHA-256 of this script, so a grader can confirm it was not modified."""
    try:
        return sha256_file(os.path.abspath(__file__))
    except OSError as e:
        return f"[could not hash munger.py: {e}]"


def kind_of(name):
    """'text', 'data' or 'other' for a file name."""
    ext = os.path.splitext(name)[1].lower()
    if name in TEXT_NAMES or ext in TEXT_EXTENSIONS:
        return 'text'
    if ext in DATA_EXTENSIONS:
        return 'data'
    return 'other'


def walk(root_dir):
    """Every file in the project, as (path, relative path), skipping hidden and ignored folders."""
    for current, dirs, files in os.walk(root_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d not in IGNORE_DIRS)
        for name in sorted(files):
            if is_bundle(name) or (name.startswith('.') and name not in TEXT_NAMES):
                continue
            path = os.path.join(current, name)
            yield path, os.path.relpath(path, root_dir)


def generate_tree(dir_path, prefix=""):
    """The directory structure as text, with file sizes."""
    lines = []
    try:
        items = sorted(os.listdir(dir_path))
    except PermissionError:
        return ""
    items = [i for i in items if not is_bundle(i)
             and not (i.startswith('.') and i not in TEXT_NAMES)
             and not (os.path.isdir(os.path.join(dir_path, i)) and (i in IGNORE_DIRS or i.startswith('.')))]
    for n, item in enumerate(items):
        path = os.path.join(dir_path, item)
        last = n == len(items) - 1
        if os.path.isdir(path):
            lines.append(f"{prefix}{'└── ' if last else '├── '}{item}/")
            sub = generate_tree(path, prefix + ('    ' if last else '│   '))
            if sub:
                lines.append(sub)
        else:
            lines.append(f"{prefix}{'└── ' if last else '├── '}{item}  ({human(os.path.getsize(path))})")
    return "\n".join(lines)


def human(size):
    """A file size for people."""
    for unit in ('B', 'KB', 'MB', 'GB'):
        if size < 1024 or unit == 'GB':
            return f"{size:.0f} {unit}" if unit == 'B' else f"{size:.1f} {unit}"
        size /= 1024


def git(root_dir, *args):
    """Output of a git command, or None if git or the repository is unavailable."""
    try:
        r = subprocess.run(['git', *args], cwd=root_dir, capture_output=True, text=True, timeout=30)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_section(root_dir):
    """Commit summary, uncommitted changes, and the full log."""
    if not os.path.isdir(os.path.join(root_dir, '.git')):
        return ("[No .git directory found here. Run this script from your repository's top folder.\n"
                " Your commit history is graded and cannot be credited without one.]\n"), False
    log = git(root_dir, 'log', '--date=short', '--pretty=format:%h  %ad  %an  %s')
    if not log or not log.strip():
        return "[Git repository found, but it has no commits.]\n", False
    rows = log.strip().splitlines()
    dates = sorted({r.split()[1] for r in rows})
    authors = sorted({r.split('  ')[2] for r in rows if len(r.split('  ')) > 2})
    out = [f"Commits: {len(rows)}   Distinct days: {len(dates)}   "
           f"First: {dates[0]}   Last: {dates[-1]}",
           f"Authors: {', '.join(authors)}", ""]
    status = git(root_dir, 'status', '--porcelain') or ''
    dirty = [ln for ln in status.splitlines() if ln.strip() and not is_bundle(ln.split()[-1])]
    if dirty:
        out.append("UNCOMMITTED CHANGES (not in your commit history):")
        out.extend(f"  {ln}" for ln in dirty[:40])
        if len(dirty) > 40:
            out.append(f"  ... and {len(dirty) - 40} more")
        out.append("")
    out.append(log.strip())
    return "\n".join(out) + "\n", bool(dirty)


def read_digest_list(path):
    """{sha256: path} from a sha256sum-style list, or {} if the file is missing."""
    known = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8', errors='replace') as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and len(parts[0]) == 64 and not line.startswith('#'):
                    known[parts[0]] = parts[1]
    return known


def provided_checksums(root_dir):
    """Digests of the starter's own files (CHECKSUMS.txt), as {sha256: path}."""
    return read_digest_list(os.path.join(root_dir, 'CHECKSUMS.txt'))


def merl_checksums(root_dir):
    """Digests of the 100 official MERL materials (brdf/MERL-SHA256.txt), as {sha256: path}."""
    return read_digest_list(os.path.join(root_dir, 'brdf', 'MERL-SHA256.txt'))


def strip_notebook(path):
    """A notebook's cells as plain text, outputs removed."""
    try:
        with open(path, encoding='utf-8') as f:
            nb = json.load(f)
    except (OSError, ValueError) as e:
        return f"[Could not read notebook: {e}]\n"
    out = []
    for n, cell in enumerate(nb.get('cells', []), 1):
        source = cell.get('source', '')
        source = ''.join(source) if isinstance(source, list) else source
        out.append(f"# %% [{cell.get('cell_type', 'cell')} {n}]\n{source.rstrip()}\n")
    return "\n".join(out) + "\n[outputs removed by munger.py]\n"


def read_text(path, size):
    """A text file's contents, truncated above MAX_TEXT_BYTES. Returns (text, truncated)."""
    if path.endswith('.ipynb'):
        return strip_notebook(path), False
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        if size <= MAX_TEXT_BYTES:
            return f.read(), False
        lines = f.readlines()
    if len(lines) <= HEAD_LINES + TAIL_LINES:
        text = ''.join(lines)
        return text[:MAX_TEXT_BYTES] + f"\n[... truncated by munger.py at {MAX_TEXT_BYTES} bytes ...]\n", True
    cut = len(lines) - HEAD_LINES - TAIL_LINES
    return (''.join(lines[:HEAD_LINES])
            + f"[... {cut} lines ({len(lines)} in total) left out by munger.py; "
              f"the full file's SHA-256 is in the DATA MANIFEST ...]\n"
            + ''.join(lines[-TAIL_LINES:])), True


def ask_course():
    """411 or 511, or None if the answer was unusable."""
    print("\nWhich course are you enrolled in?")
    print("  1. CSC 411")
    print("  2. CSC 511")
    choice = input("Enter 1 or 2: ").strip()
    return {'1': '411', '2': '511', '411': '411', '511': '511'}.get(choice)


def starter_version(root_dir):
    """The starter version from the VERSION file, if it is still there."""
    try:
        with open(os.path.join(root_dir, 'VERSION'), encoding='utf-8') as f:
            return f.read().strip() or 'unknown'
    except OSError:
        return 'VERSION file missing'


def environment():
    """Python, platform and numpy versions, without importing numpy."""
    try:
        from importlib.metadata import version
        numpy = version('numpy')
    except Exception:
        numpy = 'not installed'
    return f"Python {platform.python_version()} | {platform.system()} {platform.machine()} | numpy {numpy}"


def main():
    print("=== CSC 411/511 Final Project Bundler ===")
    student_id = input("Enter your Student ID: ").strip()
    student_name = input("Enter your First and Last Name: ").strip()
    if not student_id or not student_name:
        print("Error: Name and ID are required.")
        return 1
    course = ask_course()
    if course is None:
        print("Error: enter 1 for CSC 411 or 2 for CSC 511.")
        return 1

    root_dir = os.getcwd()
    output_filename = f"{clean_string(student_id)}_{clean_string(student_name)}_final_bundle.txt"
    known = provided_checksums(root_dir)
    starter = {p: d for d, p in known.items()}          # starter path -> its digest
    official = merl_checksums(root_dir)

    bundled, manifest, skipped, frameworks = [], [], [], []
    unchanged, modified = [], []
    for path, rel in walk(root_dir):
        size = os.path.getsize(path)
        kind = kind_of(os.path.basename(path))
        posix = rel.replace(os.sep, '/')
        if kind == 'text' and posix in starter:
            if sha256_file(path) == starter[posix]:
                unchanged.append(posix)                    # the grader has it already
                continue
            if posix in DO_NOT_MODIFY:
                modified.append(posix)
        if kind == 'text':
            text, truncated = read_text(path, size)
            bundled.append((rel, text, truncated))
            if truncated:
                manifest.append((rel, size, path, 'text, truncated in the bundle'))
            if rel.endswith(('.py', '.ipynb')):
                for m in sorted(set(FRAMEWORK_RE.findall(text))):
                    frameworks.append(f"{rel}: imports {m}")
        elif kind == 'data':
            manifest.append((rel, size, path, 'binary data, not copied'))
        else:
            skipped.append((rel, size))

    history, dirty = git_section(root_dir)
    sections = []
    sections.append(
        f"STUDENT NAME: {student_name}\n"
        f"STUDENT ID: {student_id}\n"
        f"COURSE: CSC {course}\n"
        f"SUBMISSION: final project\n"
        f"STARTER VERSION: {starter_version(root_dir)}\n"
        f"CREATED: {datetime.now().astimezone().isoformat(timespec='seconds')}\n"
        f"ENVIRONMENT: {environment()}\n"
        f"MUNGER SHA-256: {self_digest()}\n"
        f"FRAMEWORK IMPORTS: {'none found' if not frameworks else '; '.join(frameworks)}\n"
        f"PROVIDED FILES MODIFIED: {'none' if not modified else ', '.join(modified)}\n"
        f"STARTER FILES UNCHANGED (listed, not copied): {', '.join(unchanged) if unchanged else 'none'}\n")
    sections.append("GIT COMMIT HISTORY:\n" + history)
    sections.append("PROJECT STRUCTURE:\n" + generate_tree(root_dir) + "\n")

    lines = ["DATA MANIFEST (checksummed, not copied in full):"]
    if manifest:
        for rel, size, path, note in manifest:
            digest = sha256_file(path)
            if digest in official:
                origin = f"official MERL file {official[digest]}"
            elif digest in known:
                origin = f"provided file {known[digest]}"
            else:
                origin = "not a provided or official MERL file"
            lines.append(f"  {rel}\n      {human(size)}  modified "
                         f"{datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec='seconds')}"
                         f"\n      sha256 {digest}  ({note}; {origin})")
    else:
        lines.append("  (none)")
    sections.append("\n".join(lines) + "\n")

    lines = ["FILES NOT BUNDLED (not readable as text):"]
    if skipped:
        lines.extend(f"  {rel:<52} {human(size):>10}" for rel, size in skipped)
        lines.append("\nThese files are in your project but their contents are not in the bundle.\n"
                     "Plots are graded from the CSV files behind them, not from images.")
    else:
        lines.append("  (none)")
    sections.append("\n".join(lines) + "\n")

    body = ["SOURCE FILES:\n"]
    for rel, text, truncated in bundled:
        notes = [n for n, on in (("truncated", truncated),
                                 ("MODIFIED provided file", rel.replace(os.sep, '/') in modified)) if on]
        body.append(f"--- START FILE: {rel}{' (' + '; '.join(notes) + ')' if notes else ''} ---\n{text}"
                    f"\n--- END FILE: {rel} ---\n")
    sections.append("\n".join(body))

    with open(output_filename, 'w', encoding='utf-8') as out:
        out.write(("\n" + "=" * 40 + "\n\n").join(sections))

    total = os.path.getsize(output_filename)
    own = [r for r, _, _ in bundled if r != os.path.basename(__file__)]
    print(f"\nBundled {len(bundled)} files; {len(unchanged)} unchanged starter files listed by name; "
          f"{len(manifest)} checksummed in the data manifest.")
    print(f"Output saved to: {output_filename} ({human(total)})")
    if modified:
        print("\nWARNING: you changed files that must not be modified:")
        for f in modified:
            print(f"  {f}")
        print("Restore them from the starter zip (or git checkout <file>) and run munger.py again.")
    if frameworks:
        print("\nWARNING: a neural network framework is imported, which the project does not allow:")
        for f in frameworks:
            print(f"  {f}")
    if dirty:
        print("\nWARNING: you have uncommitted changes. Commit them and run munger.py again.")
    if total > WARN_BUNDLE_BYTES:
        print(f"\nWARNING: the bundle is {human(total)}. Check for large text files that do not belong,")
        print("such as copies of your data table outside data/, and remove them from the project.")
    if skipped:
        print(f"\n{len(skipped)} file(s) could NOT be bundled (not readable as text):")
        for rel, _ in skipped[:8]:
            print(f"  {rel}")
        if len(skipped) > 8:
            print(f"  ... and {len(skipped) - 8} more")
    if not own:
        print("\nWARNING: this bundle contains none of your work - only munger.py itself.")
        print("Are you in your project's top folder? Do not submit this bundle.")
        return 1
    print("\nOpen it, skim it, confirm your work is in it, then upload it to")
    print("Part B on Canvas (on Day 1, to Part A as well). Upload a new one every day you work.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
