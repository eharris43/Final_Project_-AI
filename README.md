# CSC 411/511 — Final Project (Fall 2026): Neural Network Regression on MERL BRDF Data

Starter repository for the CSC 411/511 final project. Starter version: see `VERSION`.

**Start with Part A** in the Canvas module *Final Project (Fall 2026)*: the Day 1 setup, step by
step (section 2 below follows the same steps), then a ten-question check. The project description,
with the requirements, glossary and grading rubric, is a Canvas page that **unlocks when you submit
Part A and pass its check**. This README covers the software, git, the files in this folder, and
how to make and submit your bundle.

This is an **individual** project.

**Contents:** [1. Install the software](#1-what-software-do-you-need-and-how-do-you-install-it) ·
[2. Start](#2-how-do-you-start) · [3. Git](#3-how-do-you-use-git-for-this-project) ·
[4. The files](#4-what-is-in-this-folder) · [5. Make and submit your bundle](#5-how-do-you-make-and-submit-your-bundle) ·
[6. Check your networks with the renderer](#6-how-do-you-check-your-networks-with-the-renderer)

---

## 1. What software do you need, and how do you install it?

Three things: **Python 3.10 or newer** (with numpy, matplotlib and pytest), **a C++ compiler** for
MERL's reader, and **Git**. Follow the section for your computer, then check every tool.

### Windows

The simplest route is **WSL** (Windows Subsystem for Linux), which gives you Ubuntu inside Windows;
then follow the Linux steps below in the Ubuntu terminal.

1. Open PowerShell **as administrator** and run `wsl --install`. Restart when asked.
2. Open **Ubuntu** from the Start menu and create a user name and password.
3. In Ubuntu, follow the **Linux (Ubuntu, Debian, WSL)** steps below.
4. Keep the project inside your Ubuntu home folder (`~/`), not under `/mnt/c/`; it is much faster.
   VS Code's WSL extension opens it directly: run `code .` in the project folder.

If you do not want WSL, install natively instead:

- **Python** from <https://www.python.org/downloads/>. On the first installer screen, check
  **Add python.exe to PATH**. Use `py` or `python` where this README says `python3`.
- **Git for Windows** from <https://git-scm.com/download/win> (the defaults are fine). Use the
  **Git Bash** terminal it installs for the commands below.
- **A C++ compiler:** install MSYS2 from <https://www.msys2.org/>, open the
  "MSYS2 UCRT64" terminal, run `pacman -S mingw-w64-ucrt-x86_64-gcc`, and add
  `C:\msys64\ucrt64\bin` to your Windows PATH.

### macOS

1. Install Apple's command-line tools, which include Git and a C++ compiler (`g++` runs clang):
   ```bash
   xcode-select --install
   ```
2. Install Python 3 from <https://www.python.org/downloads/> (or `brew install python` if you use
   Homebrew).

### Linux (Ubuntu, Debian, WSL)

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip g++ git
```

### Check every tool

```bash
python3 --version     # 3.10 or newer   (Windows native: py --version)
g++ --version
git --version
```

### Python packages, in a virtual environment

Run these in the project folder (after step 2 below). A virtual environment keeps this project's
packages separate from everything else on your computer.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows native: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, matplotlib, pytest
```

Your prompt now starts with `(.venv)`. Activate it again in every new terminal. `No module named
numpy` almost always means it is not active.

---

## 2. How do you start?

These are Part A's Day 1 steps, in the same order. Part A on Canvas has the full detail, with what
you should see after each step. Do them on the day you get the project: **Part A is 5 points, due
Tuesday, November 24 at 11:59 PM**. The Canvas module opens one item at a time: the four Part A
videos open Part A, submitting Part A opens its check, a 10/10 check opens the project description
and the seven Part B videos, and those open Part B. The Final Project quiz is open on **Saturday,
December 12**, from 12:00 AM to 11:59 PM.

1. **Install the software and check it** (section 1).
2. **Tell git who you are**, once per computer (section 3.1).
3. **Unzip the starter.** The folder is already a git repository on branch `main`, with one commit:
   ```bash
   unzip csc411-511-final-project-starter-v1.0.3.zip
   cd csc411-511-final-project-starter
   git log --oneline                # one line: Starter files, version 1.0.3
   ```
4. **Make the default bundle, without changing anything first** (section 5):
   ```bash
   python3 munger.py
   ```
5. **Upload it to Part A** on Canvas (section 5, Step 4). Submitting Part A opens the Part A
   check.
6. **Check in Modules** that the Part A check is unlocked. Do not start the Final Project quiz.
7. **Set up Python and run the provided tests** (section 1, "Python packages"):
   ```bash
   python3 -m pytest tests/test_provided.py
   ```
   `13 failed, 1 passed, 4 errors` is correct today: `src/network.py` is an empty outline, and
   making every provided test pass is your work in Part B.
8. **CSC 511 only: set your course.** `course.txt` says `411`; if you are in CSC 511:
   ```bash
   echo 511 > course.txt
   git commit -am "Set course to 511"
   ```
9. **Download the MERL data** (`BRDFDatabase.zip`, 1.25 GB; about 3.3 GB unzipped) from
   <https://zenodo.org/records/8101681>, as Part A, Step 9 describes. If the download fails, email
   Dr. Hollister at once for a copy.
10. **Copy in MERL's reader and your materials, and compile the reader**: `BRDFRead.cpp` into
    `reader/`, the `.binary` file of each material you train into `brdf/` (CSC 411: 5; CSC 511: 10;
    at least one matte and one shiny; each file is exactly
    34,992,012 bytes):
    ```bash
    g++ -O2 -include cstdio -o reader/brdfread reader/BRDFRead.cpp -lm
    ```
11. **Commit, make your Day 1 bundle, and upload it to Part A:**
    ```bash
    git add -A
    git commit -m "Day 1: environment set up, reader compiled"
    python3 munger.py
    ```
    This is the bundle Part A is graded on: its data manifest shows an official MERL material,
    MERL's reader is in `reader/`, and it has at least two commits.
12. **Pass the Part A check for your course: ten questions, 10 out of 10**, retaken as often as you
    need. That unlocks the project description and the seven Part B video pages. Open each video
    page, in order: that unlocks Part B, where you upload your Day 1 bundle too.

Part A is finished only when both 11 and 12 are done. Then, in Part B:

- **Create your AI log** from the template, and keep it current:
  ```bash
  cp AI_USAGE.template.md AI_USAGE.md
  ```
- **Generate your table** with MERL's reader (see `reader/README.md`):
  ```bash
  ./reader/brdfread brdf/<material>.binary > data/<material>.txt
  ```
- **Draw your network** once it is trained and saved, and open the SVG in a web browser:
  ```bash
  python3 -m src.nn_diagram results/weights.txt results/network.svg
  ```
- **Upload a bundle to Part B every day you work** (section 5).

---

## 3. How do you use git for this project?

Git records snapshots of your project, called **commits**. Your commit history is graded: **at
least 25 commits on at least 8 different days**, each with a message that says what changed.
`munger.py` copies your whole history into your bundle, and quiz questions ask about it.

### 3.1 Once per computer: tell git your name

```bash
git config --global user.name "Your First and Last Name"
git config --global user.email "you@toromail.csudh.edu"
```

This name is what appears on every commit in your log.

### 3.2 The cycle: edit, test, look, add, commit

Do this every time a piece of work runs, typically several times per working session:

```bash
# 1. edit your code, then run the tests that cover it
python3 -m pytest tests/ -v

# 2. see what changed
git status                         # which files changed, and which git is not tracking yet
git diff                           # the changed lines

# 3. choose the files for this commit
git add src/network.py tests/test_gradients.py

# 4. record the snapshot with a message
git commit -m "Backward pass for the hidden layer; gradient check passes at 1e-6"

# 5. look at your history
git log --oneline
```

`git add .` adds every changed file at once. Run `git status` first so you know what that includes.

### 3.3 What makes a good commit?

One piece of work that runs, with a message that says what it does.

| Good | Not useful |
|---|---|
| `Count the negative rows in the table: 0 on the reader's grid` | `update` |
| `Stratified 50/50 split over (theta_in, theta_out), seed 411` | `stuff` |
| `Early stopping with patience 10; stops at epoch 38` | `final` |
| `AI log: suggested sigmoid output was wrong for regression` | `fixed it` |

Commit as you go, not at the end. A history of 25 commits made in the last hour shows that, and
the dates are in your bundle.

### 3.4 What should not be committed?

The starter's `.gitignore` already keeps out the MERL `.binary` files, your generated table in
`data/`, `.venv/` and Python caches. Check with `git status`: those should never appear in it. Do
commit your code, your tests, `results/` (CSV files, `weights.txt`, `network.svg`, plots),
`REPORT.md` and `AI_USAGE.md`.

### 3.5 Weights-file format

The files written by `Network.save()` are UTF-8 JSON text. They store `layer_sizes`,
`hidden_activation`, `input_encoding`, `output_transform`, optional `input_mean` and `input_std`
arrays, and `weights`. Each weight matrix has shape
`(layer_sizes[l+1], layer_sizes[l]+1)`; column zero is the bias weight and the remaining columns
are connections from the preceding layer. `Network.load()` reconstructs the same arrays and
metadata.

### 3.6 How do you see your log the way the grader does?

```bash
git log --date=short --pretty=format:"%h  %ad  %an  %s"
```

This is the format `munger.py` writes into your bundle. Count your commits and days with
`git log --oneline | wc -l` and `git log --date=short --pretty=tformat:%ad | sort -u | wc -l`.

### 3.6 How do you fix common mistakes?

| Situation | Command |
|---|---|
| You forgot a file in the commit you just made | `git add <file>` then `git commit --amend --no-edit` |
| You want to throw away your changes to one file since the last commit | `git restore <file>` |
| You changed a file you must not modify (`munger.py`, `src/nn_diagram.py`, `src/brdf_inputs.py`, `src/export_model.py`, `renderer/brdf_render.cpp`, `tests/test_provided.py`, `conftest.py`) | `git restore <file>` |
| You staged a file you did not mean to | `git restore --staged <file>` |

### 3.7 Can you back up to GitHub?

Yes, to a **private** repository only. A public copy of your project is available to other
students, and the MERL data may not be redistributed. Create an empty private repository on
GitHub, then:

```bash
git remote add origin <the repository URL GitHub shows you>
git push -u origin main
```

After that, `git push` after your commits keeps the backup current. Your bundle, not GitHub, is
what is graded.

---

## 4. What is in this folder?

| File or folder | Your role | What it is |
|---|---|---|
| `src/network.py` | **edit** | Your network. Keep the `Network` class's attributes and methods; the provided tests and the diagram tool use them |
| `src/` (other files) | **add** | Your data loading, splits, training, evaluation |
| `tests/` (other files) | **add** | Your own tests: gradient check, error falling, reshuffling |
| `tracks/` | **add** | Your extension track code and results |
| `results/` | **add** | Error CSVs, plots, `weights.txt`, `network.svg` |
| `REPORT.md` | **edit** | Your report. The headings are the required sections |
| `AI_USAGE.md` | **edit** | Copy from `AI_USAGE.template.md`; keep it current |
| `course.txt` | **edit once** | `411` or `511` |
| `reader/` | copy in, edit the `printf` only | MERL's C++ reader, from the download |
| `brdf/` | copy in | The MERL materials you train, from the download. Not tracked by git |
| `data/` | generated | The table you generate. Not tracked by git |
| `src/nn_diagram.py` | do not modify | Draws your network as SVG by walking its layers |
| `src/brdf_inputs.py` | do not modify | The input encodings; train with `encode()` so the renderer sees what your network saw |
| `src/export_model.py` | do not modify | Writes a trained network to `results/models/<material>.nnw` for the renderer |
| `renderer/brdf_render.cpp` | do not modify | Renders your networks beside the measured materials (section 6) |
| `tests/test_provided.py` | do not modify | The provided tests. All must pass |
| `conftest.py` | do not modify | Lets pytest import `src/` |
| `munger.py` | do not modify | Makes your submission bundle |
| `CHECKSUMS.txt`, `VERSION` | do not modify | SHA-256 of every starter file; the starter version |

Check that the provided files are unchanged:

```bash
sha256sum -c CHECKSUMS.txt        # macOS: shasum -a 256 -c CHECKSUMS.txt
```

`src/network.py`, `REPORT.md` and `course.txt` are files you edit, so their checksums will stop
matching as you work. Windows native, one file at a time: `certutil -hashfile munger.py SHA256`.

---

## 5. How do you make and submit your bundle?

Your **bundle** is one text file made by `munger.py`. It is what your quiz answers are checked
against, so it must hold your committed work. **Upload a new one to Part B every day you work**,
starting with the default bundle on Day 1: the last one you upload before you start the quiz is the
one graded. You cannot run `munger.py` inside LockDown Browser, and once you start the quiz you
cannot leave it until you submit.

### Step 1: Get your project ready

1. Run every test, and make sure the provided ones pass:
   ```bash
   python3 -m pytest tests/ -v
   ```
2. Check that `results/weights.txt` and `results/network.svg` are from your final network.
3. Commit everything, then check that nothing is left:
   ```bash
   git add .
   git commit -m "Final results and report"
   git status                       # should say: nothing to commit, working tree clean
   ```

### Step 2: Run munger.py

From the **top folder** of your project (where `munger.py` is):

```bash
python3 munger.py                  # Windows native: py munger.py
```

It asks three questions. Type your answer and press Enter after each:

```text
=== CSC 411/511 Final Project Bundler ===
Enter your Student ID: 123456789
Enter your First and Last Name: Ada Lovelace

Which course are you enrolled in?
  1. CSC 411
  2. CSC 511
Enter 1 or 2: 1

Bundled 8 files; 13 unchanged starter files listed by name; 2 checksummed in the data manifest.
Output saved to: 123456789_Ada_Lovelace_final_bundle.txt (34.5 KB)

1 file(s) could NOT be bundled (not readable as text):
  results/errors.png

Open it, skim it, confirm your work is in it, then upload it to
Part B on Canvas (on Day 1, to Part A as well). Upload a new one every day you work.
```

What those lines mean:

- **Bundled 8 files**: your own files, copied in full.
- **13 unchanged starter files listed by name**: provided files you have not changed. The grader
  already has them, so only their names go in.
- **2 checksummed in the data manifest**: your MERL material and your table. They are too large
  to copy; their size and SHA-256 go in instead.
- **could NOT be bundled**: images and other non-text files. That is expected for a plot; the CSV
  behind it is what is graded.

### Step 3: Open the bundle and check it

Open `<ID>_<Name>_final_bundle.txt` in any text editor. Check each section:

| Section | Check that |
|---|---|
| Header | Your name, ID and course are right. `FRAMEWORK IMPORTS: none found`. `PROVIDED FILES MODIFIED: none`. `MUNGER SHA-256` matches the digest in the project description's section 9 (Part A's check asks for its first 8 characters) |
| `GIT COMMIT HISTORY` | The commit and day counts at the top meet the requirement (25 commits, 8 days), and your latest commit is there. There is no `UNCOMMITTED CHANGES` list |
| `PROJECT STRUCTURE` | Every file you made is in the tree |
| `DATA MANIFEST` | Every material you trained is there and says `official MERL file ...` |
| `FILES NOT BUNDLED` | Only images and similar files. Nothing you need graded |
| `SOURCE FILES` | Your `src/` code, your tests, `results/` CSV files, `weights.txt`, `network.svg`, `REPORT.md`, `AI_USAGE.md` |

### Step 4: Upload it

On Canvas, in the module *Final Project (Fall 2026)*:

- **Day 1:** upload your default bundle, and later your Day 1 bundle, to **Part A**. Part A is graded
  on the latest bundle uploaded to it by its due date. Once Part B unlocks (after the Part A check and
  the seven Part B video pages), upload your Day 1 bundle there too.
- **Every day after:** upload a new bundle to **Part B**.

Open the assignment, click **Start Assignment** (or **New Attempt**), choose your bundle file, and
click **Submit Assignment**. **The last bundle you upload to Part B before you start the quiz is the
one graded.** Part B's upload closes at 11:59 PM on Friday, December 11, just before the quiz opens. With no Part B bundle by the time the quiz opens, the quiz is checked against your Part
A bundle, which has no implementation: you fail the Final Project, with at most 14.5 out of 100.

### What do munger.py's warnings mean?

| Message | What it means | What to do |
|---|---|---|
| `WARNING: you have uncommitted changes` | Some work is not in a commit. It is in the bundle, but marked uncommitted | `git add .`, `git commit -m "..."`, run `munger.py` again |
| `WARNING: you changed files that must not be modified` | A provided file differs from the starter | `git restore <file>`, run `munger.py` again |
| `WARNING: a neural network framework is imported` | A file imports TensorFlow, PyTorch, Keras, JAX or scikit-learn | Remove it: the project does not allow them |
| `WARNING: this bundle contains none of your work` | You ran it from the wrong folder | `cd` to the project's top folder and run it again |
| `WARNING: the bundle is ... MB` | A large text file is in the project outside `data/` | Move copies of your table into `data/`, or delete them |
| `[No .git directory found here...]` in the bundle | You are not in the repository's top folder, or deleted `.git` | Run it from the folder that holds `.git` |
| `Error: enter 1 for CSC 411 or 2 for CSC 511` | The course answer was not 1 or 2 | Run it again |

**Do not modify `munger.py`.** Every bundle records its SHA-256 digest, which is checked during
grading.

---

## 6. How do you check your networks with the renderer?

A low test error does not guarantee that your network describes the material: the error is an
average, and a highlight in the wrong place costs little of it. The provided renderer shows the
difference. For each material, it shades a sphere lit by one light twice, from the measured MERL
data and from your network, and draws their difference.

### Step 1: tell the network how it sees the data

Set these on your `Network` before you train, and keep them in `save()` and `load()`:

```python
from src.brdf_inputs import encode

net.input_encoding = "isotropic"        # angles, angles_scaled, vectors, isotropic or halfdiff
net.output_transform = "log1p"          # "none" if you train on reflectance itself
X = encode(angles, net.input_encoding)  # angles: (n, 4) columns theta_in phi_in theta_out phi_out
net.input_mean, net.input_std = X.mean(0), X.std(0)   # or leave both None if you do not standardize
```

Train on `(X - input_mean) / input_std` and, with `"log1p"`, on `log(1 + reflectance)`. The
renderer applies exactly the same steps, so it predicts what your training saw.

### Step 2: export each trained network

```bash
python3 -m src.export_model results/weights-blue-acrylic.txt blue-acrylic
```

The second argument is the material's file name without `.binary`. This writes
`results/models/blue-acrylic.nnw`. Do it for every material you train.

### Step 3: build the renderer (once) and run it

```bash
g++ -O2 -std=c++17 -pthread -o renderer/brdf_render renderer/brdf_render.cpp
./renderer/brdf_render results/models/*.nnw
```

```text
row  material                     network            image RMSE     measured data
1    blue-acrylic                 3-32-32-3          0.0192         brdf/blue-acrylic.binary
...
wrote results/render.png (768 x 768): columns are measured | network | difference x4
wrote results/render.csv
```

Open `results/render.png`. Each row is one material: the measured sphere, your network's sphere,
and their difference (darker is more wrong). The image RMSE is in `results/render.csv`.
Options: `--size 384`, `--light-theta 60 --light-phi 120` to move the light, `--exposure 2`.
A 411 network predicts red only, so its row is gray.

Commit `results/render.png` and `results/render.csv`. The provided tests check that every exported
model loads in the renderer and that the renderer computes exactly what your `forward` computes.
