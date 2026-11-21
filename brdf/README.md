# brdf/

Put the MERL materials you train here, one `.binary` file each, copied from the MERL BRDF dataset you
download yourself (see "How do you download the MERL data?" on the Final Project page in Canvas).
In the download they are in `BRDFDatabase/brdfs/`:

    https://zenodo.org/records/8101681

Every material file is exactly 34,992,012 bytes. `munger.py` records each file's SHA-256 so your
bundle shows which material you used. The `.binary` files are in `.gitignore`, so they stay out of
your git history; do not commit them or post them anywhere.

If the download does not work for you, email Dr. Hollister at once for a copy.

The MERL BRDF dataset is by Mitsubishi Electric Research Laboratories (MERL), 2003, 2007, 2023, released
under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Cite:
W. Matusik, H. Pfister, M. Brand, L. McMillan, "A Data-Driven Reflectance Model",
ACM Transactions on Graphics 22(3), 2003.
