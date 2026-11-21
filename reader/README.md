# reader/

Copy MERL's C++ reader, `BRDFDatabase/code/BRDFRead.cpp`, here from the MERL BRDF dataset you
download (see `brdf/README.md`). It looks
up the red, green and blue reflectance for each pair of directions on the 16 x 64 x 16 x 64 grid and
prints them, one line per lookup.

Change its `printf` so each line also carries the four angles, then compile and run it:

```bash
g++ -O2 -include cstdio -o reader/brdfread reader/BRDFRead.cpp -lm
./reader/brdfread brdf/<material>.binary > data/<material>.txt
wc -l data/<material>.txt        # 1048576
```

`-include cstdio` supplies a header the reader forgets to include, and `-lm` links the math library;
warnings about `M_PI` and `fread` are harmless. A `Below horizon.` message means that pair of directions
had an unmeasured value; it goes to the terminal, not into your table.

Each line of the output is then `theta_in phi_in theta_out phi_out red green blue`. Commit the
reader and your change to it; the table in `data/` stays out of git.
