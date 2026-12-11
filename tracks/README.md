# Extension F: comparing materials

This track compares the five selected MERL materials using their raw test MSE, log-transformed
test MSE, worst `(theta_in, theta_out)` pair MSE, and renderer image RMSE. Run:

```bash
python3 -m tracks.compare_materials
```

The output is saved to `tracks/material_comparison.csv`. The source measurements come from
`results/materials.csv` and `results/render.csv`.
