# Report

Every claim cites a number from your own results files. Keep each section short.

## Materials

Your materials (CSC 411: 5; CSC 511: 10; at least one matte and one shiny), which one is your
primary material, and why.

## Data

For every material, what you did with negative (unmeasured) values, and how many there were. For
your primary material, the range of each channel, the histogram, the fraction of rows above 1.

## Network

Layer sizes, hidden activation, why. Learning rate.

## Training and early stopping

Your primary material's error curves (from `results/` CSV), the stopping rule (at most 150
epochs; stop after 10 epochs without improvement), the epoch it stopped at, and the training and
test errors there. Every material's stopping epoch and test error, from `results/materials.csv`.

## Error, measured three ways

Mean squared error, error after log(1 + value), and where in (θi, θo) the test error is largest.

## Hyperparameters

On your primary material: the runs that justify your choices (511: the validation search table).

## Extension track(s)

What you changed, what you measured, the result.

## What the error numbers hide

One thing, shown with specific rows of your data.
