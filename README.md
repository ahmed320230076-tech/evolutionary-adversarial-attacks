# Evolutionary adversarial attacks

Small changes to an image can make a classifier read the wrong digit. This project searches for
those changes without gradients, using a genetic algorithm (GA) and genetic programming (GP), on
the 8x8 digits that ship with scikit-learn.

It began as a course notebook in which my GA looked strong. Then I compared it with two simple
attacks that use no evolution, and it lost. On the baseline network it fooled 83% of the images.
Random ±eps patterns fooled 93%, and SimBA (change one pixel at a time) fooled all of them.

The cause was one term in my fitness function. It rewarded small changes before the model had been
fooled, so on some images the GA settled for a small change that does nothing. **Switching that
term on only after the first success took the GA from 83% to 100%, with changes just as small.**
On the same images they are about 40% smaller than SimBA's. The price is queries: about 1650 per
image, against 33 for SimBA.

![Bar chart of attack success for five attacks on two targets](results/figures/attack_success.png)

## Results

100 test images that both targets read correctly. Each pixel may change by at most eps = 0.25
(pixels run from 0 to 1). Every per-image attack gets the same budget of 1830 queries, counts every
image shown to the model as one query, and ran with 5 seeds.

<!-- results:main -->
| Target | Attack | Success, one run [95% CI] | Mean over seeds (range) | L2 | L2 at first success | Queries to first success | Queries spent |
|---|---|---|---|---|---|---|---|
| Baseline MLP | GA | 0.85 [0.77, 0.91] | 0.83 (0.82-0.85) | 0.58 | 1.02 | 134 | 1683 |
| Baseline MLP | Two-phase GA | 1.00 [0.96, 1.00] | 1.00 (1.00-1.00) | 0.63 | 1.06 | 148 | 1654 |
| Baseline MLP | Random-sign | 0.93 [0.86, 0.97] | 0.93 (0.91-0.96) | 1.58 | 1.62 | 98 | 231 |
| Baseline MLP | SimBA | 1.00 [0.96, 1.00] | 1.00 (1.00-1.00) | 1.01 | 1.01 | 33 | 33 |
| Baseline MLP | GP | 0.86 [0.78, 0.91] | - | 1.65 | 1.65 | 1 | 1 |
| Soft-voting ensemble | GA | 0.99 [0.95, 1.00] | 0.99 (0.99-1.00) | 0.80 | 1.14 | 350 | 1663 |
| Soft-voting ensemble | Two-phase GA | 0.98 [0.93, 0.99] | 0.99 (0.98-1.00) | 0.80 | 1.15 | 343 | 1681 |
| Soft-voting ensemble | Random-sign | 0.68 [0.58, 0.76] | 0.72 (0.68-0.75) | 1.60 | 1.62 | 233 | 696 |
| Soft-voting ensemble | SimBA | 0.99 [0.95, 1.00] | 0.99 (0.99-1.00) | 1.39 | 1.39 | 53 | 54 |
| Soft-voting ensemble | GP | 0.54 [0.44, 0.63] | - | 1.62 | 1.62 | 1 | 1 |
<!-- /results -->

"One run" is the first seed, or for GP the program that scored best on the evolution images. "L2"
is the size of the change. Both GAs keep searching after their first success to make the change
smaller, while random-sign and SimBA stop there. GP needs one query per image, but only after an
evolution stage that costs many (see below).

The attacks did not all fool the same images, so here is L2 on only the images that every per-image
attack fooled:

<!-- results:common -->
| Target | Images | GA L2 | Two-phase GA L2 | Random-sign L2 | SimBA L2 |
|---|---|---|---|---|---|
| Baseline MLP | 84 | 0.58 | 0.58 | 1.57 | 0.97 |
| Soft-voting ensemble | 68 | 0.68 | 0.67 | 1.60 | 1.24 |
<!-- /results -->

**A fairer test of the fix.** I designed the two-phase GA after looking at those 100 images. So I
also attacked the baseline on the other test images, which I had not used before:

<!-- results:holdout -->
| Attack | Images | Success, mean (range) | L2 | Two-phase L2, same images | Queries spent | p against two-phase (largest) |
|---|---|---|---|---|---|---|
| GA | 339 | 0.842 (0.832-0.855) | 0.56 | 0.56 | 1680 | 3.6e-15 |
| Two-phase GA | 339 | 1.000 (1.000-1.000) | - | - | 1661 | - |
| Random-sign | 339 | 0.932 (0.912-0.941) | 1.57 | 0.59 | 241 | 1.9e-06 |
| SimBA | 339 | 1.000 (1.000-1.000) | 0.98 | 0.61 | 31 | 1.000 |
<!-- /results -->

All other tables are in [results/summary.md](results/summary.md), and the raw numbers are in the
CSV files next to it.

![Share of images fooled against queries spent, for both targets](results/figures/queries.png)

## What I found

**The GA was held back by its own penalty.** The baseline network is almost certain about most
images: its margin over the second-best digit is above 0.99 on 76% of them. A small step barely
changes that, so the size penalty was nearly all the GA could see. The ensemble is never that
certain, and there the fix changes nothing (99% either way).

**The ensemble is harder to fool, until eps is large enough to fool everything.** My notebook
reported that the ensemble becomes *easier* to fool than the single network at larger eps. That was
the same fitness term: with the two-phase GA or SimBA it never happens. At eps = 0.15 the two-phase
GA fools 91% of the images on the baseline and 51% on the ensemble. From 0.25 upwards, nearly every
image can be fooled on both.

![Success against eps for both GAs, SimBA and GP](results/figures/epsilon.png)

**My notebook overcounted the SVM.** The attacks see only probabilities. The SVM fits those in a
second step (Platt scaling), and they do not always match the label it returns. By probabilities,
the GA fooled 99.6% of the images (mean of 5 seeds). By the SVM's own label, 37%. The other four
members give the same result either way.

**k-NN is weak against someone who has its training data.** In my notebook the GA fooled k-NN on
only 30% of the images. The fix raises that to 39%, and the best attack that sees only
probabilities, random-sign, reaches 53%. An attack that steps towards the nearest training images
of other digits reaches 94%. That one is **not black-box**: it needs labelled training data, which
for k-NN is the model itself.

**Adversarial training did not help.** I attacked the training images with the original GA, added
the 938 successful examples and retrained the network from scratch. The original GA then fooled 70%
instead of 83%, which looks like progress. But the two-phase GA and SimBA still fooled every image.

![Attacks on k-NN, and the baseline before and after hardening](results/figures/knn_defense.png)

**GP finds one reusable pattern, if the seed is lucky.** GP evolves a small image program on 60
validation images and then applies it to any image. Across five seeds it fooled 39% to 86% of the
test images on the baseline, with large, visible changes. Counting the evolution stage, it only
becomes cheaper than the GA after about 86 images, and cheaper than SimBA after about 4390. The
best program against the baseline was:

```
SUB(BLUR(SUB(SUB(SUB(MAX(0.64, CHK), EDGE(HST)), EDGE(EDGE(HST))), EDGE(MUL(VST, CHK)))),
    EDGE(SUB(BLUR(HST), EDGE(HST))))
```

It never reads the input image (`X`), so it pushes every digit towards the same fixed picture.

![Five digits, their adversarial versions and the changes made](results/figures/examples.png)

**Attacks made for one model transfer only partly.** The GA's images for the baseline fooled the
ensemble on 1% of cases, fewer than plain random noise (3%). Its images for the ensemble fooled the
baseline on 91% and hard voting on 73%.

![Heat map of how often each model is wrong on each set of adversarial images](results/figures/transfer.png)

## Run

Python 3.11 or newer. I tested it with 3.11 and 3.13 on Windows and 3.14 on Linux.

```bash
pip install -e .[dev]
evoattack run            # every experiment, writes results/
evoattack figures        # draws results/figures/ from the CSV files
evoattack report --readme README.md   # writes results/summary.md and fills the tables above
pytest
```

Run `evoattack` from the project folder. The full run takes roughly half an hour on my 4-core
laptop, mostly for `main` and `epsilon`. `--only main,knn` picks experiments, and `--quick` uses
tiny settings as a smoke test (its numbers mean nothing). Experiments can run side by side in
separate terminals, as long as `main` and `members` finish before `transfer` and `reproduce`, and
`main` before `epsilon` and `budget`.

The random seeds are fixed and the maths library is limited to one thread, so the same command
gives the same CSV files on the same setup. Library versions and CPU are in
[results/environment.json](results/environment.json). Other versions may train slightly different
models and give slightly different numbers.

## How it works

- **Data and models.** 60% of the digits train the models, 15% are for evolving GP programs and 25%
  are for testing. The baseline is a small neural network. The ensemble averages the probabilities
  of an SVM, k-NN, a random forest, logistic regression and a second network.
- **GA.** For each image, 30 candidate changes evolve for up to 60 generations (tournament
  selection, uniform crossover, Gaussian mutation, 2 elites). After the first success it stops once
  8 generations in a row bring no smaller one. All images share one batch per generation, but each
  has its own random generator, so the result does not depend on what else is in the batch.
- **Two-phase GA.** The same, except that the size penalty is off until the image has been fooled
  once ([ga.py](src/evoattack/ga.py)).
- **GP.** Trees of image operations (blur, edges, shifts, add, max and so on), depth at most 6,
  population 100, 40 generations. The program is chosen by its score on the evolution images only.
- **Baselines.** Random-sign tries random ±eps patterns. SimBA changes one random pixel by ±eps and
  keeps the change if the true class becomes less likely.
- **Faithful port.** 54 of 54 compared values from the original notebook are reproduced: GA success
  and queries, and GP success, size and depth
  ([results/reproduction.csv](results/reproduction.csv)). Tests check a part of them. GP's total
  query counts differ slightly from the ones the notebook printed.

## What I learned

- **Compare with something simple.** I had reported the GA's success rate without ever trying
  random patterns. They did better.
- **A failed attack is not evidence of robustness.** One flaw in my GA made the network, the
  retrained network and k-NN all look stronger than they are.
- **Score success with the answer the model really gives.** For the SVM, scoring by probabilities
  overstated it badly.
- **Test a fix on data you have not looked at.** Otherwise it may only fit the examples that
  inspired it.

## Limitations

- 8x8 digits are tiny. None of these numbers say anything about large images.
- One dataset, one train/test split and one set of models. Only the attack seeds vary.
- 100 images, so differences of a few points are within noise (see the intervals).
- The attacks were not tuned against each other, so their ranking holds for these settings only.
- All attacks except nearest-class assume the attacker sees class probabilities. None handles a
  model that returns only a label.
- Hardening was one round of retraining with examples from the original GA. More rounds, or a
  stronger attack, might work. I did not test it.
- The many p-values are not corrected for multiple tests.

## References

- Alpaydin and Kaynak (1998), Optical Recognition of Handwritten Digits, UCI repository.
- Alzantot et al. (2019), GenAttack, GECCO.
- Guo et al. (2019), Simple black-box adversarial attacks (SimBA), ICML.
- Koza (1992), Genetic Programming, MIT Press.
- Madry et al. (2018), Towards deep learning models resistant to adversarial attacks, ICLR.
- McNemar (1947), Psychometrika 12. Wilson (1927), JASA 22.
- Pedregosa et al. (2011), Scikit-learn: machine learning in Python, JMLR 12.

This began as an individual course project. The original notebook is in
[notebooks/](notebooks/original_course_notebook.ipynb).

## License

[MIT](LICENSE).
