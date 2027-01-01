# Predicting lunar radio coverage from terrain

Given a height map of lunar terrain and a transmitter position, this model predicts how much a radio signal weakens at every point of a 256 x 256 m map, at 415 MHz and 5.8 GHz.
It cuts the error of the official baseline by more than half, using an ordinary U-Net that is told how the terrain blocks each ray.

This is the **Lexxxxx** entry in the [First Lunar Pathloss Radio Map Prediction Challenge](https://lunarradiomapchallenge.github.io) (ICASSP 2027). It ranked 25th of 48 ranked teams.

![A validation sample: height map and simulated pathloss at both bands](docs/sample.png)

*Height and simulated pathloss for one validation sample. Star: transmitter. Rendered from the challenge dataset (Torrado et al., RadioLunaDiff, ICASSP 2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); colours and the transmitter marker were added.*

## Results

RMSE in dB over valid pixels; lower is better.

| | 415 MHz | 5.8 GHz |
| --- | --- | --- |
| Official baseline, test set | 4.66 | 6.28 |
| **This entry, test set** | **2.144** | **2.348** |
| Best team, test set | 0.801 | 0.882 |
| Single model, validation set (not used in training) | 2.220 | 2.566 |

Test scores were computed by the organizers ([results page](https://lunarradiomapchallenge.github.io/results.html)).
Twelve teams scored below 1.41 dB on both bands, so there is a large gain that this method does not capture.

## What mattered

Change in validation RMSE (dB) when one part is altered. Positive is worse.

| Change | Seeds | 415 MHz | 5.8 GHz |
| --- | --- | --- | --- |
| Fixed 2.6 m transmitter height and no sub-pixel shift | 1 | +1.413 | +2.335 |
| Without the 415 MHz channels (crossing and receiver angles) | 2 | +0.172 | n/a |
| Without the 5.8 GHz channels (co-visible ground) | 2 | n/a | +0.293 |
| Without the fitted-line channels | 1 | +0.006 | +0.016 |
| PMNet-style backbone instead of the U-Net | 1 | -0.007 | -0.006 |
| *Noise threshold* | | *0.008* | *0.010* |

The noise threshold is twice the pooled seed-to-seed standard deviation in earlier held-out runs.

**Align the rays with the simulation first.** The transmitter was documented as 3 m above the ground. The simulated elevation instead follows a rounding rule, `floor(heightmap[row + 1, col]) + 3`. The organizers later released the true heights, and the rule matches all of them. Pixel positions also need a sub-pixel shift to match the simulated grid. The first table row is both effects together. Without them, shadow edges in the input are misplaced, and no loss or network change we tried made up for it.

**Then describe shadowed ground separately for each band.** At 415 MHz the model gets the angles at which the ray enters the terrain. At 5.8 GHz it gets the share of surrounding ground that both the transmitter and the receiver can see.

**The network itself mattered little.** Changing the backbone, weighting the loss and splitting the output gave no gain beyond training noise. Widening the U-Net gave 0.01 to 0.02 dB.

## How it works

1. `predict()` computes geometric channels from the height map and the transmitter pixel: distance, line of sight, clearance, terrain crossings, angles and co-visible ground. It runs no ray tracer or simulator, and no channel is a pathloss estimate. One channel, `log10(2 h1 h2 / D)`, borrows the geometry of the two-ray model.
2. A U-Net (11.0 M parameters) corrects a coarse per-pixel estimate from a small 1x1-convolution head.
3. Each band averages five networks, each over the 8 rotations and mirrors of the map.

One map takes 233 ms on a 12 GB slice of a Quadro RTX 8000. The limit was 500 ms.

[docs/method.md](docs/method.md) lists every channel, the training recipe and the hardware.

## Run it

You need:

- Python 3.12 or newer.
- The challenge dataset, linked from the [dataset page](https://lunarradiomapchallenge.github.io/dataset.html). `<data dir>` below is the unpacked folder. Validation needs `metadata.json`, `val_index.csv`, `val_hm.npy`, `val_pl*.npy`, `val_mask*.npy` and `val_tx_heights.csv` (added in December 2026).
- The ten weight files from the [v1.0 release](https://github.com/Jadiouo/lunar-pathloss-unet/releases/tag/v1.0), placed in `weights/`.

```bash
pip install -r code/requirements.txt
(cd weights && awk 'NR > 1 {print $2 "  " $1}' MANIFEST.txt | sha256sum -c)   # check the downloads

git clone https://github.com/anderspearson206/lunar-radiomap-challenge   # tested with commit 51258be
python lunar-radiomap-challenge/final_submission/run_submission.py --split val --data-root <data dir> \
    --predictor code/predictor.py --out outputs/val --limit 20
```

`--limit 20` is a quick check. Drop it to score the full split, which gives 2.162 / 2.506 dB. The released weights were trained on train + val, so these are not held-out scores.

To retrain all ten networks: `bash code/train.sh --data-root <data dir> --out-dir <work dir>`. This takes about 45 GPU hours on the card above and 106 GiB of disk for the channel cache. Then copy `<work dir>/weights/*.pt` into `weights/`.

`python tests/test_smoke.py` checks the pipeline on synthetic terrain, without the dataset or the weights.

## After the competition

**Not part of the entry.** Once the final leaderboard was out, we looked into where our own remaining error came from. At 415 MHz, part of it traces back to the simulator's terrain mesh and to a ray offset of about 1 cm inside the simulator. Giving the same network that information lowers its validation error from 2.220 to 1.527 dB (one network, one seed). Our method for this very likely falls under what the competition rules ban, so it was not an option for the entry. We do not know how other teams reached their scores. Code and results are in [post_competition/](post_competition/README.md).

## Limitations

- The transmitter-height rule is a detail of this simulation, not of real lunar terrain.
- We looked at the validation set repeatedly while choosing the recipe, so validation scores may be slightly optimistic. The 2.6 m height, which the distance and incidence channels still use, was also fitted on validation labels.
- Three rows of the table above rest on one seed.
- Code comments are mostly in Traditional Chinese. "開發筆記（未公開）" in a comment means unpublished development notes.

## Credits

The dataset, the baseline and `run_submission.py` are by the [challenge organizers](https://github.com/anderspearson206/lunar-radiomap-challenge). The dataset is licensed CC BY 4.0. If you use it, the organizers ask you to cite: P. Torrado, A. Pearson, J. Klein, A. Moscibroda and J. Smith, "RadioLunaDiff: Estimation of wireless network signal strength in lunar terrain," ICASSP 2026.
The simulated maps were made with [Sionna RT](https://arxiv.org/abs/2303.11103).
The network is a [U-Net](https://arxiv.org/abs/1505.04597) (Ronneberger et al., 2015).

The code was written and the experiments were run with Claude (Anthropic), which also proposed several of the channels and the height rule. The author set the direction, decided on rules and submission, and is responsible for the content.

Code and weights are under the [MIT license](LICENSE). `docs/sample.png` is derived from the dataset and stays under CC BY 4.0. The weights were trained on that dataset. To cite this work, see [CITATION.cff](CITATION.cff).
