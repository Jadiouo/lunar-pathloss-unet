# After the competition: where our remaining error came from

> **This is post-competition work. It is not part of the submitted entry and did not affect its score.**
> It was started on 30 December 2026, after the final results were published, because the leaderboard showed errors around 0.8 dB and ours were above 2 dB.
> Competition rule 2.6.d explicitly banned running a ray tracer. It also banned reproducing the data-generation pipeline, which very likely covers the mesh and ray features here. Do not read any number here as a score we could have submitted.
> We do not know how any other team reached its score, and nothing here shows that.

## What we found

The labels come from a ray tracer, Sionna RT. On four maps we checked, more than half of the squared error of our first mesh model (2.020 dB below) sat in the 8% of pixels where the simulator itself changes from one random seed to the next. These appear to be triangles that only a few grazing rays reach, and a small origin offset inside the simulator helps decide which rays those are.

After every hit, Mitsuba, the renderer under Sionna RT, moves the ray start, to avoid hitting the same surface twice, by `(1 + max|p|) * RayEpsilon` along the surface normal, about 1 cm on these maps. The receiving surface is a copy of the terrain 1 m higher, in the same scene. A ray that skims the ground can therefore skip the next triangle. The size of the shift depends on the coordinates, so even the choice of origin changes the map.

A network that sees the regular height grid cannot know this. Adding angles measured on the simulator's mesh and ray counts that include the shift lowers its error by about a third, from 2.220 to 1.527 dB. The ray counts account for the step from 2.020 to 1.527.

## Results at 415 MHz

RMSE in dB on the official validation set (2,330 maps). One network, seed 0, 70 epochs, trained without validation data.

| Input to the same U-Net | RMSE | Line of sight | Shadow |
| --- | --- | --- | --- |
| Recipe of the submitted entry | 2.220 | 1.783 | 3.131 |
| Terrain angles measured on the reconstructed mesh (`mesh_geo`) | 2.020 | 1.619 | 2.855 |
| The same, plus straight-ray counts with the origin shift (`mesh_leak`) | **1.527** | 0.970 | 2.491 |

These channels are computed from the height map and the transmitter position. They contain no simulated pathloss, no material and no reflections. They still imitate the simulator, not the Moon.

On terrains held out from the training split, which also served to pick the checkpoint, the same three networks score 2.194, 1.996 and 1.503.

## Running the simulator again

We also recomputed 20 validation maps with Sionna RT 1.1.0, using the published settings and our reconstruction of the mesh, the origin and the averaging.

| | 415 MHz | 5.8 GHz |
| --- | --- | --- |
| Recomputed map vs official label, RMSE (dB) | 0.925 | 1.372 |
| Median absolute error (dB) | 0.019 | 0.022 |
| Share of the squared error in the worst 5% of pixels | 96% | 90% |
| Our simulation vs itself, 8 seeds against 8 other seeds (dB) | 0.826 | 1.229 |
| Valid pixels covered | 99.9% | 97.7% |

Half of the pixels agree to about 0.02 dB. What remains is of the same order as the simulator's own randomness. Pixels that our rays did not reach are left out, which flatters the 5.8 GHz figure slightly. We had set 0.8 dB beforehand as the line for "reconstructed", and neither band reached it.

What we reconstructed, from four validation samples:

- **Mesh:** `Delatin(heightmap, max_error=0.01)`, about 34,000 triangles, with vertices at `x = col * 256/255`, `y = (255 - row) * 256/255`.
- **Origin:** the map centre at `x = y = 0`. On three samples, comparing low-variance triangles and simulating without diffuse scattering, a corner origin gave 1.56 dB and the centre 0.76 dB.
- **Grid:** 256 points between the outermost triangle centroids, with interpolation and averaging done on dB values. The use of centroids, linear interpolation and seed averaging is documented in the dataset's `metadata.json`.

## Smaller tests along the way

These used a per-pixel LightGBM model on 140 validation terrains (40 for testing). The bar, set beforehand, was a 10% lower RMSE with a 95% interval that excludes zero. The ray counts used more rays (64 per triangle, 32 in the released code) and a slightly different weighting.

| Added input | Change in RMSE | Passed |
| --- | --- | --- |
| Mesh heights, lit fraction, triangle normals | -7.6% | no |
| The same plus mirror reflections | -8.7% | no |
| Mesh heights, lit fraction, normals and crossing angles (new terrains) | -22.3% | yes |
| Straight-ray counts without the origin shift, on top of `mesh_geo` (new terrains) | -2.4% | control |
| Straight-ray counts with the origin shift, on top of `mesh_geo` (same terrains as the row above) | -29.8% | yes |

On the new terrains of the third row, the inputs of the first two rows gave -11.5% and -12.7%, so their first result may have been a near miss.

The last two rows are the key comparison: counting rays barely helps, and the shift makes the difference. The scripts for these small tests are not included.

## Limits

- Only 415 MHz was trained, with one seed.
- The mesh, the origin and the shift formula were found by looking at validation labels of four samples. Without those four terrains the best result is 1.530 instead of 1.527.
- `mesh_leak` takes 2.5 to 5.7 s per map on one CPU thread. The competition limit was 500 ms.
- The gain comes from a numerical artefact of this simulator. Expect none of it on measured data or with another ray tracer.

## Files

| File | What it does |
| --- | --- |
| `meshgeo.py` | Rebuilds the mesh and computes the 8 `mesh_geo` channels |
| `meshleak.py`, `leakstep.c` | Counts straight rays with the origin shift (4 `mesh_leak` channels) |
| `lp27_mesh.patch`, `configs/` | Adds both feature groups to a copy of `code/` |
| `train_mesh.sh` | Patches the copy, trains and evaluates |
| `resimulate.py` | Recomputes validation maps with Sionna RT and compares them with the labels |

```bash
pip install -r code/requirements.txt -r post_competition/requirements.txt
bash post_competition/train_mesh.sh <data dir> <work dir>          # the 1.527 dB run; add mesh1_sep415 for the 2.020 dB run

# in a separate environment, with an NVIDIA GPU
pip install sionna-rt==1.1.0 numpy==1.26.4 scipy==1.17.1 open3d==0.20.0 pydelatin==0.4.0
python post_competition/resimulate.py --data-root <data dir> --out <work dir>
```

Training took about 4 hours on a 12 GB slice of a Quadro RTX 8000. Before that, building the feature cache takes up to half a day of CPU time and about 65 GB of free disk. With less disk space the code only prints a warning and recomputes the features at every step, which is far too slow to be useful. The original runs used a development copy of this code. The feature files were reformatted for release and give bit-identical channels on four test maps, and the released pipeline reproduces the original per-map scores to within 0.003 dB on 24 maps. The trained weights are not included.

Built with [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3), [Sionna RT](https://github.com/NVlabs/sionna-rt), [pydelatin](https://github.com/kylebarron/pydelatin) and [Open3D](https://github.com/isl-org/Open3D).
