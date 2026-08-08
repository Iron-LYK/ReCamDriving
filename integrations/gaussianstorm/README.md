# GaussianSTORM Adapter Schemas

These JSON files document the consumer-side input formats accepted by the
ReCamDriving GaussianSTORM adapter.

The recommended producer is
[GaussianSTORM-ReCamDriving](https://github.com/Iron-LYK/GaussianSTORM-ReCamDriving/tree/v0.1.0),
which reconstructs the scene, renders the shifted front-camera trajectory, and
writes `assembled_frames.json` automatically. Users of that renderer do not
need to copy or edit these templates.

- `assembled_frames.example.json` is the standard schema for a flat directory
  of decimal-indexed RGB images.
- `rollouts.example.json` is the advanced schema for other renderers that keep
  separate 20-frame windows. It is supported by the adapter but is not the
  standard output of the companion repository.

GaussianSTORM and the companion integration are separately governed by the
NVIDIA License for non-commercial research and evaluation. ReCamDriving begins
at the rendered PNG/JSON artifact boundary and does not import GaussianSTORM.

See the
[GaussianSTORM-ReCamDriving companion repository](https://github.com/Iron-LYK/GaussianSTORM-ReCamDriving/tree/v0.1.0)
for the complete setup, rendering, assembly, and inference workflow.
