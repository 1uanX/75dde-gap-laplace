# MSAD Paper Reconstruction Notes

## Skill-guided reading path

This reconstruction used the local research skills in a manual way:

- `pdf-text-extractor`: as the workflow template for extracting the local PDF
  into `paper_fulltext.txt`.
- `paper-notes`: as the schema for separating method details, experiment setup,
  and limitations while rebuilding the codebase.

## What was recovered directly from the paper

- Input pulse descriptors are five-dimensional PDWs:
  `DTOA`, `RF`, `PW`, `PA`, and `DOA`.
- Every pulse is expanded into a 75-dimensional semantic vector.
- The semantic vector is converted into a pulse descriptor graph through GAF.
- The PDG is decomposed with a three-level Laplacian pyramid.
- A DeepLab-LargeFOV style FCN extracts dense multiscale features.
- Feature fusion uses a bottleneck attention module and scale attention.
- Mixed dataset rule:
  - `200` samples per experiment
  - `400 PDWs` per sample
  - `8:1:1` split for train / validation / test
  - `0 <= rho_l <= 0.5`, `0 <= rho_n <= 0.5`
- Condition dataset rule:
  - `100` samples per condition
  - `16` conditions total:
    - clean
    - five pulse-loss-only settings
    - five noise-only settings
    - five matched loss-and-noise settings
- Training rule:
  - initial learning rate `1e-4`
  - optimizer `Adam`
  - no fixed epoch cap; stop when validation plateaus

## What was recovered from the rendered tables

The exact target settings for experiments 1 to 5 were visually recovered from
the paper by rendering the PDF pages with `PyMuPDF`. Those settings are now
encoded in [experiment_configs.py](/E:/复现/pdw处理+gaf成图+软注意力/experiment_configs.py).

Important detail:

- the paper tables explicitly include `label 0 = random noise pulse`
- the number of classifier outputs should therefore be:
  - experiment 1: `4` classes
  - experiment 2: `5` classes
  - experiment 3: `5` classes
  - experiment 4: `5` classes
  - experiment 5: `6` classes

## Remaining ambiguity

- The exact operator list in Fig. 3 for the fourteen semantic transforms is
  still only partially recoverable from text extraction. The reconstruction
  therefore keeps the transform bank explicit in
  [msad_pdw.py](/E:/复现/pdw处理+gaf成图+软注意力/msad_pdw.py), so it can be edited as soon
  as the figure is manually verified.
- The paper text confirms both GASF and GADF are generated, but it does not
  provide a fully machine-readable statement about whether the final classifier
  consumes only one branch or both. The reconstruction exposes `gasf`, `gadf`,
  and `both`, with `gasf` as the default.

## Workspace structure

- [experiment_configs.py](/E:/复现/pdw处理+gaf成图+软注意力/experiment_configs.py):
  paper-exact experiment tables encoded as Python config
- [msad_dataset.py](/E:/复现/pdw处理+gaf成图+软注意力/msad_dataset.py):
  simulation rules, dataset export, and condition-grid generation
- [msad_pdw.py](/E:/复现/pdw处理+gaf成图+软注意力/msad_pdw.py):
  75-D PDW semantic expansion
- [msad_gaf.py](/E:/复现/pdw处理+gaf成图+软注意力/msad_gaf.py):
  pure NumPy GAF conversion
- [msad_model.py](/E:/复现/pdw处理+gaf成图+软注意力/msad_model.py):
  Laplacian pyramid, LargeFOV backbone, BAM, and scale-attention fusion
- [reproduce_msad.py](/E:/复现/pdw处理+gaf成图+软注意力/reproduce_msad.py):
  dataset generation, config export, and smoke demo entrypoint
- [train_msad.py](/E:/复现/pdw处理+gaf成图+软注意力/train_msad.py):
  training entrypoint
