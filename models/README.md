# Fine-tuned denoiser checkpoints

The denoiser checkpoints are not stored in this repository. They are available from the
corresponding author on reasonable request.

The trained models used in the manuscript are the unconditional and conditional denoisers for the
2,827-compound library, including the cLogP-only and TPSA-only conditional variants. Training
configuration and headline metrics are in `../data/models/model_cards.json`. The sampler scripts
expect checkpoints under `models/` by default; place them there or set `MODELS_DIR`.

The pretrained COATI-LDM encoder/decoder package and its `general_doc.pt` weights are not
redistributed here; obtain them from the original authors and set `COATI_ROOT` and
`COATI_WEIGHTS`.
