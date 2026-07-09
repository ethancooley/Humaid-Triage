Put your trained model files here before building/deploying the Space
(config.json, model.safetensors, tokenizer files, etc. — everything
scripts/train_deep.py saved to models/distilbert_humaid/ in the main repo).

See app/README.md for the two supported ways to provide the model
(bundle here locally via git-lfs, or push to a separate HF Model repo
and set MODEL_SOURCE=hub instead).

This placeholder file should be deleted once real model files are added.
