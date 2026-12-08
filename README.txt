medsynth-generator (DermaMNIST 64x64)
Files: ddpm_derma64_ema.pt (EMA weights + config), medsynth_gen.py (model + sampler), generator_config.json, figures/
Use:
    import sys; sys.path.append("/kaggle/input/medsynth-generator")
    from medsynth_gen import make_sample_fn
    sample_fn = make_sample_fn("/kaggle/input/medsynth-generator/ddpm_derma64_ema.pt")
    x = sample_fn(label=3, n=100, w=2.0, seed=0)     # uint8 array (100, 64, 64, 3)
Trained on the real TRAIN split only. Synthetic images are not validated medical data.
