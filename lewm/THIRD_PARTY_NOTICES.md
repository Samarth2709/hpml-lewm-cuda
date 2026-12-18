# Third-party materials in `lewm/`

This folder holds small pinned copies of upstream sources. Their licenses are next to them and still apply. The full license texts are also in [`THIRD_PARTY_NOTICES.txt`](../THIRD_PARTY_NOTICES.txt).

- **LeWorldModel** (MIT): `vendor/jepa.py` and `vendor/module.py` from [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm). License: `vendor/LEWM_LICENSE`. Checkpoint: [quentinll/lewm-pusht](https://huggingface.co/quentinll/lewm-pusht), downloaded at first use and SHA-256 checked.
- **Hugging Face Transformers** (Apache-2.0): ViT classes in `vendor/encoder_sources/hf_vit_5_3.py`. License: `vendor/TRANSFORMERS_LICENSE`.
- **stable-worldmodel 0.0.6** (MIT): PushT simulator source in `simulator/source/`, from the PyPI wheel recorded in `simulator/source_receipt.json`. License: `vendor/STABLE_WORLDMODEL_LICENSE`.
- **PyTorch** (BSD-style): `vendor/PYTORCH_LICENSE`.
- **NVIDIA CUTLASS** (BSD-3-Clause): not copied here. `tools/aws/get_cutlass.sh` downloads the pinned v3.5.1 headers, and `csrc/cutlass_simt.cu` is compiled against them.
- **PushT data:** `assets/development_scenes.npz` and `assets/eval_starts.npz` are small excerpts (states, actions and a few frames) of the PushT dataset used to train the LeWM checkpoint.
