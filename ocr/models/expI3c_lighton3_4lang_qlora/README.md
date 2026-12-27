# `expI3c_lighton3_4lang_qlora`

- **Base model:** `lightonai/LightOnOCR-3-4B`
- **License:** `Apache-2.0` (see `../../../LICENSES/APACHE_2.0_BASE_MODELS.txt`)
- **Weights file:** `adapter_model.safetensors` (278.5 MB, SHA-256: `8d1c8d0d948ffc95befc632d4793358b114f0f13a54cfacf8cb47d9da8b15660`)
- **Summary:** 4-language (DE+IT+EN+FR) 4-bit NF4 QLoRA (r=32, 1,696 leak-free PD pages). Best single-model local OCR under 100% permissive Apache-2.0: unseen val_loss 0.0331, unseen German val_hecke20 = 0.60 diffs/pg (14/20 at 0 diffs, 17/20 at <=1), benchmark_18p 1x = 2.28 diffs/pg (B2_p004=0, 0/18 outliers, 44/63 = 69.8% recall); paired with dots_i3a_2bands (MIT) ties paid Haiku at 50/63 = 79.4% recall with zero OpenRAIL-M restrictions.
- **Download:** GitHub Releases (`expI3c_lighton3_4lang_qlora.zip`)
