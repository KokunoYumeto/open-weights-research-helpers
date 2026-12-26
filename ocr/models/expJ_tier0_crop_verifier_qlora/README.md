# `expJ_tier0_crop_verifier_qlora`

- **Base model:** `Qwen/Qwen3-VL-8B-Instruct`
- **License:** `Apache-2.0` (see `../../../LICENSES/QWEN3_VL_APACHE_2.0.txt`)
- **Weights file:** `adapter_model.safetensors` (182.7 MB, SHA-256: `7368041912afb4912dea588081d831bcc044be2ac99456ede8a1af9af7159430`)
- **Summary:** Tier-0 local disagreement crop escalation filter (4-bit QLoRA, 1,157 crops, 0 benchmark_18p/Cauchy overlap). Cuts 1/2-union flags by 61-66% while preserving 73-76% recall. Use strictly as an escalation filter — never for silent auto-editing.
- **Download:** GitHub Releases (`expJ_tier0_crop_verifier_qlora.zip`)
