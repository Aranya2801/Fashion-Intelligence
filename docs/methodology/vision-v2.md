# Deeper vision (v0.2)

## Garments from a photo of you wearing them — `ai/vision/parsing.py`

SegFormer-B2 clothes parser (`mattmosaku/segformer_b2_clothes`, 18 ATR labels) → per-garment masks (upper clothes, pants, skirt, dress, shoes, bag, scarf, hat) → morphological clean-up and component filtering → `analyse_garment_colors(mask=…)`. Colour is white-balanced with Shades-of-Grey on everything that is not the garment. Each region is cropped onto a neutral background and sent to the perception model, so semantics and colour come from the same region. Endpoint: `POST /garments/analyze-worn` (returns 501 until transformers and the weights are present). The region-extraction and colour logic is tested on synthetic label maps; the SegFormer model itself runs only where it can be downloaded.

## CLIP zero-shot verification — `ClipVerifier` + `fuse`

For material, pattern and fit, OpenCLIP ViT-B/32 scores prompts "a product photo of a {value} {garment}". The LLM's answer and CLIP's distribution are combined as a product of experts:

    p_LLM(v) = c if v = v̂ else (1−c)/(|V|−1),   p(v) ∝ p_LLM(v)^½ · q(v)^½

Agreement raises confidence; disagreement lowers it and flags the attribute for confirmation.

## Calibrated confidences

See [learning-to-rank.md](learning-to-rank.md#attribute-confidence-calibration): the confirmation threshold now acts on *empirical* probabilities once enough corrections are logged.
