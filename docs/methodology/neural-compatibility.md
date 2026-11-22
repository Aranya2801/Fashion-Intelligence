# Neural compatibility model (v0.2)

**Model.** Type-aware embeddings (Vasileva et al., ECCV 2018): a shared item embedding f(x) and a learned non-negative mask per unordered type pair; d(i, j) = ‖m_{y_i y_j} ⊙ (f(x_i) − f(x_j))‖. Outfit compatibility C = σ(a − b · mean pairwise d), with (a, b) fit by L-BFGS on validation compatibility labels so C is a probability.

**Inputs shared by both domains.** Polyvore items and ARANYA garments differ (product photos vs. analysed wardrobe pieces), so the model uses only signals both have: hashed bag of word uni/bi-grams of title / garment name (1024-d), dominant CIELAB colour from the *same* ARANYA colour pipeline (`scripts/precompute_polyvore_colors.py`), and the coarse slot.

**Training.** Triplet margin loss (anchor, positive from the same outfit, negative of the positive's type from another outfit) + L1 on masks + L2 on embeddings; AdamW. Metrics: compatibility ROC-AUC and fill-in-the-blank accuracy, the two standard Polyvore Outfits tasks.

```bash
pip install -r backend/requirements-ml.txt
# download Polyvore Outfits from the authors' release (licence: research use) to ~/data/polyvore_outfits
python scripts/precompute_polyvore_colors.py --data ~/data/polyvore_outfits --workers 8
python -m ai.compat.train --data ~/data/polyvore_outfits --split nondisjoint --epochs 10 --out models/compat.pt
```

**Integration.** If `models/compat.pt` exists, `compat` becomes an 8th ranking dimension (default weight 0.10, confidence 0.6 because of domain shift). Its evidence names the strongest and weakest pair in the outfit. Without the checkpoint the dimension is absent; ARANYA never uses an untrained network.

**What has been verified here.** The pipeline (loader in Polyvore format, training, AUC/FITB evaluation, checkpointing, scoring ARANYA garments) is unit-tested end-to-end on a tiny *test fixture* with a planted rule (AUC > 0.7 after 15 epochs). The real Polyvore dataset was not available in the build environment, so **no Polyvore results are reported yet**. Expected reference numbers from the paper (with image features): compatibility AUC ≈ 0.86, FITB ≈ 0.55; the text+colour variant should be lower and must be measured.
