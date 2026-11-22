# Comfort model

Formulas are in [scoring.md §4](scoring.md#4-comfort). Rationale:

* **Ensemble insulation.** Summing individual garment clo values over-estimates ensemble insulation because layers compress and overlap; McCullough et al. fitted I_cl = 0.835 Σ I_clu + 0.161 (adopted in ISO 9920 Annex). ARANYA's per-garment clo priors (taxonomy) follow ISO 9920 tables at coarse resolution and are scaled by observed material.
* **Required insulation.** ISO 11079's IREQ requires metabolic rate, wind and radiant temperature. For a daily-styling context we fix activity at ~2 met (city walking) and fit a linear approximation to the neutral IREQ curve on apparent temperature (which already folds in humidity and wind from Open-Meteo): I_req = (27 − T_app)/10 clo, clamped to [0.3, 3.0]. Above ~24 °C the binding constraint is heat, which the humidity-material rule handles.
* **Asymmetric tolerance.** Being under-dressed is penalised faster (σ = 0.35) than over-dressed (σ = 0.45), because layers can be removed.
* **Scope.** The comfort score ranks outfits; it is not a cold-stress or heat-stress safety tool.
