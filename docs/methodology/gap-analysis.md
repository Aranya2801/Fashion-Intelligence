# Wardrobe gap analysis

**Objective.** Find the single addition that most increases the number of good outfits.

**Definitions.** For wardrobe W, 𝒪_τ(W) = {(top, bottom, footwear, [outer]) ⊆ W : Overall ≥ τ} (default τ = 78, aesthetic = first declared). For a candidate catalogue piece c, the *marginal coverage* is Δ(c) = |𝒪_τ(W ∪ {c})| − |𝒪_τ(W)|, computed by enumerating only outfits that include c (capped at 600 per candidate).

**Candidates.** Catalogue pieces not already owned (same subcategory and colour), excluding low-tier palette colours for face-adjacent slots, ranked by affinity to declared aesthetics; the top 30 are evaluated.

**Output.** "This item would unlock N additional high-compatibility outfit combinations" with the mean score of those outfits, plus per-category strength against a capsule reference (T-shirts 4, Shirts 3, Jackets 2, Coats 1, Sweaters 2, Jeans 2, Trousers 3, Shoes 3, …).

**Shopping integration (future).** `Find something similar` can query a retailer API with the candidate's subcategory, CIELAB colour (ΔE00 tolerance), fit and budget, re-score results with the same ranker, and never let a purchase suggestion outrank an owned-item outfit of equal quality (wardrobe-first penalty).
