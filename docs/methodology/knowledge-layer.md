# Fashion knowledge layer

| File | Content | Used by |
|---|---|---|
| `ai/knowledge/taxonomy.py` | 58 subcategories × {slot, formality 1–5, clo, form visual weight, structure, native aesthetics, seasons, water sensitivity}; wardrobe categories | everything |
| `ai/knowledge/colors.py` | 52 named menswear colours (hex → CIELAB), family, neutral flag, warm/cool temperature from LCh hue (cos(h − 60°)·min(1, C/30)) | colour mapping, harmony rules, palette |
| `ai/knowledge/aesthetics.py` | 16 aesthetic prototypes: formality band, fit affinities, neutral share, accent budget, chroma & contrast targets, pattern tolerance, structure, visual weight, colour families; look-role groupings | style scorer, generator |
| `ai/knowledge/occasions.py` | 14 occasions: formality band, preferred aesthetics, disallowed pieces, max formality spread | occasion scorer, generator filters |
| `ai/knowledge/catalog.py` | canonical staple pieces = subcategory × conventional colours (owned = False) | wardrobe-first generation, gap analysis, Why-Not |

**Relationships the layer encodes** (and the rule that uses them):

* *Proportion balancing* — structure and length vs. frame/torso (`structure_adds_shape`, `leg_line_continuity`, `outer_length_*`).
* *Colour harmony* — hue intervals in LCh (`analogous`, `complementary_*`, `hue_clash`), near-miss matching (`near_miss`), tonal dressing (`tonal`).
* *Contrast management* — face-adjacent contrast vs personal contrast (`face_contrast_*`), value staircases (`contrast_overload`).
* *Visual weight* — upper vs lower distribution (`top_heavy`), loud accents (`loud_accent`).
* *Texture & pattern* — pattern load (`pattern_clash`, `pattern_tolerance`).
* *Formality matching* — bands and spread (`formality_band`, `formality_spread`, `occasion_*`).
* *Seasonality & layering* — seasons, clo, water sensitivity (`off_season`, comfort rules).

Priors are deliberately coarse and always yield to observed or user-provided values. Extending the taxonomy (a new subcategory with its aesthetics) automatically extends every aesthetic, the catalogue and the encoders.
