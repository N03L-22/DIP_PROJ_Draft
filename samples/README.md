# Sample real pictures (for `notebooks/project_demo.ipynb`)

Seven small real pairs, each a degraded picture and its clean reference (`<name>_degraded.jpg`, `<name>_reference.jpg`),
resized to at most 800 px so the repository stays small. The full datasets are not in the repository (`data/` is git-ignored);
`data/README.md` says where each comes from.

| Pair | What it is | Source and licence |
|---|---|---|
| `haze_ohaze01` | Outdoor scene, fog machine, mild | O-HAZE (Ancuti et al., CVPRW 2018): use and publication allowed with citation |
| `haze_nhhaze05` | Outdoor scene, uneven fog, medium | NH-HAZE (Ancuti et al., CVPRW 2020): use and publication allowed with citation |
| `water_tub_exp10` | Tank water with milk added (stage 6 against stage 1, same camera) | TUB, Turbid Underwater Baseline (Aalborg University), CC BY 4.0 |
| `plastic_half4` | Our photograph, transparent plastic over half the lens, reference aligned with SIFT + RANSAC | Our own capture |
| `plastic_full4` | Our photograph, plastic over the whole lens, aligned reference | Our own capture |
| `plastic_type4_1layer` | Our indoor photograph, plastic sheet type 4, one layer, aligned reference | Our own capture |
| `plastic_type4_2layers` | The same sheet, two layers, aligned reference | Our own capture |

UIEB (no redistribution) and the RainDrop pairs (no clear licence) are deliberately not included.
