---
type: note
kind: reference
title: DIP Project — data index
---

# Data index

All datasets live **only inside this `data/` folder** (vault rule: data stays in the work item's root). Raw downloads are never edited; the working set is a separate folder, `curated/`, made from them by `code/data_tools/` and traced back through manifests. Status as of 2026-11-03.

## The three layers

```mermaid
flowchart LR
    RAW["existing/ and depth/<br>raw downloads, read-only,<br>with SHA256SUMS.txt"] --> SEL["code/data_tools<br>score, pick, export"]
    SEL --> CUR["curated/<br>the working set<br>plus manifests and contact sheets"]
    RAW -.-> ARC["_archives/<br>the original zips,<br>safe to delete"]
    REAL["real/<br>our own captures"] --> CUR2["used with curated/<br>by code and demo"]
    CUR --> CUR2
```

*Read it as:* everything is traceable. A picture in `curated/` is either a hard link to a raw file (no extra disk space) or a file exported from an archive, and its row in `curated/manifest_<medium>.csv` names the source file and the score used to place it.

| Folder | Holds |
|---|---|
| `existing/<dataset>/` | Unzipped public datasets, **read-only**, each with `SHA256SUMS.txt` |
| `depth/NYUv2/` | The 3 GB NYU Depth v2 file (read in place, never unpacked) |
| `_archives/` | The original zips of the five ETH and RESIDE sets, with `SHA256SUMS.txt` (the unzipped copies are the working ones; delete these if space is needed) |
| `curated/` | The working set: `haze/`, `haze_synthetic/`, `glass/`, `water/`, `depth/nyu/`, `manifest_*.csv`, `contact_sheets/` |
| `real/<medium>/<level>/` | Our own captures: media `haze`, `water`, `glass`, `plastic`, `stacked`; levels `clear` (reference), `mild`, `medium`, `heavy`. **Empty except plastic** (below): still to be captured. |
| `real/plastic/DIP_Images/` | **Our plastic photographs (2026-11-21):** 8 outdoor scenes x 3 shots, hand-held phone, 960 x 1280: `normal/` (no plastic, the reference), `half_transperant/` (transparent plastic over half the lens), `full_transperant/` (over the whole lens); files `1` to `8` are the same scene across the three folders. Raw, never edited (the folder names keep the photographer's spelling). Not in the repo (`data/` is git-ignored). |
| `curated/plastic/` | The 16 aligned pairs made from them by `code/data_tools/register_plastic.py` (SIFT + RANSAC; the no-plastic shot is warped onto each plastic shot, both cropped to the shared area): `<half or full>_<scene>_shot.png` and `_reference.png`, with `curated/manifest_plastic.csv` (inliers, crop box, PSNR before and after alignment) and `curated/contact_sheets/plastic_registration.jpg` |
| `synthetic/matched/` | 288 matched pairs (24 NYU scenes x 4 media x 3 severities) made by `code/degrade/make_matched_pairs.py`, with `manifest_matched.csv` (the clear picture is the exact reference) |
| `synthetic/bulk/` | Reserved for large severity sweeps; empty (the severity sweep makes its pictures in memory) |

## What was downloaded and what it holds

Counts are what the **archives actually contain**; two dataset pages quote different numbers (I-HAZE page says 35 pairs, the archive has 30; Dense-Haze page says 33, the archive has 55).

| Medium | Dataset | Pairs | Size | Notes |
|---|---|---|---|---|
| Haze, real | [O-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/) | 45 | 549 MB | outdoor, fog machine, large pictures (about 3000 px) |
| Haze, real | [I-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire18/i-haze/) | 30 | 314 MB | indoor |
| Haze, real | [Dense-Haze](https://data.vision.ee.ethz.ch/cvl/ntire19/dense-haze/) | 55 | 235 MB | thick fog, 1600 × 1200 |
| Haze, real | [NH-Haze](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/) | 55 | 318 MB | uneven fog patches |
| Haze, synthetic | RESIDE SOTS ([HF mirror](https://huggingface.co/datasets/desonglll/reside-SOTS)) | 500 outdoor + 500 indoor hazy | 420 MB | a check on the haze model; the mirror, not the official host |
| Water (paired) | [TUB](https://huggingface.co/datasets/vapaau/TUB) Turbid Underwater Baseline, CC-BY-4.0 | 1,315 tank photos: 33 scenes x 4 cameras x 10 milk-turbidity stages; Stage01 of each view = reference | 182 MB | `data/existing/TUB/`; paired manifest `data/curated/manifest_water_tub.csv` |
| Water | [UIEB](https://li-chongyi.github.io/proj_benchmark.html) raw images | 890 images, no reference used | 635 MB | **archive is password protected: the password is printed beside the link on the project page**; read by `common/rar_reader.py` |
| Glass | Peking raindrop pairs, `test_a` ([HF mirror](https://huggingface.co/datasets/dronefreak/RainDrop)) | 58 | 64 MB | one file had downloaded empty; re-fetched and verified |
| Depth | [NYU Depth v2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2) labeled file | 1,449 RGB-D | 2.8 GB | for synthesis; no learned depth |
| Glass (fog, drops, dirt) | TUM set ([DOI](https://doi.org/10.14459/2024mp1760061)) | — | 2.9 GB (two folders, 1.8 GB + 1 GB) | **not downloaded**: browser download was too slow, rsync and FTP ports are blocked from this machine |
| Plastic | none exists publicly | — | — | **own captures** (`real/plastic/DIP_Images/`, 24 photographs, 2026-11-21): the dB against their reference are not comparable with the exact-reference sets (exposure differs between shots, leaves moved) |

All archive files pass their integrity tests; a check of every image file found none unreadable.

## The curated working set (`curated/`)

| Medium | What is in it | Levels | How levels are decided |
|---|---|---|---|
| `haze/` | **185** real pairs from O-HAZE, I-HAZE, Dense-Haze, NH-Haze: `<set>_<id>_hazy` and `<set>_<id>_clear` | 62 / 62 / 61 (mild, medium, heavy) | thirds of the **mean dark channel** of the hazy picture (higher = hazier), pooled across all four sets |
| `haze_synthetic/` | 100 SOTS pairs (50 outdoor, 50 indoor), evenly spaced | 34 / 34 / 32 | same score within SOTS |
| `glass/` | 58 raindrop pairs: `<id>_rain` and `<id>_clean` | 20 / 19 / 19 | thirds of how much the drops change the picture (mean absolute difference) |
| `water/` | 150 UIEB images, evenly spaced across the degradation range | 50 / 50 / 50 | thirds of a rank-average of low contrast, strong colour cast and high dark channel |
| `depth/nyu/` | 150 RGB-D pairs spread over the whole file (index 0 to 1448): `_rgb.png`, `_depth_mm.png` (16-bit, millimetres), `_depth_near_white.png` (8-bit, drops straight into the demo) | — | depth range at least 1.5 m (no flat walls) |

`curated/manifest_<medium>.csv` lists every file with its source, level, score and origin path. `curated/contact_sheets/*.jpg` show every pick as thumbnails, sorted by score, so a bad pick is easy to spot.

**To pick differently** (other counts, other scores): edit `code/data_tools/select_curated.py` or `export_nyu.py` and re-run. Nothing raw is changed, so nothing is lost.

## Disk use (about 7.3 GB)
| | Size |
|---|---|
| `existing/` (unzipped) | 2.5 GB |
| `depth/NYUv2/` | 2.8 GB |
| `_archives/` (original zips) | 1.8 GB |
| `curated/` (extra space only; most files are hard links) | about 0.2 GB |

**Safe to free first:** `_archives/` (1.8 GB, re-downloadable). The NYU `.mat` (2.8 GB) is the next candidate once you are sure no more frames are needed (the exported frames stay).

## Licence reminders
- **UIEB:** non-commercial, academic use only; **re-distribution forbidden**. Do not hand in its images beyond cited figures.
  **Water data for this project only:** the 150 UIEB pictures in `curated/water/` (and the original `existing/UIEB/raw-890.rar`) are shared inside the team solely so the experiments can be reproduced. They must not be distributed outside the project (no public drive links, repositories or submissions). A copy of this notice is in `curated/water/README.txt`, so it travels with the folder.
- **O-HAZE, I-HAZE, Dense-Haze, NH-Haze:** the pages grant permission to use and publish with citation (NTIRE papers).
- **TUM, STEREOFOG:** CC BY 4.0. **Raindrop pairs:** the repository gives no clear licence ("Other"): cite the paper.
- Our own captures (`real/`) are ours; they are the part we may share.

## Other fog sources, if more are needed
[STEREOFOG](https://github.com/apoll2000/stereofog) (about 10,000 pairs, CC BY 4.0, 3 GB in per-run folders on a TU Berlin share, listing works), ACDC fog subset (driving scenes with a matched clear image), Foggy Zurich (no clear reference). Not downloaded.

Back to [[Subjects/DIP/Projects/DIP-Project/docs/stages|stages]] · [[Subjects/DIP/Projects/DIP-Project/DIP-Project|DIP-Project]] · [[Subjects/DIP/Projects/DIP-Project/log|log]]
