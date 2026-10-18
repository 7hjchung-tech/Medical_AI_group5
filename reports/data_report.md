# OCELOT data report

Root: `data/ocelot2023_v1.0.1/ocelot2023_v1.0.1`

## Differences vs. the task instructions (actual files win)

- **test split has 126 pairs, not 130**: v1.0.1 excluded test cases 586, 589, 609, 615 (metadata `version_log`).
- The zip extracts into a nested dir `data/ocelot2023_v1.0.1/ocelot2023_v1.0.1/`.
- License in metadata is **CC BY-NC 4.0** (instructions said CC BY-NC-SA).
- Actual resized MPP: cell ≈ 0.194, tissue ≈ 0.778 (instructions: 0.2 / 0.8). Disk radius 7 px ≈ 1.36 µm; official eval radius is in px (see metrics).
- Cell CSV class: 1 = BC, 2 = TC (matches instructions; opposite of the paper's seg-map TC=1,BC=2). Internal ids remapped in `src/ocelot/data/labels.py`.
- Tissue PNG values: 1 = BG, 2 = CA, 255 = UNK (matches instructions).
- `patch_x_offset/patch_y_offset` = relative **center** of the cell FoV in the tissue patch (field_description + verified numerically below).
- Lunit repo README publishes no normalization mean/std → only `train` (default) and `imagenet` options in configs/base.yaml.

## metadata.json

Top-level keys: `['general_info', 'label_info', 'field_description', 'sample_pairs']`

label_info:
```json
{
 "cell": {
  "1": "BC (Background Cell)",
  "2": "TC (Tumor Cell)"
 },
 "tissue": {
  "1": "BG (Background)",
  "2": "CA (Cancer Area)",
  "255": "UNK (Unknown)"
 }
}
```

version_log: Four test cases (586, 589, 609, 615) are excluded due to under-annotated issue.

license: Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0). You a...

Per-sample keys: `['slide_name', 'cell', 'tissue', 'patch_x_offset', 'patch_y_offset', 'mpp_x', 'mpp_y', 'organ', 'subset']`; cell/tissue keys: `['x_start', 'y_start', 'x_end', 'y_end', 'resized_mpp_x', 'resized_mpp_y']`

Example (001):
```json
{
 "slide_name": "TCGA-4A-A93X-01Z-00-DX2.45011BF1-FED8-4D22-B5E1-C63DC384FD2A",
 "cell": {
  "x_start": 67768,
  "y_start": 29944,
  "x_end": 68556,
  "y_end": 30732,
  "resized_mpp_x": 0.1944605476455763,
  "resized_mpp_y": 0.1944605476455763
 },
 "tissue": {
  "x_start": 66192,
  "y_start": 28368,
  "x_end": 69344,
  "y_end": 31520,
  "resized_mpp_x": 0.7778421905823052,
  "resized_mpp_y": 0.7778421905823052
 },
 "patch_x_offset": 0.625,
 "patch_y_offset": 0.625,
 "mpp_x": 0.25270000100135803,
 "mpp_y": 0.25270000100135803,
 "organ": "kidney",
 "subset": "train"
}
```

### Offset semantics (verified against WSI coords)

- max |cell-center − offset| = 0.00027; |cell-top-left − offset| ≈ 0.125 → **offset = relative CENTER** of the cell patch in the tissue patch.
- cell FoV / tissue FoV width ratio: 0.2495–0.2500 (≈ 1/4 → 256×256 px in tissue)
- offset range x 0.125–0.625, y 0.125–0.625
- resized MPP: cell 0.1940–0.1945, tissue 0.7775–0.7779

## Split counts / file formats

| split | cell img | tissue img | cell csv | tissue png | metadata |
|---|---|---|---|---|---|
| train | 400 | 400 | 400 | 400 | 400 |
| val | 137 | 137 | 137 | 137 | 137 |
| test | 126 | 126 | 126 | 126 | 126 |

File stems match across images/annotations and metadata `subset` for all splits.

### Image sizes / modes

- ('test', 'cell', (1024, 1024), 'RGB'): 126
- ('test', 'tissue', (1024, 1024), 'RGB'): 126
- ('test', 'tissue_mask', (1024, 1024), '|u1'): 126
- ('train', 'cell', (1024, 1024), 'RGB'): 400
- ('train', 'tissue', (1024, 1024), 'RGB'): 400
- ('train', 'tissue_mask', (1024, 1024), '|u1'): 400
- ('val', 'cell', (1024, 1024), 'RGB'): 137
- ('val', 'tissue', (1024, 1024), 'RGB'): 137
- ('val', 'tissue_mask', (1024, 1024), '|u1'): 137

### Unique values

- tissue mask values present per split (split, value): [('test', 1), ('test', 2), ('test', 255), ('train', 1), ('train', 2), ('train', 255), ('val', 1), ('val', 2), ('val', 255)]
- cell CSV class values per split: [('test', 1), ('test', 2), ('train', 1), ('train', 2), ('val', 1), ('val', 2)]
- cell CSV format: `x,y,class` (no header), integer px; max coord = 1023

## Statistics (train / val only)

### train

Organs: kidney 122, endometrium 86, bladder 82, prostate 47, stomach 36, head-and-neck 27

| | total | mean/patch | median | max | patches with 0 |
|---|---|---|---|---|---|
| TC | 42505 | 106.3 | 72 | 645 | 117 |
| BC | 23332 | 58.3 | 29 | 712 | 38 |
| all | 65837 | 164.6 | 142 | 712 | 5 |

Tissue pixel ratio: BG=56.1%, CA=39.7%, UNK=4.1%

### val

Organs: kidney 41, endometrium 29, bladder 29, prostate 17, stomach 12, head-and-neck 9

| | total | mean/patch | median | max | patches with 0 |
|---|---|---|---|---|---|
| TC | 16312 | 119.1 | 71 | 528 | 42 |
| BC | 8400 | 61.3 | 31 | 359 | 11 |
| all | 24712 | 180.4 | 182 | 532 | 0 |

Tissue pixel ratio: BG=55.0%, CA=40.2%, UNK=4.7%

## Alignment check figures

![017](figures/align_017.jpg)
![108](figures/align_108.jpg)
![123](figures/align_123.jpg)
![203](figures/align_203.jpg)
![253](figures/align_253.jpg)
![336](figures/align_336.jpg)
