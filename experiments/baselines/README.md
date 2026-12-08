# Same-budget preview codecs and ground receivers

This experiment accompanies *Low-Rate Co-Registration of Bitemporal Remote Sensing Images Using Five-Byte Native-Contrast Anchors*. It compares complete, byte-limited image packets and several receivers on the same held-out pairs. The release includes first-party implementations, frozen operating points, per-scene endpoint errors and receiver counts. Source imagery and pretrained models are available through their respective providers.

## Verify the tables offline

Run these commands from the repository root. After NumPy is installed, the verifier requires no network connection, image files, trained weights, or other dependencies.

~~~sh
python -m pip install numpy==2.1.3
python experiments/baselines/verify.py
~~~

The offline calculation starts from one row of final endpoint errors per image pair and method, rounded to six decimal places in native pixels. Each controlled or injected error in a row is already averaged over the two fixed maps. The verifier uses 672 rows from 96 primary pairs and 156 rows from 26 short-revisit windows to reconstruct the reported means, paired percentile intervals and all 36 rows of Table S18. It also reconstructs the local-receiver acceptance counts and medians from individual fit diagnostics. A separate check identifies the six frozen operating points by comparing the recorded validation means.

FOTBCD draws are stratified by department. Short-revisit intervals average windows within events, then resample equally weighted events or sites. Nine Maxar windows in three eligible events provide native and transferred-tie estimates. All 17 windows in five events contribute to its response estimates. All nine Sentinel-2A sites contribute to each endpoint.

| File | Contents |
|---|---|
| [Primary per-pair errors](data/primary_outcomes.csv) and [short-revisit per-window errors](data/short_outcomes.csv) | Panel, scene, stratum or event, method, total packet bytes and final native-pixel errors. A blank residual indicates an ineligible reference-tie endpoint. |
| [Adaptive receiver fits](data/receiver_fits.csv) and [coverage table](data/receiver_coverage.csv) | Matching support and affine acceptance for five exposures per image. A zero acceptance flag denotes ECC fallback. |
| [Primary means](data/primary_means.csv) and [paired differences](data/primary_contrasts.csv) | Four geometric endpoints and paired 95% intervals for seven methods |
| [Short-revisit Table S18](data/short_table.csv) | Three geometric endpoints per method on Maxar and Sentinel-2A |
| [Validation means](data/validation_scores.csv) and [frozen settings](settings.json) | Candidate mean EPE on 24 validation pairs per benchmark, selected modes, budgets and model file hashes |
| [Short-revisit source index](data/short_sources.csv) and [representative source fingerprints](data/source_examples.csv) | Public STAC items and raster crop offsets, plus four pairs of source-file digests for optional image-level replay |

The native endpoint compares receiver estimates with independently matched points on the unmodified historical image. The injected-tie endpoint transfers those reference matches through the known affine. The response endpoint compares the full-grid prediction on the perturbed historical image against the known affine applied to the receiver's own native prediction. The primary controlled endpoint uses a gamma-adjusted current image with a known shallow affine.

All S18 comparisons use the original archived anchor and WebP/ECC measurements. In one Myanmar injection the archived starting displacement was 6.754 pixels and an independent repeat gave 6.748 pixels. The two values fell on opposite sides of the fixed 6.750-pixel refinement gate.

## Run registration on source images

Install the repository's image-processing dependencies. Pillow must have OpenJPEG, AVIF and the libaom encoder enabled. The published run used Pillow 12.1.1, OpenJPEG 2.5.4 and libavif 1.3.0. The commands below use example local input paths. Keep the original RGB PNG bytes to reproduce a listed case by its SHA-256 digest.

~~~sh
python -m pip install -r requirements.txt
python experiments/baselines/replay_pair.py --panel FOTBCD --example 310 --current inputs/fotbcd/after/310.png --archive inputs/fotbcd/before/310.png --change-mask inputs/fotbcd/label/310.png --methods Anchor WebP-ECC J2K-ECC AVIF-ECC WebP-FFT
~~~

For FOTBCD, use the original image_id row and the embedded PNG bytes in image_after and image_before. For S2Looking, use test/Image2 for the current image and test/Image1 for the archive. For a researcher-supplied pair of the matching square dimensions, omit --example. The command reports the actual transmitted sizes, packet fingerprints, receiver fits and geometric errors. Primary-panel native and injected-tie residuals use newly calculated full-image reference matches when the corresponding change mask is supplied. On short-revisit imagery the script computes the reference matches directly from the two supplied rasters. A representative example verifies the original image-file fingerprints before processing. The original raster windows, archived fitted transformations and raw tie coordinates are unnecessary for the offline statistics command. [FOTBCD-Binary release](https://huggingface.co/datasets/abdevd/FOTBCD-Binary/tree/7ebaa487d49215fdc684461ee52b41adafd83e86/data) · [Official S2Looking data](https://github.com/S2Looking/Dataset)

Each packet includes the same 14-byte application header and four-byte CRC32. JPEG 2000 carries one complete irreversible J2K codestream with a multicomponent transform. AVIF carries one complete 4:2:0 AV1 image file encoded with libaom at speed 6. Each encoder searches for the highest observed quality under the common packet cap after LANCZOS resizing. If its lowest quality exceeds the cap, it tries the next smaller predefined size. The FOTBCD cap is 589 bytes and the S2Looking cap is 1,572 bytes. The validation-selected JPEG 2000/AVIF target sides are 256/96 pixels on FOTBCD and 256/256 pixels on S2Looking. Short-revisit imagery uses the FOTBCD configuration unchanged.

## Optional external receivers

**AROSICS.** Install the upstream geospatial environment, including AROSICS 1.14.0, GeoArray and GDAL with the GTiff driver. Both images receive the same nominal north-up square grid after the archive is reduced to the preview bandwidth. The adapter runs the official COREG estimator at nine local windows and fits the resulting native-pixel shifts with the same bounded affine RANSAC and full-preview ECC fallback used for LightGlue. This measures local registration on the shared nominal grid. [AROSICS installation](https://danschef.git-pages.gfz-potsdam.de/arosics/doc/installation.html)

~~~sh
python experiments/baselines/replay_pair.py --panel FOTBCD --example 310 --current inputs/fotbcd/after/310.png --archive inputs/fotbcd/before/310.png --methods WebP-ECC WebP-AROSICS
~~~

**SuperPoint and LightGlue.** Obtain the official source at the pinned revision below and the two original checkpoint files under their upstream terms. Install a compatible PyTorch configuration and Kornia 0.7.4 in that environment. The adapter checks all three inference-source files and both model files against [their frozen digests](settings.json) before loading weights locally. The published run used PyTorch 2.6.0 and CUDA. A CPU path is available. [Upstream project and licensing](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73) · [SuperPoint checkpoint](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth) · [LightGlue checkpoint for SuperPoint](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth)

~~~sh
git clone https://github.com/cvg/LightGlue.git external/LightGlue
git -C external/LightGlue checkout 5a650c444718caffc2669dc0094cde908f42dd73
python -m pip install kornia==0.7.4
python experiments/baselines/replay_pair.py --panel FOTBCD --example 310 --current inputs/fotbcd/after/310.png --archive inputs/fotbcd/before/310.png --methods WebP-ECC WebP-LightGlue --lightglue-source external/LightGlue --weights external/weights
~~~

Place superpoint_v1.pth and superpoint_lightglue.pth directly in external/weights. The receiver uses up to 1,024 detected points and the frozen panel-specific resizing policy. A full affine requires at least six two-pixel RANSAC inliers and at most 11 native pixels of per-axis displacement at each image corner. The JSON output identifies every fallback.
