# Spaced-corner receiver and historical-archive diagnostics

This experiment tests which parts of five-byte native-contrast registration are needed at a fixed application budget. It provides a runnable reduced encoder and receiver, and case-level measurements for the controlled affine, real historical and sign-repeatability comparisons. Install the dependencies in the [repository root](../../README.md). Run these commands from that root.

## Verify the reported results without imagery

```sh
python experiments/mechanism/verify.py
python experiments/mechanism/verify.py --json
python experiments/mechanism/test_reduced.py
```

The verifier checks the four plain CSV files against `cases.json`, checks the equal frame lengths of the full and reduced arms, pairs configurations by scene, and returns 10,000-draw paired percentile intervals. `--json` includes the tested mixture, soft-sign, regularization, packet allocation and evidence-gate settings. In the tests, a deterministic synthetic image checks the transmitted bits, bounded packet size, checksum handling and sampling-map direction.

| Measured contrast | FOTBCD | S2Looking original |
|---|---:|---:|
| Reduced minus full pipeline, controlled EPE, px [95% CI] | −0.0077 [−0.0372, 0.0211] | −0.0301 [−0.0482, −0.0138] |
| Reduced minus full-budget ECC, transferred historical tie residual, px [95% CI] | +0.020 [−0.109, 0.159] | −0.066 [−0.141, 0.007] |
| Median single-thread receiver CPU, full → reduced, ms | 390.6 → 78.1 | 1093.8 → 250.0 |

The reduced pipeline uses Shi–Tomasi ranking on the same preview-defined coordinate dictionary, the original spacing radius, one ECC initialization and the original bounded continuous update. Each of the 96 reduced frames had the same byte length as its full-pipeline counterpart. The controlled replay uses 48 FOTBCD images at 0.018 bpp and 48 S2Looking images at 0.012 bpp. Historical reference-tie endpoints cover the 14 and 44 eligible pairs, respectively. The result for real pairs depends on the comparator and the availability of independent reference ties.

## Encode a current image and estimate a map from the archive

```sh
python experiments/mechanism/reduced.py encode current.png frame.bin --bpp 0.018
python experiments/mechanism/reduced.py decode frame.bin history.png
```

Use RGB images on the same nominal grid. The encoder writes a new binary frame and reports its SHA-256 and byte allocation. The decoder verifies the frame and estimates a current-to-archive sampling map. For a current-image coordinate `(x, y)` on an image of width `W` and height `H`, the displacement in native pixels is `shift_xy + [1, 2*x/(W-1)-1, 2*y/(H-1)-1] @ residual_3x2`. Add that displacement to `(x, y)` to obtain the archived-image sampling coordinate. The encoder and decoder reuse the released contrast calibration and packet primitives from the repository root.

## Replay individual controlled cases from the original imagery

```sh
python experiments/mechanism/reduced.py replay FOTBCD 310 /path/to/after/310.png
python experiments/mechanism/reduced.py replay S2-original 3128 /path/to/Image2/3128.png
```

Provide an original current-image PNG from the dataset provider. The numerical CSV covers all 96 cases. `cases.json` supplies input and packet SHA-256 hashes and two controlled reference errors for one example in each cohort. The program verifies the input and the emitted frame hash, applies both original shallow affine maps to the gamma-transformed current image and prints recomputed and archived EPE. The evaluation grid contains 19 × 19 positions with a 21-pixel interior margin. Example FOTBCD 310 gives a 578-byte frame and 0.304090 / 0.392928 px under the two maps. S2Looking 3128 gives a 1572-byte frame and 0.145630 / 0.254294 px. Floating-point branches in registration libraries can vary across installations. The packet checks and per-case numeric differences are reported separately.

## Replay sign measurements from representative original pairs

```sh
python experiments/mechanism/sign_probe.py FOTBCD /path/to/after/614.png /path/to/before/614.png
python experiments/mechanism/sign_probe.py S2-original /path/to/Image2/3836.png /path/to/Image1/3836.png
python experiments/mechanism/sign_probe.py S2-complement /path/to/Image2/1904.png /path/to/Image1/1904.png
```

The examples use one hash-selected image pair per cohort. The program reads the provider’s change mask from the sibling `label` directory, or from the path specified with `--mask`. It reconstructs automatic full-resolution reciprocal RootSIFT matches, screens them by geometry and the change mask, and applies the common 21-pixel support margin. It then measures the signs with independent SciPy bilinear interpolation. The three examples retain 10, 39 and 50 ties. Each verifies a canonical hash of 70 integer values across seven bit categories and two fields (the contributing bit count and four agreement counts for each category–field combination). The numerical release carries hashes and scene-level counts. The user supplies the source images and change mask for physical replay.

## CSV files and exact columns

All four files are UTF-8 CSVs with headers. Each record contains one image pair or a pair–setting combination. The sizes below include the header. The largest file is `historical_pairs.csv` at 171,360 bytes. Empty native or transferred tie residuals indicate insufficient full-resolution reference support.

| File | Data rows | Bytes | One row represents |
|---|---:|---:|---|
| `data/receiver_pairs.csv` | 288 | 29,881 | One of three receiver arms on one of 96 image pairs. |
| `data/sign_pairs.csv` | 1,255 | 82,726 | A reference-eligible image pair, pooling both known perturbations. |
| `data/historical_pairs.csv` | 1,615 | 171,360 | One original real-archive injection comparison, averaged over both fields. |
| `data/sensitivity_pairs.csv` | 816 | 47,113 | One paired parameter change against the default on one image pair. |

**Shared identifiers.** `cohort` is FOTBCD, original S2Looking or complementary S2Looking. `scene` is the provider’s scene ID within the cohort. `block` is an opaque department and 2 km block label for FOTBCD, or the image-pair ID for S2Looking. The sensitivity file obtains this label by joining `cohort` and `scene` to the receiver file.

**Receiver file.** `arm` selects the full pipeline, reduced pipeline or full-budget preview ECC (codes `full`, `reduced`, `full_ecc`). `wire_bytes` is the complete application frame size including header, payload and checksum. `known_epe` measures error against the known affine field on the current-derived archive. `native_tie` measures residual at the native historical reference matches. `history_response` measures the error of the estimated response to an injection on the true historical image, using the same receiver’s native prediction as its reference. `history_tie` measures residual at the transferred independent historical matches. All four errors are in native pixels. `source_cpu_ms` is elapsed thread CPU for one encoding. `receiver_cpu_ms` is the within-pair median of the five measured archive cases. Timing columns are populated for the two arms in the published timing comparison.

**Sign file.** `ties` counts retained matched sites. For the two injected maps and 32 tests, the number of sign comparisons is `64 × ties`. `controlled_hits` and `historical_hits` count matching signs at their expected coordinates on the current-derived and real historical archives, respectively. `controlled_neighbor_hits` and `historical_neighbor_hits` pool matches at the four cardinal neighbours, each two native pixels away, so the denominator is `256 × ties`. `weak_bits` counts comparisons whose source contrast magnitude is below 8 DN. `weak_controlled_hits` and `weak_historical_hits` are its matching-sign counts under the two archive types. Strong-contrast counts are the all-test totals minus the weak counts. `fine_controlled_hits` and `fine_historical_hits` are matching-sign counts for the 29 tests at σ = 0.85 px (denominator `58 × ties`). The three middle-scale tests are the complement (denominator `6 × ties`).

**Historical injection file.** `on` is the refined anchor error. `off` is the error from the same packet with anchor evidence switched off. `full_selector` runs the same preview-only selector with the full preview budget. `comparator` is the reported full-budget comparator (regional affine in FOTBCD and ECC in S2Looking). `discrete` gives the anchor estimate before continuous refinement when available for FOTBCD. All values are mean native-pixel errors. Their differences recover the complete additive decomposition.

**Sensitivity file.** `setting` identifies the one changed parameter. `pi20` and `pi50` set the continuous mixture prior to 0.20 or 0.50 (default 0.35). `tau15` and `tau50` set the soft-sign scale to 1.5 or 5 DN (default 2.75). `prior05` and `prior20` multiply the quadratic precision by 0.5 or 2. `reserve0375` and `reserve1500` set the byte reservation to 3.75% or 15% (default 7.5%) on 12 pairs per cohort. `strict` and `permissive` set the initial objective gate to −0.30 or −0.075 (default −0.15). `controlled_delta_px` and `history_delta_px` are the controlled EPE and real-history response differences from the default on the same pair. `controlled_accepted` and `history_accepted` give the fractions of the two respective affine trials whose updates were accepted in the gate experiments.

The two injected affine fields are averaged within a scene. FOTBCD uncertainty resamples 2 km blocks within each department. Block labels are opaque. S2Looking uncertainty resamples scene IDs independently within each cohort.

The historical decomposition measures a FOTBCD response gap of +0.2425 px against full-budget regional affine on 979 pairs. The complementary S2Looking cohort gives a +0.1222 px transferred-tie gap against full-budget ECC on 636 eligible pairs. The sign experiment uses 4,485, 9,547 and 21,728 interior ties from 325 FOTBCD, 294 original S2Looking and 636 complementary S2Looking pairs. Agreement at the true location falls by 12.00, 9.76 and 9.56 percentage points on the historical archive relative to the same-current-image control. Each scene receives equal weight. Each neighbourhood count pools four two-pixel cardinal displacements.

The released assets consist of project code and derived measurements. Obtain source imagery from the original providers under their respective terms. The download instructions in the [main README](../../README.md) describe the FOTBCD and S2Looking inputs. The offline verification uses the published numerical measurements and needs no dataset download.
