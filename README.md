# Five-byte native-contrast anchors

Code and replication data for *Low-Rate Co-Registration of Bitemporal Remote Sensing Images Using Five-Byte Native-Contrast Anchors*.

**Repository team**  
Yifei Long, Tingxuan Zhou and Jingmin Luan.

The sender transmits a low-rate WebP preview plus selected measurements from the full-resolution optical image. Both endpoints derive the same coordinate dictionary from the decoded preview. Each five-byte record carries a one-byte site index and 32 native contrast signs. The receiver compares the signs against its archive and refines an affine sampling map at subpixel precision.

## Verify the paper’s results

From the repository root, using Python 3.13, run:

```sh
python -m pip install numpy==2.1.3
python verify_release.py
```

The command checks the files against `checksums.json`, then recomputes the six panels below. The numerical replay runs offline from the released observations. For a single panel use, for example, `python verify_release.py --panel revisit`. Source-image replay also requires the image libraries in `requirements.txt`, the identified upstream images and, for selected ground matchers, the additional dependencies in the module README.

| Experiment | Released material | What the reader can check |
| --- | --- | --- |
| [Fixed-field registration and ORB](#replay-the-encoder-and-receiver) | Codec, full receiver, two ORB formats, frozen bank, image identifiers, checksums and 19,504 case records | Pixel error and paired intervals for the two fixed controlled affines, zero-warp and same-frame controls, and actual transmitted bytes |
| [Randomized fields and native strata](experiments/affine/README.md) | Locked map coefficients, per-field measurements, native strata and an image runner | Displacement-band effects for 2,304 scene–field cases and native subgroup effects for 1,255 image pairs, including Tables S7–S10 |
| [Receiver simplification and temporal evidence](experiments/mechanism/README.md) | Reduced encoder/receiver, sign probe and four tables of paired measurements | Paired receiver effects, runtime, parameter sensitivity, historical-error decomposition and agreement at 35,760 reference locations |
| [Short-revisit geometry](experiments/revisit/README.md) | Source items, grid windows, checksums, eligibility, per-window measurements, retrieval and image replay | Event/site means and paired intervals on five Maxar events and nine qualifying Sentinel-2A sites |
| [Same-budget codecs and ground matchers](experiments/baselines/README.md) | JPEG 2000/AVIF encoders, WebP controls, AROSICS and SuperPoint–LightGlue adapters, case-level errors, byte counts and calibration scores | Validation choices, matched-budget errors, receiver coverage and all 36 rows of Table S18 |
| [Native change detection](experiments/detection/README.md) | Confusion counts, boundary counts and bytes per resampling unit, fitted-checkpoint identities and thresholds | Micro-F1, boundary F1, rate and paired F1 intervals, including three FOTBCD detector seeds |

## Interpretation of the published estimates

On gamma-adjusted copies of the current image with two known shallow affines, the mean endpoint error relative to full-preview ECC fell from 0.454 to 0.308 native pixels on 979 FOTBCD-Binary images (32.2%) and from 0.256 to 0.149 on 320 S2Looking images (42.0%). The respective caps were 0.018 and 0.012 bits per pixel. Byte counts include the preview, anchor records, header and checksum.

On actual earlier acquisitions, enabling the records on the identical frame changed the native residual from 1.882 to 1.702 pixels in three eligible Maxar regions and from 0.408 to 0.335 at nine Sentinel-2A sites. Both paired intervals include zero. The short-revisit replay reports native tie residual, transferred-tie residual after injection, and full-grid injection response separately. The change-detection diagnostic reports the paired F1 cost as well as the same-frame effect.

## Replay the encoder and receiver

Install the root dependencies using `python -m pip install -r requirements.txt`. The original runs used Python 3.13.5 and libwebp 1.6.0. The simple root-level examples replay the controlled experiment directly from provider PNGs.

**FOTBCD-Binary.** Put the two test Parquet shards in `inputs/shards`. The manifest lists their names and SHA-256 values. The extractor recovers the original current-image PNG bytes. [Pinned FOTBCD-Binary release](https://huggingface.co/datasets/abdevd/FOTBCD-Binary/tree/7ebaa487d49215fdc684461ee52b41adafd83e86/data)

```sh
python -m pip install pyarrow==23.0.0
python extract_fotbcd.py --shards inputs/shards --data-root inputs/fotbcd --scene 669
python replay_geometry.py --dataset fotbcd --data-root inputs/fotbcd --scene 669 --orb
```

**S2Looking.** Place the original `test/Image2/3090.png` at `inputs/s2looking/Image2/3090.png`. [Official S2Looking release](https://github.com/S2Looking/Dataset)

```sh
python replay_geometry.py --dataset s2looking --data-root inputs/s2looking --scene 3090
```

Supply all manifest PNGs and replace `--scene ID` with `--all` for full-cohort image replay. The runner checks the actual encoded bytes and compares the recovered geometry with the archived values. The primary fixed-field bootstrap uses department-stratified 2 km blocks on FOTBCD and scene blocks on S2Looking. The short-revisit unit is an event or a site.

The original software is released under the [MIT License](LICENSE). The OpenCV ORB sampling pattern carries its upstream BSD notice in [orb_pattern_31.json](orb_pattern_31.json). Obtain original imagery and optional pretrained matcher weights from the providers linked in the module instructions under their respective terms. The OSCD native diagnostic uses the [Onera Satellite Change Detection dataset](https://rcdaudt.github.io/oscd/).
