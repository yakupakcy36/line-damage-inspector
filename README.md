# Line Damage Inspector

Offline PCB defect localization from two photographs taken at the same scale and orientation. The reference shows an intact board. Each command returns candidate boxes in the inspected image.

## Example detection

![A synthetic missing-material defect with the bounding box returned by the baseline detector.](docs/figures/synthetic-defect.svg)

The baseline returned `suspect` and localized the missing material at `[93, 91, 109, 104]` in the original 256 × 256 image. The figure shows a colorized crop of the synthetic input. [Regression fixture](https://github.com/yakupakcy36/line-damage-inspector/blob/main/test_inspection.py) · [GitHub Actions checks](https://github.com/yakupakcy36/line-damage-inspector/actions/workflows/validate.yml)

## Run one inspection

Download the **pcb-inspector** artifact and copy the model SHA-256 from the summary of the same successful [GitHub Actions run](https://github.com/yakupakcy36/line-damage-inspector/actions/workflows/validate.yml). Extract the archive, open its directory, then run the following commands with Python 3.12. Replace `<sha256-from-run-summary>` with the copied digest.

```sh
python -m pip install -r requirements.txt
python learned.py predict pcb.skops reference.jpg inspected.jpg --model-sha256 "<sha256-from-run-summary>"
python inspection.py reference.jpg inspected.jpg
```

Use a model and digest from a release source you trust. The command checks the digest before opening the model. The baseline command works without learned weights. Both commands accept matching JPEG or PNG images and BMP variants readable by Pillow and OpenCV. Each file is limited to 16 MiB and 4,194,304 pixels, with each side between 32 and 4,096 pixels. Input errors go to stderr and exit with code 2.

Successful inspections print JSON with `suspect`, `clear` or `uninspectable`. Box coordinates use exclusive right and bottom edges. `clear` means the detector returned no boxes within the area it inspected. Read `excluded_border_px` to see how much image border was excluded. Low registration confidence or a displacement above eight pixels yields `uninspectable`. Use matching board designs and controlled orientation and scale.

## Evaluation

The learned detector uses paired intensity and residual patches to filter candidates and refine boxes. On the 500-pair [DeepPCB](https://github.com/tangsanli5201/DeepPCB) test split it localized 2,941 of 3,140 annotations at 93.99% precision and 93.66% recall (class-agnostic IoU > 0.33). The original connected-component baseline localized 93. The official test split was inspected during development. It contains defective boards, including manually added defects. Healthy-board false rejects and factory acceptance remain unmeasured.

All seven training groups also occur in the official test split. Two test references had near matches in training. Five-fold validation that held out entire training groups gave 90.53% precision, 92.04% recall and 91.28% F1. The packaged `group-validation.json` reports counts for each fold. CI requires at least 89.5% grouped precision and 91% grouped recall, zero defective pairs called `clear`, and at most 27 `uninspectable` pairs. These last two limits come from the recorded baseline on the pinned DeepPCB revision.

GitHub Actions runs unit tests on Linux and Windows. Training, model reload checks and both packaged commands run on a Linux runner. The artifact contains source, model and reports. DeepPCB images are fetched separately by CI for the evaluation.
