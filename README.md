# Ellipse Classifier (modules)

## Install editable:
pip install -e .

## Prepare a manifest CSV with columns:
* filepath,label,cx,cy,a,b,theta_deg
* label is 1 for ellipse, 0 for line. For lines, leave numeric cols empty.

## Train:
```shell
 ellipses-train \
 --train-manifest /path/train.csv \
 --val-manifest /path/val.csv \
 --img-root /path/images_root \
 --outdir runs/exp1
```

## Evaluate on a test manifest:
```shell
 ellipses-eval --manifest /path/test.csv --img-root /path --ckpt runs/exp1/best.pt
 ```

## Optional: build a manifest from folder trees using scripts/prepare_manifest.py.