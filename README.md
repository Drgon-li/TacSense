# TacSense V5

TacSense turns a 25-frame history from a 96-taxel tactile array into a 128-dimensional representation. V5 provides four pretrained encoders, original model definitions, simulation data and a MuJoCo collection tool.

| Section | Contents |
|---|---|
| [main](main/README.md) | Model installation, inference, training and archived model states |
| [dataset](dataset/README.md) | Simulation train and validation dataset, index and data contract |
| [collection](collection/README.md) | Standalone sensor-centric MuJoCo scene and collection presets |

The source checkout uses `main` for the integrated package. The `dataset` and `collection` branches provide standalone views. Large files in the local release candidate are staged for their respective Hugging Face repositories.

Quick start from this workspace:

```bash
python -m pip install './main[model,data]' ./collection
tacsense-collect --preset load-release --output example.h5
tacsense-encode --model tacsense_large --model-dir main/weights/encoders --episode example.h5 --anchor 120
```

This is a release candidate. Public distribution requires approval of the code, weights, dataset and scene assets, followed by addition of the approved licenses and published repository references. See [release readiness](RELEASE.md).
