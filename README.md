# LoRa_Emotion

**Multimodal activity recognition and emotion classification for older-adult monitoring using Attention-BiLSTM models.**

LoRa_Emotion explores how motion and physiological signals can support activity recognition, emotion classification, and behavioral or affective deviation detection. The repository includes Excel-based training data, baseline LSTM models, an advanced multimodal Attention-BiLSTM model, and a serial inference example intended for a Raspberry Pi connected to an ESP32 or sensor gateway.

The included workbook explicitly identifies its data as **synthetic**. This repository currently supports research prototyping and pipeline development; the bundled data does not establish performance on real participants.

## What is included

- Two input streams: acceleration and physiological measurements.
- Baseline multitask LSTM implementations for activity and emotion classification.
- An advanced model with bidirectional LSTMs, multi-head self-attention, residual connections, and feature fusion.
- Three advanced-model outputs: activity, emotion, and a binary deviation label.
- Training callbacks, classification reports, confusion matrices, and training plots.
- Model, scaler, label encoder, and configuration export.
- An example that reads newline-delimited JSON over serial and prints predictions and alerts.

**Integration status:** the current inference code reads serial data. LoRaWAN or MQTT transport requires replacing the serial reader with a suitable gateway or backend integration. ESP32 firmware, a LoRaWAN network configuration, cloud logging, and caretaker notifications are not included.

## Repository contents

| File | Contents |
| --- | --- |
| [DONA CODE.py](<DONA CODE.py>) | Colab-exported source containing baseline training, advanced training, and serial inference sections. |
| [dona.ipynb - Colab.pdf](<dona.ipynb - Colab.pdf>) | PDF export of the Colab notebook, including the advanced model source. |
| [elderly_emotion_activity_data.xlsx](elderly_emotion_activity_data.xlsx) | `Data`: 1,200 synthetic sensor records; `Legend`: dataset description and class distributions. |
| [elderly_emotion_activity_train_test_split.xlsx](elderly_emotion_activity_train_test_split.xlsx) | `Summary`, `Train_Data` (960 rows), and `Test_Data` (240 rows). The summary documents an 80/20 row split stratified by activity and emotion. |

The source currently concatenates multiple programs and contains an invalid function definition in the first baseline section. Running `python "DONA CODE.py"` directly will therefore fail. The instructions below extract the advanced training and inference sections into separate local scripts without changing the original file.

## Model workflow

```mermaid
flowchart TD
    A[Sensor records] --> B[Cleaning and feature engineering]
    B --> C[Scaling and sequence windows]
    C --> D[Motion BiLSTM and attention]
    C --> E[Physiology BiLSTM and attention]
    D --> F[Feature fusion]
    E --> F
    F --> G[Activity output]
    F --> H[Emotion output]
    F --> I[Deviation output]
```

The advanced pipeline constructs 22 features: raw sensor channels, acceleration magnitude, successive acceleration differences, and five-sample rolling means and standard deviations. It routes eight features to the motion branch and fourteen to the physiological branch, including rolling acceleration-magnitude statistics.

## Data format

The training loader expects these column names:

| Column | Meaning |
| --- | --- |
| `acc_x`, `acc_y`, `acc_z` | Three-axis acceleration |
| `respiration` | Respiration measurement |
| `body_temp` | Body temperature |
| `spo2` | Peripheral oxygen saturation |
| `heart_rate` | Heart rate |
| `activity_label` | Activity class |
| `emotion_label` | Emotion class |

The advanced implementation also accepts `deviation_label` and `subject_id`. Neither is present in the bundled data. The source declares a `timestamp` setting, but does not use it to sort records or calculate elapsed time. Keep sensor units, sampling rate, and chronological ordering consistent when preparing new data; the bundled legend does not specify the units or sampling rate.

**Included activities:** `lying`, `restless`, `sitting`, `slow_walking`, `standing`, `walking`.

**Included emotions:** `agitated`, `anxious`, `calm`, `confused`, `depressed`, `fatigued`.

When `deviation_label` is absent, the code derives it from an emotion-keyword mapping. For the included classes, `agitated`, `anxious`, `depressed`, and `fatigued` become `abnormal`; `calm` and `confused` become `normal`. This is a configurable rule, not an independently annotated clinical outcome.

## Setup

Clone the repository and create a Python environment supported by your TensorFlow installation:

```bash
git clone https://github.com/donamariamanikahe/LoRa_Emotion.git
cd LoRa_Emotion
python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies used by the source:

```bash
python -m pip install numpy "pandas<3" scikit-learn tensorflow matplotlib openpyxl joblib pyserial
```

The pandas upper bound retains support for the source's `fillna(method=...)` calls. The repository does not currently provide a dependency lockfile or a validated platform/version matrix. Raspberry Pi deployment requires a TensorFlow installation compatible with the device and operating system.

## Prepare and run the advanced model

Save the following as `prepare_scripts.py` in the repository root, then run it. It extracts the two existing sections, checks their Python syntax, and changes the advanced training entry point from its Colab path to the bundled workbook.

```python
import ast
from pathlib import Path

source = Path("DONA CODE.py").read_text(encoding="utf-8")
training_start = source.index("# Advanced Emotion-Aware Human Activity Recognition")
inference_start = source.index("# Real-Time Inference for Raspberry Pi / ESP32 / LoRaWAN")

training = source[training_start:inference_start].replace(
    'EXCEL_PATH = "/content/elderly_emotion_activity_data.xlsx"',
    'EXCEL_PATH = "elderly_emotion_activity_data.xlsx"',
)
inference = source[inference_start:]

scripts = {
    "train_attention_bilstm.py": training,
    "serial_inference.py": inference,
}
for name, contents in scripts.items():
    ast.parse(contents, filename=name)
for name, contents in scripts.items():
    Path(name).write_text(contents, encoding="utf-8")
    print(f"Prepared {name}")
```

```bash
python prepare_scripts.py
python train_attention_bilstm.py
```

Run these commands from the repository root so the relative workbook and output paths resolve correctly. To use another workbook, change `EXCEL_PATH` in `train_attention_bilstm.py`.

The advanced loader reads the **first worksheet** using `pd.read_excel(file_path)`. The supplied split workbook begins with `Summary`, so it cannot be substituted directly. To load `Train_Data` or `Test_Data`, adapt the loader to select those sheets and adapt the training code to preserve that predefined split; the current training code creates its own split.

### Advanced training defaults

| Setting | Default |
| --- | --- |
| Sequence window | 40 rows |
| Window stride | 10 rows |
| Test fraction | 0.20 |
| Validation fraction | 0.20 of the remaining training windows |
| Maximum epochs | 80 |
| Batch size | 32 |
| Split random state | 42 |
| Optimizer | Adam, learning rate `0.001` |
| Early stopping | Validation loss; patience 10 |
| Output directory | `saved_emotion_aware_har` |

Window lengths are sample counts, not durations. The split seed does not by itself make neural-network training deterministic.

### Generated outputs

After a successful advanced training run, `saved_emotion_aware_har/` contains:

- `multimodal_attention_bilstm.keras`
- `scaler.pkl`
- `activity_encoder.pkl`, `emotion_encoder.pkl`, `deviation_encoder.pkl`
- `config.json`, recording feature order, class labels, window settings, and source path
- `plots/`, containing available training curves and activity, emotion, and deviation confusion matrices

Classification reports are printed to the console. Trained model artifacts are not committed in the current repository.

## Serial inference

Train the advanced model first, then configure these settings in `serial_inference.py`:

```python
MODEL_DIR = "saved_emotion_aware_har"
SERIAL_PORT = "/dev/ttyUSB0"  # Change to the connected device's port.
BAUD_RATE = 115200
```

Send one UTF-8 JSON object per line, ending with a newline. Every packet must include the seven numeric sensor fields. For example, the packet structure is:

```json
{"acc_x": 0.12, "acc_y": -0.03, "acc_z": 0.98, "respiration": 16.0, "body_temp": 36.5, "spo2": 98.0, "heart_rate": 72.0}
```

These values illustrate the format; use the same measurement units and sampling conventions as the training data.

```bash
python serial_inference.py
```

Once the saved window size is reached, the script prints activity, emotion, and deviation predictions with their maximum softmax probabilities. Its example alert prints a console message when the predicted deviation is `abnormal` and `deviation_conf > 0.80`. It does not implement temporal alert voting or send remote notifications. Press `Ctrl+C` to stop.

## Evaluation and implementation notes

The current source is a prototype. The following details matter when interpreting results or extending the pipeline:

- **Synthetic data:** results on the bundled workbook demonstrate pipeline behavior, not generalization to older adults or clinical validity. The repository provides no real-participant provenance or independently validated accuracy figures.
- **Split order:** preprocessing and scaling currently occur before the train/test split. Overlapping windows are also created before splitting, and the bundled dataset has no subject identifiers. This can cause information leakage. For independent evaluation, split raw recordings by participant or session first, fit preprocessing on training data, and create windows within each recording and partition.
- **Subject grouping:** when `subject_id` exists, `GroupShuffleSplit` groups already-created windows using their majority subject. Windows and rolling features can still cross participant boundaries, and Keras's validation split does not explicitly enforce participant separation. This is not a LOSO or grouped cross-validation implementation.
- **Online consistency:** training uses pandas rolling standard deviations with sample normalization, while inference uses `np.std` with population normalization. Align these definitions before relying on streaming predictions.
- **Deviation labels and confidence:** the default deviation target is derived from emotion labels, and the displayed softmax probabilities are not calibrated risk estimates. Review the mapping and alert threshold for the intended study.

## Contributing

Issues and pull requests are welcome through the [repository](https://github.com/donamariamanikahe/LoRa_Emotion). Useful contributions include separating the source into maintained modules, adding a reproducible environment, aligning offline and online feature engineering, implementing participant-independent evaluation, and adding documented LoRaWAN gateway integration.

## License

No license file is currently included. Please contact the repository owner through GitHub to clarify permissions before reusing or redistributing the code or data.
