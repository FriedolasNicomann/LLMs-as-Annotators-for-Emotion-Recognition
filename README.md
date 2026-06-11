# Emotion Recognition with LLM Annotations on IEMOCAP

This repository investigates the use of large language models (LLMs) as annotators for emotion recognition. Specifically, we compare LLM-generated emotion labels with human annotations from the IEMOCAP dataset and evaluate the impact of LLM-labeled data on downstream emotion classification performance.

## Overview

We study two main questions:

- **Annotation agreement:** How closely do LLM-generated emotion labels match human annotations?
- **Downstream utility:** How well do emotion classifiers perform when trained on LLM-annotated data compared to human-labeled data?

To answer these questions, we:

- Generate emotion annotations using an LLM via Ollama  
- Compare them with original IEMOCAP labels  
- Train transformer-based classifiers on labeled datasets  
- Evaluate performance on held-out test sets  

## Repository Structure

```
.
├── README.md
├── main.py
├── annotate_iemocap_ollama.py
├── .gitignore
├── src/
│   ├── config/
│   ├── dataset/
│   ├── model/
│   ├── training/
│   └── txt_to_pickle/
├── data/
│   └── llm_iemocap_annotations_cur/
```

### main.py

This script runs the full emotion classification pipeline:

Downloads and loads the dataset
Builds train/test splits
Tokenizes text using a pretrained tokenizer
Creates datasets for training
Initializes and trains a transformer model
Evaluates performance on the test set
Saves the trained model and tokenizer

It uses models from Hugging Face Transformers.

### annotate_iemocap_ollama.py

This script generates emotion annotations using an LLM via Ollama.

Key steps:

Loads the IEMOCAP dataset from a pickle file
Extracts utterances and original emotion labels
Sends each utterance to an LLM for annotation
Normalizes and stores predicted labels
Saves results to a tab-separated .txt file
Supports resume-from-checkpoint via processed row IDs

The annotation model is queried with a deterministic prompt:

“Assign exactly one emotion label: happiness, sadness, neutral, anger, excitement, frustration.”

At the end, the script also produces a partially re-annotated pickle dataset for downstream training.

### src/config

Holds configuration settings such as:

- model name  
- max sequence length  
- training hyperparameters  
- debug mode settings  
### src/dataset/

Handles:

- dataset download  
- loading official IEMOCAP splits  
- conversion into Hugging Face-compatible datasets  

### src/model/

Defines and initializes the transformer-based classifier.

### src/training/

Implements training pipeline using a trainer abstraction (likely based on Hugging Face Trainer API).

### src/txt_to_pickle/

Converts LLM-generated .txt annotation files into .pkl format for training and analysis.

Dataset

We use the IEMOCAP dataset, a multimodal dataset for emotion recognition containing annotated conversational utterances.

Each sample consists of:

- utterance text  
- speaker interaction context (partially used)  
- human emotion label  

We compare these human annotations against LLM-generated labels.

LLM Annotation Format

LLM annotations are generated using a fixed label set:

- happiness  
- sadness  
- neutral  
- anger  
- excitement  
- frustration  

The model outputs a single-word label per utterance, which is then normalized and validated.

## Methodology
### 1. LLM as Annotator

We prompt the LLM with each sentence independently and measure:

- label agreement with human annotations  
- error patterns across emotion classes  
### 2. Classifier Training

We train identical models on:

human-labeled data
LLM-labeled data
partially re-annotated datasets
### 3. Evaluation

We evaluate using standard classification metrics such as:

Accuracy
Macro-F1 score
Reproducibility

To run the full pipeline:

python main.py

To generate LLM annotations:

- `data/llm_iemocap_annotations_cur/` — LLM-generated annotation dataset (text format)  
- `IEMOCAP_features_partial_reannotated.pkl` — Mixed dataset with LLM labels integrated  
- `saved_model/` — Trained transformer model and tokenizer  
Notes
- LLM annotations are deterministic (temperature=0.0)  
- Missing conversational context may affect annotation quality  
- Some emotion classes are semantically overlapping (e.g., frustration vs anger)  
Citation / Usage

If you use this repository, please cite the original IEMOCAP dataset and acknowledge the use of LLM-based annotation methods.