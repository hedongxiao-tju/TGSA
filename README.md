# TGSA: Topology-Guided Semantic Adaptation for Zero-Shot Node Classification on Text-Attributed Graphs with LLMs

Official implementation of **TGSA: Topology-Guided Semantic Adaptation for Zero-Shot Node Classification on Text-Attributed Graphs with LLMs**, accepted by **AAAI 2027**.

## Environment Setup

The code was tested with Python 3.10 and CUDA 12.8. Create an environment and install the required packages:

```bash
conda create -n tag-prototype python=3.10 -y
conda activate tag-prototype
pip install -r requirements.txt
```

The main dependencies are PyTorch, NumPy, pandas, tqdm, and DGL. DGL is only used for the four WebKB datasets: Cornell, Texas, Wisconsin, and Washington.

## Dataset Preparation

We use the datasets, `text-embedding-3-large` node embeddings, and GPT-4o predictions released by [LLM-BP](https://github.com/Graph-COM/LLM_BP). They can be downloaded from the [LLM-BP Hugging Face repository](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs):

```bash
git lfs install
git clone https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs llm_bp_dataset
```

The downloaded directory should contain the dataset folders and the LLM prediction folder:

```text
llm_bp_dataset/
├── cora/
├── citeseer/
├── pubmed/
├── wikics/
├── bookhis/
├── bookchild/
├── sportsfit/
├── cornell/
├── texas/
├── wisconsin/
├── washington/
└── results/
```

## Reproduce the Main Table

Run the following command from the project root:

```bash
DATASET_ROOT=/path/to/llm_bp_dataset \
DEVICE=cuda:0 \
bash run_main_table.sh
```

The script evaluates all 11 datasets using 30 runs with seeds 42--71. Per-dataset results and the summarized main table are saved under `results/`.
