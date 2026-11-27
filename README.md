# DQHTFI: Fine-grained multimodal fusion via a dynamic-query hypergraph Transformer for drug–target interaction and binding affinity prediction

## Abstract

Accurate prediction of drug–target interactions (DTIs) and drug–target affinity (DTA) is crucial for drug discovery and drug repurposing. Existing methods often rely on global representations of drug molecules and protein sequences, making it difficult to capture fine-grained interactions between local chemical fragments and protein functional domains. To address this limitation, we propose DQHTFI, a fine-grained drug–target prediction framework for DTI classification and DTA regression. For drug representation, DQHTFI decomposes drug molecules into BRICS fragments and uses ChemBERTa to extract fragment-level semantic features. A molecular graph neural network is further employed to encode the full molecular graph, from which fragment-level topological features are derived using the BRICS fragment-to-atom mapping. For protein representation, DQHTFI identifies protein functional domains using Pfam and extracts domain-level semantic features with ESM-2. A graph attention network is then used to capture relationships among protein domains. Based on the multimodal representations of drug fragments and protein domains, DQHTFI constructs hyperedges for fragment–domain pairs and employs a dynamic query hypergraph Transformer to adaptively model high-order interactions among multimodal features. Finally, a low-rank bilinear interaction network identifies and aggregates key local interactions to form a global drug–target interaction representation for prediction. Experimental results on multiple DTI and DTA benchmark datasets show that DQHTFI achieves competitive performance under both conventional and cold-start settings. Ablation studies demonstrate the effectiveness of the main components, while interpretability analyses show that the model can identify key fragment–domain interactions that contribute substantially to its predictions.

## DQHTFI Framework

![DQHTFI Framework](framework.png)

## Getting Started

### Prerequisites

The main software dependencies are:

- Python 3
- PyTorch and PyTorch Geometric
- RDKit
- Transformers and fair-esm
- NumPy, pandas, scikit-learn, PyYAML and tqdm
- HMMER

Install [PyTorch](https://pytorch.org/get-started/locally/) and [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) for your platform and CUDA version. Install the remaining Python packages using:

```bash
pip install rdkit transformers fair-esm numpy pandas scikit-learn pyyaml tqdm
```

On Ubuntu, HMMER can be installed using `sudo apt-get install hmmer`. Exact dependency versions from the original experiments have not yet been specified.

### Data Preprocessing

The DTI experiments use BindingDB, BioSNAP, C. elegans and Human. The DTA experiments use Davis and KIBA.

The benchmark datasets and predefined cold-start splits are provided in CSV format through [GitHub Releases](https://github.com/YuBinLab-QUST/DQHTFI/releases/tag/datasets-v1.0).

**[Download datasets.zip](https://github.com/YuBinLab-QUST/DQHTFI/releases/download/datasets-v1.0/datasets.zip)**

Extract `datasets.zip` into the root directory of the repository and ensure that the CSV files are placed in the corresponding `DTI/datasets/` and `DTA/datasets/` directories. Precomputed embeddings and preprocessing outputs are generated using the scripts described below. See [data/README.md](data/README.md) for the required file format and directory structure.

Download `Pfam-A.hmm.gz` from the [Pfam database](https://ftp.ebi.ac.uk/pub/databases/Pfam/), decompress it into the corresponding task's `pfam/` directory, and prepare the HMMER indexes:

```bash
hmmpress pfam/Pfam-A.hmm
```

Both `DTI/` and `DTA/` contain the following preprocessing scripts:

1. `preprocess.py`: Perform BRICS decomposition, construct fragment-to-atom mappings and identify Pfam domains.
2. `lm_embed.py`: Extract ChemBERTa fragment embeddings and ESM-2 domain embeddings.

For DTI, run the following commands from the `DTI/` directory (BindingDB example):

```bash
python preprocess.py --data bindingdb --hmm-db pfam/Pfam-A.hmm --threads 16 --evalue 1e-5
python lm_embed.py --data bindingdb --cfg configs/DTIModel.yaml --batch-size 32 --device cuda:0
```

For DTA, run the following commands from the `DTA/` directory (Davis example):

```bash
python preprocess.py --data davis --hmm-db pfam/Pfam-A.hmm --threads 16 --evalue 1e-5
python lm_embed.py --data davis --cfg configs/DTIModel.yaml --batch-size 64 --device cuda:0
```

Replace `--data` with the desired dataset name. If compatible preprocessing outputs and embeddings already exist, the corresponding steps can be skipped.

### Running the Code

The model implementations are provided in `DTI/models.py` and `DTA/models.py`. Conventional training is performed using `main.py`, while cold-start training is performed using `cold_start.py`.

**DTI prediction** (run from `DTI/`):

```bash
# Conventional setting
python main.py --cfg configs/DTIModel.yaml --data bindingdb

# Dual cold-start setting
python cold_start.py --cfg configs/Cold_Start.yaml --data bindingdb
```

The conventional setting supports `bindingdb`, `biosnap`, `celegans` and `human`. The dual cold-start experiments use `bindingdb` and `biosnap`.

**DTA prediction** (run from `DTA/`):

```bash
# Conventional setting
python main.py --cfg configs/DTIModel.yaml --data davis

# Drug cold-start setting
python cold_start.py --cfg configs/Cold_Start.yaml --data davis --cold_setting cold_drug

# Protein cold-start setting
python cold_start.py --cfg configs/Cold_Start.yaml --data davis --cold_setting cold_target
```

Replace `davis` with `kiba` to run the corresponding KIBA experiments.

The supplied configuration files use AdamW, a learning rate of 1e-4, a batch size of 128 and a hidden dimension of 128. Checkpoints are selected based on validation AUROC for DTI and validation CI for DTA. Training logs and best checkpoints are saved in `result/<dataset>/<setting>/`. For additional training options, refer to the configuration files and training scripts. Reproduction of the manuscript's reported results with the current code version has not yet been verified.
