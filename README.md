---

# Enhancing Healthcare Predictions with Personalized Knowledge Graphs

This project implements **GraphCare**, a novel framework that enhances healthcare predictions using **Personalized Knowledge Graphs (PKGs)**. The framework integrates Large Language Models (LLMs), medical knowledge bases, and graph neural networks to improve the predictive performance of Electronic Health Record (EHR) models.

---

## 🚀 Highlights

* **LLM-based KG construction** for medical codes
* **Personalized subgraph extraction** for each patient
* **Bi-attention augmented Graph Neural Network (BAT-GNN)**
* **Integration with PyHealth** for real-world EHR data pipelines
* **Multiple baselines for comparison**

---

## 📦 Requirements

Install the required packages with:

```bash
pip install torch==1.12.0
pip install torch-geometric==2.3.0
pip install pyhealth==1.1.2
pip install scikit-learn==1.2.1
pip install openai==0.27.4
```

---

## 📚 Methodology Overview

This implementation follows the methodology described in **Section 3** of the original paper.

### 1. Concept-Specific Knowledge Graph (KG) Generation

#### 1.1 LLM-based KG Extraction via Prompting

Notebook to prompt GPT for KG generation from medical codes:

```bash
/graphcare_/graph_generation/graph_gen.ipynb
```

Sample GPT-4 generated KGs are stored at:

```bash
/graphs/{condition|procedure|drug}/{code_id}.txt
```

#### 1.2 Subgraph Sampling from UMLS

Subgraph extraction script:

```bash
/KG_mapping/umls_sampling.py
```

Sample 2-hop subgraphs from UMLS are available at:

```bash
/graphs/umls_2hop.csv
```

#### 1.3 Word Embedding Retrieval for Nodes & Edges

Retrieve word embeddings using:

```bash
/graphcare_/graph_generation/{cond,proc,drug}_emb_ret.ipynb
```

Embeddings (not included due to size) should be stored as:

```bash
/graphs/cond_proc/{entity_embedding.pkl, relation_embedding.pkl}
# or
/graphs/cond_proc_drug/{entity_embedding.pkl, relation_embedding.pkl}
```

#### 1.4 Node & Edge Clustering

Clustering logic:

```python
clustering() in data_prepare.py
```

Clustered embeddings (partial) are available at:

```bash
/clustering/
```

---

### 2. Personalized Knowledge Graph Composition

Personalized graph construction functions:

```python
process_sample_dataset(), process_graph() in data_prepare.py
get_subgraph() in graphcare.py
```

---

### 3. Bi-attention Augmented Graph Neural Network (BAT-GNN)

Model implementation:

```bash
/graphcare_/model.py
```

---

### 4. Training & Prediction

Dataset creation using PyHealth:

```bash
data_prepare.py
```

Training & prediction flow:

```bash
graphcare.py
```

---

### 🔁 Run Baseline Models

Baseline training scripts are located in:

```bash
ehr_models.py
```

---

## 🙌 Acknowledgements

Thanks to the original authors for making their work public. This repo is forked to explore and showcase key techniques and model design in healthcare + graph learning.

---

Let me know if you want a project summary badge, image, or demo links added!
