# HyTE · Hypothetical Tail Embeddings

**Generate a plausible answer. Retrieve the right entity.**

A knowledge graph completion research project that combines LLM world knowledge with dense vector retrieval. Given a head entity and a relation, HyTE predicts the missing tail without learning a separate relation embedding.

[Read the paper](https://github.com/user-attachments/files/21397306/Hypothetical_Tail_Embeddings.pdf) · [Results](#results) · [Code guide](#code-guide) · [Run-the-project](#run-the-project)

## How it works

For a query such as `(Paris, capital of, ?)`, the LLM generates a hypothetical tail. A shared encoder maps that text and the graph’s entity names into the same vector space; similarity search returns ranked graph entities.

```mermaid
flowchart LR
    Q["Head + relation"] --> G["GPT-4o-mini"]
    G --> T["Hypothetical tail"]
    T --> E["MiniLM encoder"]
    E --> S["FAISS similarity search"]
    N["Graph entity names"] --> V["MiniLM entity embeddings"]
    V --> S
    S --> R["Ranked tail entities"]
```

### Main contributions

- **Generate, then retrieve:** adapt the Hypothetical Document Embeddings (HyDE) idea to tail prediction, grounding free-form LLM output in existing graph entities.
- **Align generation with retrieval:** curate 10,000 GPT-4o-mini training examples and fine-tune MiniLM to bring generated tails closer to their true entities.
- **Evaluate the full pipeline:** compare pretrained and fine-tuned encoders on FB15k-237 using Hits@k and mean reciprocal rank (MRR).

The prediction rule is compact:

$$
\hat{t}=\arg\max_{e\in\mathcal{E}}\cos\!\left(f(G(h,r)),f(e)\right)
$$

Here, $G$ generates a tail from head $h$ and relation $r$, $f$ encodes text, and $\mathcal{E}$ is the graph’s entity set.

### Training: contrastive alignment

```mermaid
flowchart LR
    A["Generated tail"] --> E["Shared MiniLM encoder"]
    B["True tail + other tails in batch"] --> E
    E --> L["Contrastive loss: pull matches closer, push others apart"]
    L --> U["Update encoder → rebuild entity index"]
```

For generated-tail embeddings $q_i$ and true-tail embeddings $v_i$, the code uses symmetric in-batch contrastive loss:

$$
\mathcal{L}_{q\to v}=-\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(\cos(q_i,v_i)/\tau)}{\sum_{j=1}^{B}\exp(\cos(q_i,v_j)/\tau)},\qquad
\mathcal{L}=\tfrac{1}{2}(\mathcal{L}_{q\to v}+\mathcal{L}_{v\to q})
$$

Other tails in the batch act as negatives; the implementation sets $\tau=0.07$. See [the loss implementation](finetune/finetuned-minilm.py).

## Results

**Fine-tuning raises Hits@20 from 27.4% to 33.0% (+5.6 percentage points).**

Results reported in the paper on **2,000 held-out FB15k-237 examples**, using GPT-4o-mini and MiniLM-L6-v2:

| Metric | Pretrained encoder | Fine-tuned encoder |
| :--- | ---: | ---: |
| Hits@1 | 13.8% | **14.2%** |
| Hits@3 | 18.1% | **18.2%** |
| Hits@10 | 23.9% | **26.4%** |
| Hits@20 | 27.4% | **33.0%** |
| MRR | 0.169 | **0.176** |

Hits@k measures how often the correct entity appears in the top k results; MRR rewards higher-ranked correct answers.

**Takeaway:** alignment improves retrieval, but HyTE remains behind established graph embedding methods. The paper cites TransE (MRR 0.294) and RotatE (0.338) from published benchmark results; these are context, not a matched rerun. Generation mismatch, limited training data, and in-batch negatives remain the main constraints. See paper §4–5 for comparisons and limitations.

## Code guide

Follow the pipeline from data to evaluation:

| Use this | For this |
| :--- | :--- |
| [Data loader](data/fb15k_dataloaders.py) | Download FB15k-237 splits and map entity IDs to readable names. |
| [Training data generation](data/scripts/create_ft_dataset.py) | Collect hypothetical tails from GPT-4o-mini. |
| [MiniLM fine-tuning](finetune/finetuned-minilm.py) | Train the encoder with symmetric contrastive loss. |
| [Embedding models](embeddings/embedding_models/) | Encode text with MiniLM or the exploratory ModernBERT alternative. |
| [FAISS index](embeddings/faiss/faiss_index.py) · [build example](embeddings/examples/create_faiss_index.py) | Build, save, and load an inner-product entity index. |
| [OpenAI experiment](experiments/openai_experiment.py) | Generate tails, retrieve candidates, and report metrics. |
| [Llama experiment](experiments/llama_experiment.py) · [metrics](metrics/metrics.py) | Explore local generation or inspect ranking metrics. |

## Run the project

This is research code with machine-specific paths. Run commands from the repository root.

```bash
conda env create -f environment.yml
conda activate KGE
pip install -r requirements.txt pandas tenacity tqdm
```

Before running:

1. Replace `/scratch/...` cache, checkpoint, CSV, and index paths in the scripts you use with local paths. For the pretrained baseline, instantiate `MiniLMV2EmbeddingModel` without `model_path`.
2. For OpenAI scripts, export `OPENAI_API_KEY` and replace the placeholder `OpenAI(api_key="...")` with `OpenAI()` so the client reads it from the environment.
3. Download the data, then build the index with the **same encoder checkpoint** used for evaluation:

```bash
python -m data.examples.dataloader
python -m embeddings.examples.create_faiss_index
python -m experiments.openai_experiment
```

### Fine-tuning, local generation, and reproduction notes

To generate training pairs and fine-tune MiniLM, configure the CSV output/input paths, then run:

```bash
python -m data.scripts.create_ft_dataset
python -m finetune.finetuned-minilm
```

Rebuild the FAISS index after fine-tuning. Training data generation makes paid API calls.

For local Llama generation, set `HF_TOKEN` in a root `.env` file, obtain access to the model, and use `python -m experiments.llama_experiment`. That experiment currently requests CUDA and uses ModernBERT; it is an exploratory path, not the configuration behind the results above.

The checked-in OpenAI experiment defaults to **20 examples**, and fine-tuning defaults to **25 epochs**. The paper reports 2,000-example evaluation and 50 training epochs; adjust these settings to match. The metrics code computes MRR over the retrieved candidate list, assigning zero when the true entity is absent.
