# gflownet-sequence

Append-only vs. bidirectional GFlowNets for sequence generation, built on the [gflownet library](https://github.com/alexhernandezgarcia/gflownet).

## Installation

```bash
git clone https://github.com/gflownet-sequence/gflownet.git
cd gflownet
python -m venv gflownet-env
source gflownet-env/bin/activate        # Windows: gflownet-env\Scripts\activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.5.1+cpu.html
pip install -e .
```

Extra packages:
- TF Bind 8: `sci-modeling-bench`
- DNA sequence-to-function: `cherimoya`, `POT`, `huggingface_hub`

## Usage

Run each of these experiments from the repository root.

**Pattern-based sequences**
```bash
python train.py +experiments=sequence/right_append
python train.py +experiments=sequence/bidirectional
```

**TF Bind 8**
```bash
python tf8_scripts/train_append_only.py +experiments=tf8/tf8 seed=1
python tf8_scripts/train_bidirectional.py +experiments=tf8/tf8 seed=1
python tf8_scripts/train_uniform.py +experiments=tf8/tf8 seed=1
python tf8_scripts/train_oracle_fixed.py +experiments=tf8/tf8 seed=1
python tf8_scripts/train_oracle_learned.py +experiments=tf8/tf8 seed=1
```

**DNA sequence-to-function**
```bash
python train.py +experiments=dna/cherimoya
```

**Scrabble**
```bash
python train.py +experiments=scrabble/jay
```

## Acknowledgements

Based on [alexhernandezgarcia/gflownet](https://github.com/alexhernandezgarcia/gflownet). TF Bind 8 data from [Design-Bench](https://github.com/brandontrabucco/design-bench).