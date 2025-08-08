# BERT Explained: Internal Architecture + Practical Token Classification

To demonstrate a practical understanding of BERT internals and fine-tuning, by modifying its token classification head and analyzing its components.

## 🧠 Key Features
- Uses `bert-base-uncased` for token classification
- Adds a custom classification head with `Linear → ReLU → Dropout → Linear`
- Annotated model code explaining LayerNorm, residuals, FFN, and self-attention
- Includes comparison notebook between HuggingFace default and custom model


## 🤔 What I’d explore next
- Attention head pruning
- PreNorm vs PostNorm swap
- Trainable positional embeddings