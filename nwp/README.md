# Next-Word Prediction (Keras & PyTorch LSTM)

Practice next-word prediction notebooks trained on the DSMP 2023 FAQ corpus in both TensorFlow/Keras and PyTorch[cite: 4, 5].

## Notebooks & Metrics
- **Keras Version (`next_word_predictor_lstm.ipynb`):**[cite: 4]
  - `282` words in `word_index` (`283` classes), `X` shape `(863, 56)`, one-hot `y` shape `(863, 283)`[cite: 4]
  - `Embedding(283, 100)` → `LSTM(150)` → `Dense(283, activation="softmax")`, `100` epochs (`Adam`, `categorical_crossentropy`)[cite: 4]
  - `Epoch 1`: `loss: 5.4643`, `accuracy: 0.0707` → `Epoch 100`: `loss: 0.1366`, `accuracy: 0.9444`[cite: 4]
- **PyTorch Version (`next_word_predictor_pytorch.ipynb`):**[cite: 5]
  - `nltk` `word_tokenize` vocabulary of `289` tokens (`<unk>: 0` through `288`), max sequence length `62` (`61` input tokens), `batch_size=32`[cite: 5]
  - `nn.Embedding(289, 100)` → `nn.LSTM(100, 150, batch_first=True)` → `nn.Linear(150, 289)`, `50` epochs (`Adam`, `lr=0.001`, `CrossEntropyLoss`)[cite: 5]
  - `Epoch 1` total loss: `166.1887` → `Epoch 50` total loss: `4.3297`; **Accuracy: `95.65%`**[cite: 5]

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Open either `next_word_predictor_lstm.ipynb` or `next_word_predictor_pytorch.ipynb` and run all cells (both train dynamically with no pre-saved model files; no external dataset file needed)[cite: 4, 5].