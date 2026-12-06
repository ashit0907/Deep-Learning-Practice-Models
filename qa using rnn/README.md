# Question Answering with PyTorch SimpleRNN

Practice NLP project in PyTorch using a `SimpleRNN` model (`Embedding` + `RNN` + `Linear`) trained on question-answer pairs to predict single-word answers[cite: 7].

## Dataset & Model Specs
- **Dataset:** `100_Unique_QA_Dataset.csv` (`90` QA rows in the notebook run; `question` and `answer` columns; excluded from repository)[cite: 7]
- **Vocabulary:** `324` tokens (`<UNK>: 0` through `tower: 323`) built from lowercased, punctuation-cleaned questions and answers[cite: 7]
- **DataLoader:** `batch_size=1`, `shuffle=True`[cite: 7]
- **Architecture:** `nn.Embedding(324, 50)` → `nn.RNN(50, 64, batch_first=True)` → `nn.Linear(64, 324)`[cite: 7]
- **Training Metrics (`20` epochs, `CrossEntropyLoss`, `Adam`, `lr=0.001`):**[cite: 7]
  - **Epoch 1 Loss:** `522.363285`[cite: 7]
  - **Epoch 10 Loss:** `78.422272`[cite: 7]
  - **Epoch 20 Loss:** `11.791211`[cite: 7]
- **Sample Prediction:** `"What is the largest planet in our solar system?"` → `jupiter` (`threshold=0.5`)[cite: 7]

## How to Run
1. Install dependencies: `pip install -r requirements.txt`[cite: 7]
2. Place `100_Unique_QA_Dataset.csv` in your working directory and run all cells in `qa_simple_rnn_pytorch.ipynb` (trains dynamically with no pre-saved model file)[cite: 7].