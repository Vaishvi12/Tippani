# Tippani: Safe Conversations, Smarter Insights

Tippani is a deep learning model designed to classify Hindi comments into multiple categories, specifically focusing on detecting hate speech and toxic content. Built using **TensorFlow** and **Keras**, the model leverages a **Bidirectional LSTM** to process text data and offers real-time predictions via a **Gradio** interface.

## Features

- **Text Classification**: Detects toxic and hate speech in Hindi comments.
- **LSTM Model**: Uses Bidirectional LSTM to capture long-term dependencies and context in text.
- **Gradio Interface**: Simple user interface for real-time predictions.

## Requirements

- Python 3.x
- TensorFlow 2.x
- Pandas
- Matplotlib
- Gradio

## Install dependencies:

```bash
pip install tensorflow pandas matplotlib gradio
```

## Dataset

The dataset contains Hindi comments with binary labels for various categories (e.g., toxic, hate speech). These labels help train the model to classify comments accurately into the appropriate categories.

## Model Architecture

The model follows a **Sequential** architecture:

* **Embedding Layer**: Converts words into dense vectors.
* **Bidirectional LSTM**: Processes sequences to capture context from both directions.
* **Dense Layers**: Fully connected layers for final classification.
* **Output Layer**: Sigmoid activation for multi-label classification.

## How to Run

1. **Preprocess the Data**: Load and vectorize the text data using `TextVectorization`.
2. **Train the Model**: Build and train the model using the preprocessed dataset.
3. **Real-time Predictions**: Deploy the model for real-time predictions using Gradio.

## Results

After training, the model is evaluated on the test dataset, and several key metrics are reported:

* **Precision**: 0.9636 – The model is highly accurate when predicting toxic content, with 96.36% of predictions being correct.
* **Recall**: 0.9482 – The model successfully identifies 94.82% of actual toxic comments.
* **F1 Score**: 0.9842 – Reflecting an excellent balance between precision and recall, this score indicates the model performs well in both avoiding false positives and minimizing false negatives.

### Training and Validation Performance:

The plot below shows the performance metrics over the course of the training. Each line represents different evaluation metrics, both for the training and validation datasets.

![Training and Validation Results](data/output.png)

* **Accuracy** (blue line) and **Validation Accuracy** (red line) show a steady increase, with the model becoming more accurate over time on both training and validation sets.
* **Loss** (green line) and **Validation Loss** (brown line) decrease as training progresses, indicating that the model is improving its predictions.
* **AUC** (orange line) and **Validation AUC** (purple line) both increase, suggesting that the model is becoming better at distinguishing between the classes (toxic and non-toxic comments).
* The relatively close trajectories of the **training** and **validation** curves suggest that the model is generalizing well and not overfitting.

## Saving and Loading the Model

You can save and load the trained model for later use:

```python
model.save('hindi_toxicity.h5')
model = tf.keras.models.load_model('hindi_toxicity.h5')
```

## License

MIT License. See the [LICENSE](LICENSE) file for details.
