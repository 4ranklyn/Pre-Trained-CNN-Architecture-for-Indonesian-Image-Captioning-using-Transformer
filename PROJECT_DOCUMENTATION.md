# Project Documentation: Pre-Trained CNN Architecture Analysis for Transformer-Based Image Captioning

This document provides a detailed rundown of the image captioning project. It explains the entire workflow, from setting up the environment and preparing the data to the model's architecture, training, evaluation, and finally, generating captions for new images.

## 1. Project Goal

The primary objective of this project is to conduct a comprehensive analysis of a Transformer-based image captioning model. The model uses a pre-trained Convolutional Neural Network (CNN) as its encoder to extract features from images and a Transformer-based decoder to generate descriptive captions. The experiments are performed on the Flickr8k dataset, with a key focus on evaluating the performance improvement gained by fine-tuning the CNN encoder.

---

## 2. Setup and Data Preparation

The initial phase involves setting up the environment, downloading the dataset, and preparing the data for the model. This process is handled by a combination of shell commands and the `vocab_builder.py` script.

### 2.1. Environment Setup
As per the `README.md`, the environment requires the following installations:
- **Python Dependencies:** All required Python packages are listed in `requirements.txt` and can be installed with `pip`.
- **COCO Evaluation Scripts:** The project uses the `pycocoevalcap` library for evaluation, which is installed directly from a Git repository.

### 2.2. Vocabulary Generation (`vocab_builder.py`)
Before training, a vocabulary must be built from the training, validation, and test captions. This is the responsibility of the `vocab_builder.py` script.
1.  **Load Data:** The script reads the image annotation file (`Flickr8k.token.indonesia.txt`) and the files containing the list of training, validation, and test images.
2.  **Clean Captions:** For each caption, it performs several cleaning operations using the `clean_description` function from `utils.py`:
    *   Converts all words to lowercase.
    *   Removes punctuation and numbers.
    *   Removes all single-character words (except 'a').
3.  **Build Vocabulary:** It iterates through all the cleaned captions and collects a set of unique words.
4.  **Save Vocabulary:** The final list of unique words is written to `vocab.txt`, with one word per line. This file serves as the dictionary for the model.

### 2.3. Data Loading (`train.py`)
The `Flickr8kDataset` class in `train.py` handles loading and preprocessing the data for the model:
1.  **Image and Caption Loading:** It reads the split files to identify which images belong to the current set (train, validation, or test) and loads the corresponding images and their captions.
2.  **Image Transformation:** Images are processed through a series of transformations: resized to a fixed size (224x224), converted to PyTorch tensors, and normalized using standard ImageNet mean and standard deviation values.
3.  **Caption Tokenization:** Captions are converted from text to a sequence of numbers (tokens).
    *   A word-to-token mapping is created from the `vocab.txt` file.
    *   Special tokens for **Start-of-Sequence (SOS)** and **End-of-Sequence (EOS)** are added to the vocabulary.
    *   Each caption is converted into a list of integer tokens, and the SOS and EOS tokens are added to the beginning and end, respectively.

---

## 3. Model Architecture (`models.py`)

The project employs an Encoder-Decoder architecture, a standard and effective design for image captioning. The `EncoderDecoder` class in `models.py` combines these two components.

### 3.1. Encoder
The `Encoder` class uses a pre-trained CNN to extract meaningful features from an input image.
-   **Pre-trained CNN:** It supports various CNN architectures from `torchvision.models` (e.g., ResNet, VGG, Inception, EfficientNet), which can be specified as a command-line argument.
-   **Feature Extraction:** The final fully connected and pooling layers of the pre-trained CNN are removed to get the rich spatial feature maps from the last convolutional layer.
-   **Adaptive Pooling:** An `AdaptiveAvgPool2d` layer is applied to the feature maps to ensure the output size is fixed, regardless of the input image's original dimensions. This produces a grid of feature vectors, where each vector represents a specific region of the image.
-   **Fine-Tuning:** The encoder includes a `fine_tune` method that allows for the later layers of the pre-trained CNN to be trained along with the rest of the model, which can significantly improve performance.

### 3.2. Transformer Decoder
The `TransformerDecoder` is responsible for generating the caption word by word, based on the image features provided by the encoder.
-   **Embeddings:** It starts with an `Embedding` layer that converts the input word tokens into dense vectors.
-   **Positional Encodings:** Since Transformers do not inherently process sequences in order, sinusoidal positional encodings are added to the word embeddings. This injects information about the position of each word in the sequence.
-   **Decoder Layers:** The decoder consists of a stack of identical layers, each containing three main components:
    1.  **Causal (Masked) Multi-Head Self-Attention:** This allows the decoder to look at the previously generated words in the caption to decide the next word. The "causal" or "masked" nature prevents it from "cheating" by looking at future words during training.
    2.  **Encoder-Decoder Multi-Head Attention:** This is the crucial link between the image and the text. It allows the decoder to weigh the importance of different regions of the input image (from the encoder's output) when generating each word.
    3.  **Feed-Forward Network:** A standard two-layer fully connected network applied independently to each position.
-   **Output Layer:** A final linear layer followed by a softmax function produces a probability distribution over the entire vocabulary for the next word in the sequence.

### 3.3. Inference: Beam Search
During inference (i.e., when generating a caption for a new image), the model uses **beam search** (`beam_search` method in `EncoderDecoder`). Instead of just picking the single most likely word at each step (which can lead to suboptimal captions), beam search maintains a "beam" of the `k` most probable partial captions and explores them simultaneously, resulting in more fluent and accurate final captions.

---

## 4. Training (`train.py`)

The training process is managed by the `train.py` script.
-   **Hyperparameters:** The script uses `argparse` to allow for easy configuration of hyperparameters such as learning rate, batch size, encoder type, and the number of layers and heads in the Transformer.
-   **Training Loop:** The main loop runs for a specified number of epochs. In each epoch:
    *   The model is set to training mode (`model.train()`).
    *   The `train_for_epoch` function iterates through the training data, performs a forward pass, computes the loss (using `CrossEntropyLoss` with optional label smoothing), and updates the model weights using backpropagation and the Adam optimizer.
    *   **Teacher Forcing:** During training, the model uses teacher forcing, where the ground-truth previous word is fed as input to predict the next word, which stabilizes and speeds up training.
-   **Validation and Model Saving:**
    *   After each epoch, the model is evaluated on the validation set using the BLEU-4 score.
    *   If the current model achieves a better BLEU-4 score than any previous epoch, it is saved as the "best model."
    *   The script includes an **early stopping** mechanism: if the validation score does not improve for a set number of epochs, training is terminated to prevent overfitting.
-   **Final Evaluation:** Once training is complete (either by reaching the maximum number of epochs or through early stopping), the best model is loaded and evaluated on the test set. The final metrics for both the validation and test sets are saved to a CSV file.

---

## 5. Evaluation (`eval.py`)

The project uses several standard metrics to evaluate the quality of the generated captions, all implemented in `eval.py`.
-   **Metrics:** The `get_pycoco_metrics` function computes the following scores using the `pycocoevalcap` library:
    *   **BLEU (Bilingual Evaluation Understudy):** Measures the overlap of n-grams (sequences of n words) between the generated and reference captions. It is a measure of precision.
    *   **METEOR (Metric for Evaluation of Translation with Explicit ORdering):** An improvement over BLEU that considers synonymy and stemming, and computes a score based on the harmonic mean of unigram precision and recall.
    *   **ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation):** Measures recall by calculating the longest common subsequence between the generated and reference captions.
    *   **CIDEr (Consensus-based Image Description Evaluation):** A metric designed for image captioning that measures how well a generated caption matches the consensus of a set of reference captions, heavily weighting rare words that are often more informative.

---

## 6. Inference (`caption.py`)

The `caption.py` script provides a way to use a trained model to generate a caption for any given image.
1.  **Load Model:** It loads a trained model checkpoint specified via a command-line argument.
2.  **Load Image:** It loads an image from a given file path.
3.  **Predict:** The `predict` function preprocesses the image, feeds it to the model, and uses the beam search algorithm to generate the most likely caption.
4.  **Display Results:** The script prints the generated caption to the console and displays the input image.